from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

from granary_spoil_stat.bin_sensor_ingestor.contracts import (
    AssayReceiptInput,
    ChannelQuality,
    GrainType,
    IngestedTelemetry,
    IngestorError,
    RawTelemetryInput,
    SensorChannelReading,
)

_MISSING_TOKENS = {"", "na", "n/a", "null", "none", "missing", "nan", "-"}
_SENTINEL_CODES = {-999.0, -999.9, -9999.0, -32768.0, 9999.0, 9999.9, 65535.0}

_UNIT_PHYSICAL_BOUNDS: dict[tuple[str, str], tuple[float, float]] = {
    ("temp", "c"): (-45.0, 110.0),
    ("temp", "f"): (-49.0, 230.0),
    ("temp", "k"): (228.0, 384.0),
    ("moisture", "pct"): (0.5, 48.0),
    ("moisture", "g_per_kg"): (5.0, 480.0),
    ("moisture", "ratio"): (0.005, 0.48),
    ("co2", "ppm"): (80.0, 150000.0),
    ("co2", "vol_pct"): (0.008, 15.0),
}

_UNIT_ALIASES: dict[tuple[str, str], str] = {
    ("temp", "c"): "C",
    ("temp", "celsius"): "C",
    ("temp", "degc"): "C",
    ("temp", "f"): "F",
    ("temp", "fahrenheit"): "F",
    ("temp", "degf"): "F",
    ("temp", "k"): "K",
    ("temp", "kelvin"): "K",
    ("moisture", "pct"): "pct",
    ("moisture", "%"): "pct",
    ("moisture", "percent"): "pct",
    ("moisture", "g_per_kg"): "g_per_kg",
    ("moisture", "g/kg"): "g_per_kg",
    ("moisture", "ratio"): "ratio",
    ("moisture", "frac"): "ratio",
    ("co2", "ppm"): "ppm",
    ("co2", "vol_pct"): "vol_pct",
    ("co2", "%"): "vol_pct",
    ("co2", "vol%"): "vol_pct",
}


@dataclass
class _ProbeRunState:
    last_values: dict[str, float | None]
    same_runs: dict[str, int]
    sibling_moved: dict[str, bool]


class BinSensorIngestor:
    """Ingests granary telemetry and late lab assays with three-state missingness and causal slicing."""

    def __init__(
        self,
        late_packet_threshold_s: float = 300.0,
        stuck_run_threshold: int = 6,
    ) -> None:
        self._late_threshold = float(late_packet_threshold_s)
        self._stuck_run_threshold = max(3, int(stuck_run_threshold))
        self._telemetry_by_bin: dict[str, list[IngestedTelemetry]] = {}
        self._assays: dict[str, AssayReceiptInput] = {}
        self._probe_state: dict[str, _ProbeRunState] = {}
        self._seq_counter: int = 0
        self._counters: dict[str, int] = {
            "ingested_packets": 0,
            "late_packets": 0,
            "observed_channels": 0,
            "missing_channels": 0,
            "fault_channels": 0,
            "ingested_assays": 0,
            "late_assays": 0,
        }

    def _normalize_unit(self, channel: str, unit: str) -> str:
        key = (channel, str(unit).strip().lower())
        canonical = _UNIT_ALIASES.get(key)
        if canonical is None:
            raise IngestorError(f"Unsupported unit {unit!r} for channel {channel}")
        return canonical

    def _classify_channel(
        self,
        channel: str,
        raw_val: Any,
        unit: str,
        sensor_status: str,
    ) -> SensorChannelReading:
        norm_unit = self._normalize_unit(channel, unit)
        status_lower = str(sensor_status or "ok").strip().lower()
        if status_lower in {"stuck", "fault", "short_circuit", "open_circuit"}:
            return SensorChannelReading(
                raw_value=None,
                unit=norm_unit,
                quality=ChannelQuality.SENSOR_STUCK_SENTINEL,
                reason=f"status:{status_lower}",
            )
        if raw_val is None:
            return SensorChannelReading(
                raw_value=None,
                unit=norm_unit,
                quality=ChannelQuality.MISSING_NOT_MEASURED,
                reason="null_value",
            )
        if isinstance(raw_val, str):
            trimmed = raw_val.strip()
            low = trimmed.lower()
            if low in _MISSING_TOKENS:
                return SensorChannelReading(
                    raw_value=None,
                    unit=norm_unit,
                    quality=ChannelQuality.MISSING_NOT_MEASURED,
                    reason="missing_token",
                )
            if low in {"stuck", "fault", "err", "error", "sentinel"}:
                return SensorChannelReading(
                    raw_value=None,
                    unit=norm_unit,
                    quality=ChannelQuality.SENSOR_STUCK_SENTINEL,
                    reason=f"sentinel_token:{low}",
                )
            try:
                num = float(trimmed)
            except ValueError as exc:
                raise IngestorError(f"Unparseable numeric reading {raw_val!r} on {channel}") from exc
        else:
            try:
                num = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise IngestorError(f"Invalid reading type {type(raw_val).__name__} on {channel}") from exc

        if math.isnan(num):
            return SensorChannelReading(
                raw_value=None,
                unit=norm_unit,
                quality=ChannelQuality.MISSING_NOT_MEASURED,
                reason="nan_reading",
            )
        if math.isinf(num) or any(abs(num - code) <= 1e-6 for code in _SENTINEL_CODES):
            return SensorChannelReading(
                raw_value=None,
                unit=norm_unit,
                quality=ChannelQuality.SENSOR_STUCK_SENTINEL,
                reason=f"sentinel_code:{num}",
            )
        if status_lower == "missing":
            return SensorChannelReading(
                raw_value=None,
                unit=norm_unit,
                quality=ChannelQuality.MISSING_NOT_MEASURED,
                reason="status:missing",
            )
        bounds = _UNIT_PHYSICAL_BOUNDS.get((channel, norm_unit.lower()))
        if bounds is not None and not (bounds[0] <= num <= bounds[1]):
            return SensorChannelReading(
                raw_value=None,
                unit=norm_unit,
                quality=ChannelQuality.SENSOR_STUCK_SENTINEL,
                reason=f"out_of_hardware_range:{num}",
            )
        return SensorChannelReading(
            raw_value=num,
            unit=norm_unit,
            quality=ChannelQuality.OBSERVED,
            reason="ok",
        )

    def _apply_frozen_contrast_guard(
        self,
        bin_id: str,
        readings: dict[str, SensorChannelReading],
    ) -> dict[str, SensorChannelReading]:
        state = self._probe_state.get(bin_id)
        if state is None:
            state = _ProbeRunState(
                last_values={"temp": None, "moisture": None, "co2": None},
                same_runs={"temp": 0, "moisture": 0, "co2": 0},
                sibling_moved={"temp": False, "moisture": False, "co2": False},
            )
            self._probe_state[bin_id] = state

        moved_now: dict[str, bool] = {}
        for ch, rd in readings.items():
            prev = state.last_values[ch]
            if rd.is_observed and rd.raw_value is not None:
                if prev is not None and abs(rd.raw_value - prev) <= 1e-12:
                    state.same_runs[ch] += 1
                    moved_now[ch] = False
                else:
                    state.same_runs[ch] = 1
                    moved_now[ch] = prev is not None and abs(rd.raw_value - prev) > 1e-3
                state.last_values[ch] = rd.raw_value
            else:
                state.same_runs[ch] = 0
                moved_now[ch] = False

        updated = dict(readings)
        for ch, rd in readings.items():
            if not rd.is_observed:
                state.sibling_moved[ch] = False
                continue
            if any(moved_now[other] for other in readings if other != ch):
                state.sibling_moved[ch] = True
            if state.same_runs[ch] >= self._stuck_run_threshold and state.sibling_moved[ch]:
                updated[ch] = SensorChannelReading(
                    raw_value=None,
                    unit=rd.unit,
                    quality=ChannelQuality.SENSOR_STUCK_SENTINEL,
                    reason=f"frozen_probe_run:{state.same_runs[ch]}",
                )
        return updated

    def ingest_telemetry(self, item: RawTelemetryInput) -> IngestedTelemetry:
        if not item.bin_id or not str(item.bin_id).strip():
            raise IngestorError("bin_id must be non-empty")
        grain = GrainType.parse(item.grain_type)
        event_ts = float(item.event_ts)
        arrival_ts = float(event_ts if item.arrival_ts is None else item.arrival_ts)
        if arrival_ts < event_ts:
            raise IngestorError(
                f"arrival_ts ({arrival_ts}) cannot precede event_ts ({event_ts}) for bin {item.bin_id}"
            )
        if item.grain_tons <= 0:
            raise IngestorError("grain_tons must be positive")

        raw_map = {
            "temp": self._classify_channel("temp", item.temp_raw, item.temp_unit, item.sensor_status),
            "moisture": self._classify_channel(
                "moisture", item.moisture_raw, item.moisture_unit, item.sensor_status
            ),
            "co2": self._classify_channel("co2", item.co2_raw, item.co2_unit, item.sensor_status),
        }
        guarded = self._apply_frozen_contrast_guard(item.bin_id, raw_map)

        missing_cnt = sum(
            1 for r in guarded.values() if r.quality == ChannelQuality.MISSING_NOT_MEASURED
        )
        fault_cnt = sum(
            1 for r in guarded.values() if r.quality == ChannelQuality.SENSOR_STUCK_SENTINEL
        )
        observed_cnt = 3 - missing_cnt - fault_cnt

        self._seq_counter += 1
        seq = item.reading_seq if item.reading_seq > 0 else self._seq_counter
        lag = arrival_ts - event_ts
        is_late = lag > self._late_threshold

        rec = IngestedTelemetry(
            bin_id=item.bin_id.strip(),
            grain_type=grain,
            event_ts=event_ts,
            arrival_ts=arrival_ts,
            layer_depth_m=float(item.layer_depth_m),
            temp=guarded["temp"],
            moisture=guarded["moisture"],
            co2=guarded["co2"],
            reading_seq=seq,
            grain_tons=float(item.grain_tons),
            lag_seconds=lag,
            is_late_packet=is_late,
            missing_count=missing_cnt,
            fault_count=fault_cnt,
        )
        self._telemetry_by_bin.setdefault(rec.bin_id, []).append(rec)
        self._counters["ingested_packets"] += 1
        self._counters["late_packets"] += 1 if is_late else 0
        self._counters["observed_channels"] += observed_cnt
        self._counters["missing_channels"] += missing_cnt
        self._counters["fault_channels"] += fault_cnt
        return rec

    def ingest_many(self, items: Iterable[RawTelemetryInput]) -> list[IngestedTelemetry]:
        return [self.ingest_telemetry(item) for item in items]

    def register_assay(self, receipt: AssayReceiptInput) -> AssayReceiptInput:
        if not receipt.assay_id or not receipt.bin_id:
            raise IngestorError("assay_id and bin_id are required")
        grain = GrainType.parse(receipt.grain_type)
        if receipt.lab_arrival_ts < receipt.sample_event_ts:
            raise IngestorError("lab_arrival_ts cannot precede sample_event_ts")
        if not (0.0 < receipt.stratum_propensity <= 1.0):
            raise IngestorError("stratum_propensity must lie in (0, 1]")
        normalized = AssayReceiptInput(
            assay_id=receipt.assay_id.strip(),
            bin_id=receipt.bin_id.strip(),
            grain_type=grain,
            sample_event_ts=float(receipt.sample_event_ts),
            lab_arrival_ts=float(receipt.lab_arrival_ts),
            mold_cfu_g=max(0.0, float(receipt.mold_cfu_g)),
            aflatoxin_ppb=max(0.0, float(receipt.aflatoxin_ppb)),
            spoilage_confirmed=bool(receipt.spoilage_confirmed),
            stratum_propensity=float(receipt.stratum_propensity),
            retracted=bool(receipt.retracted),
            reason=receipt.reason,
        )
        self._assays[normalized.assay_id] = normalized
        self._counters["ingested_assays"] += 1
        if normalized.lab_arrival_ts - normalized.sample_event_ts > self._late_threshold:
            self._counters["late_assays"] += 1
        return normalized

    def mark_assay_retracted(self, assay_id: str, reason: str = "retracted") -> None:
        existing = self._assays.get(assay_id)
        if existing is None:
            return
        self._assays[assay_id] = AssayReceiptInput(
            assay_id=existing.assay_id,
            bin_id=existing.bin_id,
            grain_type=existing.grain_type,
            sample_event_ts=existing.sample_event_ts,
            lab_arrival_ts=existing.lab_arrival_ts,
            mold_cfu_g=existing.mold_cfu_g,
            aflatoxin_ppb=existing.aflatoxin_ppb,
            spoilage_confirmed=existing.spoilage_confirmed,
            stratum_propensity=existing.stratum_propensity,
            retracted=True,
            reason=reason,
        )

    def causal_telemetry(self, bin_id: str, as_of_ts: float) -> list[IngestedTelemetry]:
        records = self._telemetry_by_bin.get(bin_id, [])
        eligible = [
            rec
            for rec in records
            if rec.event_ts <= as_of_ts and rec.arrival_ts <= as_of_ts
        ]
        eligible.sort(key=lambda r: (r.event_ts, r.reading_seq, r.arrival_ts))
        return eligible

    def latest_causal_telemetry(self, bin_id: str, as_of_ts: float) -> IngestedTelemetry | None:
        eligible = self.causal_telemetry(bin_id, as_of_ts)
        return eligible[-1] if eligible else None

    def causal_assays(
        self,
        as_of_ts: float,
        bin_id: str | None = None,
        grain_type: GrainType | str | None = None,
    ) -> list[AssayReceiptInput]:
        grain_filter = GrainType.parse(grain_type) if grain_type is not None else None
        result: list[AssayReceiptInput] = []
        for assay in self._assays.values():
            if assay.retracted:
                continue
            if assay.sample_event_ts > as_of_ts or assay.lab_arrival_ts > as_of_ts:
                continue
            if bin_id is not None and assay.bin_id != bin_id:
                continue
            if grain_filter is not None and GrainType.parse(assay.grain_type) != grain_filter:
                continue
            result.append(assay)
        result.sort(key=lambda a: (a.sample_event_ts, a.lab_arrival_ts, a.assay_id))
        return result

    def quarantine_summary(self) -> dict[str, int]:
        return dict(self._counters)
