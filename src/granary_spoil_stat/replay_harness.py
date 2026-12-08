"""Out-of-order replay harness.

Verifies that replaying a shuffled arrival log through the streaming pipeline
yields exactly the results of a naive per-record recomputation, while staying
within that recomputation's wall-time and peak-memory budget.
"""

from __future__ import annotations

import gc
import random
import tempfile
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from granary_spoil_stat.bin_sensor_ingestor import AssayReceiptInput, RawTelemetryInput
from granary_spoil_stat.coordinator import GranarySpoilCoordinator

_GRAINS = ("wheat", "corn", "paddy_rice", "soybean")


@dataclass(frozen=True)
class ReplayEvent:
    """One arrival-log entry: either a telemetry packet or an assay receipt."""

    kind: str  # "telemetry" | "assay"
    visibility_ts: float
    telemetry: RawTelemetryInput | None = None
    assay: AssayReceiptInput | None = None
    as_drift_reference: bool = False
    spoilage_label: bool | None = None


def generate_replay_log(
    items: int,
    base_ts: float = 1_760_300_000.0,
    bin_count: int = 6,
) -> list[ReplayEvent]:
    """Deterministic arrival-ordered log of telemetry plus late/corrected assays.

    Values carry no seasonal trend and no frozen-probe runs, so the drift
    monitor stays well inside its stable band in every ingestion order.
    """
    items = max(30, int(items))
    events: list[ReplayEvent] = []
    bins = [f"BIN-R{idx:02d}" for idx in range(bin_count)]
    for j in range(items):
        bin_id = bins[j % bin_count]
        grain = _GRAINS[j % len(_GRAINS)]
        event_ts = base_ts + j * 3600.0
        lag = float(j % 17)
        temp = 18.0 + ((j * 37) % 11 - 5) * 0.06
        moisture = 13.0 + ((j * 13) % 7 - 3) * 0.05
        co2 = 700.0 + ((j * 29) % 19 - 9) * 3.5
        events.append(
            ReplayEvent(
                kind="telemetry",
                visibility_ts=event_ts + lag,
                telemetry=RawTelemetryInput(
                    bin_id=bin_id,
                    grain_type=grain,
                    event_ts=event_ts,
                    arrival_ts=event_ts + lag,
                    temp_raw=temp,
                    temp_unit="C",
                    moisture_raw=moisture,
                    moisture_unit="pct",
                    co2_raw=co2,
                    co2_unit="ppm",
                    reading_seq=j + 1,
                    grain_tons=500.0 + (j % 5) * 20.0,
                ),
                as_drift_reference=(j < items // 4),
                spoilage_label=(j % 9 == 0),
            )
        )

    assay_count = max(4, items // 60)
    for k in range(assay_count):
        bin_id = bins[k % bin_count]
        grain = _GRAINS[k % len(_GRAINS)]
        sample_ts = base_ts + (k * 60 + 30) * 3600.0
        arrival_ts = sample_ts + (24 + k * 6) * 3600.0
        confirmed = k % 2 == 0
        events.append(
            ReplayEvent(
                kind="assay",
                visibility_ts=arrival_ts,
                assay=AssayReceiptInput(
                    assay_id=f"LAB-R{k:02d}",
                    bin_id=bin_id,
                    grain_type=grain,
                    sample_event_ts=sample_ts,
                    lab_arrival_ts=arrival_ts,
                    mold_cfu_g=2.0e5 if confirmed else 5.0e2,
                    aflatoxin_ppb=12.0 if confirmed else 1.5,
                    spoilage_confirmed=confirmed,
                    stratum_propensity=0.2 + (k % 3) * 0.2,
                ),
            )
        )
        if k % 3 == 0:
            # Late correction slip flipping the lab verdict, arriving even later.
            correction_arrival = arrival_ts + 36 * 3600.0
            events.append(
                ReplayEvent(
                    kind="assay",
                    visibility_ts=correction_arrival,
                    assay=AssayReceiptInput(
                        assay_id=f"LAB-R{k:02d}",
                        bin_id=bin_id,
                        grain_type=grain,
                        sample_event_ts=sample_ts,
                        lab_arrival_ts=correction_arrival,
                        mold_cfu_g=5.0e2 if confirmed else 2.0e5,
                        aflatoxin_ppb=1.5 if confirmed else 12.0,
                        spoilage_confirmed=not confirmed,
                        stratum_propensity=0.2 + (k % 3) * 0.2,
                        reason="lab_correction_slip",
                    ),
                )
            )

    events.sort(
        key=lambda ev: (
            ev.visibility_ts,
            0 if ev.kind == "telemetry" else 1,
            ev.telemetry.reading_seq if ev.telemetry is not None else 0,
        )
    )
    return events


def _apply_event(coord: GranarySpoilCoordinator, event: ReplayEvent) -> str:
    if event.kind == "telemetry":
        assert event.telemetry is not None
        coord.ingest_telemetry(
            event.telemetry,
            as_drift_reference=event.as_drift_reference,
            spoilage_label=event.spoilage_label,
        )
        return event.telemetry.bin_id
    assert event.assay is not None
    coord.submit_assay(event.assay)
    return event.assay.bin_id


def _measure(fn: Callable[[], Any]) -> tuple[Any, float, int]:
    gc.collect()
    tracemalloc.start()
    start = time.perf_counter()
    try:
        result = fn()
        wall_s = time.perf_counter() - start
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, wall_s, peak_bytes


def _run_per_record_recompute(
    events: Sequence[ReplayEvent],
    data_dir: Path,
    bin_ids: Sequence[str],
    final_as_of: float,
) -> dict[str, Any]:
    """Ground truth: ingest in arrival order, recompute the touched bin per record."""
    with tempfile.TemporaryDirectory(prefix="granary_recompute_", dir=str(data_dir)) as run_dir:
        coord = GranarySpoilCoordinator(data_dir=run_dir)
        try:
            per_record: list[dict[str, Any]] = []
            for event in events:
                bin_id = _apply_event(coord, event)
                per_record.append(
                    coord.evaluate_bin(bin_id, as_of_ts=event.visibility_ts, persist=False)
                )
            final_by_bin = {
                bin_id: coord.evaluate_bin(bin_id, as_of_ts=final_as_of, persist=False)
                for bin_id in bin_ids
            }
            return {"per_record": per_record, "final_by_bin": final_by_bin}
        finally:
            coord.close()


def _run_out_of_order_replay(
    events: Sequence[ReplayEvent],
    data_dir: Path,
    bin_ids: Sequence[str],
    final_as_of: float,
    seed: int,
    spot_checks: Sequence[tuple[str, float]],
) -> dict[str, Any]:
    """Replay the full log in shuffled order, then answer present and historical queries."""
    shuffled = list(events)
    random.Random(int(seed)).shuffle(shuffled)
    with tempfile.TemporaryDirectory(prefix="granary_replay_", dir=str(data_dir)) as run_dir:
        coord = GranarySpoilCoordinator(data_dir=run_dir)
        try:
            for event in shuffled:
                _apply_event(coord, event)
            final_by_bin = {
                bin_id: coord.evaluate_bin(bin_id, as_of_ts=final_as_of, persist=False)
                for bin_id in bin_ids
            }
            spot = [
                coord.evaluate_bin(bin_id, as_of_ts=as_of, persist=False)
                for bin_id, as_of in spot_checks
            ]
            return {"final_by_bin": final_by_bin, "spot": spot}
        finally:
            coord.close()


def _compare_evaluations(
    reference: dict[str, Any],
    replayed: dict[str, Any],
    prob_tol: float = 1e-9,
    rate_tol: float = 1e-12,
    loss_tol: float = 1e-6,
) -> list[str]:
    errors: list[str] = []
    bin_id = reference["bin_id"]
    as_of = reference["as_of_ts"]
    tag = f"{bin_id}@{as_of:.0f}"

    ref_assess = reference["assessment"]
    new_assess = replayed["assessment"]
    for field, tol in (
        ("calibrated_prob", prob_tol),
        ("uncalibrated_prob", prob_tol),
        ("raw_logit", 1e-9),
    ):
        if abs(ref_assess[field] - new_assess[field]) > tol:
            errors.append(
                f"{tag} assessment.{field}: {ref_assess[field]} vs {new_assess[field]}"
            )
    if ref_assess["dominant_tier"] != new_assess["dominant_tier"]:
        errors.append(f"{tag} dominant_tier: {ref_assess['dominant_tier']} vs {new_assess['dominant_tier']}")

    ref_prior = reference["prior"]
    new_prior = replayed["prior"]
    if abs(ref_prior["shrunk_rate"] - new_prior["shrunk_rate"]) > rate_tol:
        errors.append(
            f"{tag} prior.shrunk_rate: {ref_prior['shrunk_rate']} vs {new_prior['shrunk_rate']}"
        )
    if list(ref_prior["causal_assay_ids"]) != list(new_prior["causal_assay_ids"]):
        errors.append(
            f"{tag} prior.causal_assay_ids: {ref_prior['causal_assay_ids']} vs {new_prior['causal_assay_ids']}"
        )

    ref_drift = reference["drift"]
    new_drift = replayed["drift"]
    if ref_drift["level"] != new_drift["level"]:
        errors.append(f"{tag} drift.level: {ref_drift['level']} vs {new_drift['level']}")
    if abs(ref_drift["histogram_divergence"] - new_drift["histogram_divergence"]) > 1e-9:
        errors.append(
            f"{tag} drift.histogram_divergence: "
            f"{ref_drift['histogram_divergence']} vs {new_drift['histogram_divergence']}"
        )

    ref_dec = reference["decision"]
    new_dec = replayed["decision"]
    if ref_dec["action"] != new_dec["action"]:
        errors.append(f"{tag} decision.action: {ref_dec['action']} vs {new_dec['action']}")
    if abs(ref_dec["calibrated_prob"] - new_dec["calibrated_prob"]) > prob_tol:
        errors.append(
            f"{tag} decision.calibrated_prob: {ref_dec['calibrated_prob']} vs {new_dec['calibrated_prob']}"
        )
    if abs(ref_dec["expected_unmitigated_loss_cny"] - new_dec["expected_unmitigated_loss_cny"]) > loss_tol:
        errors.append(f"{tag} decision.expected_loss mismatch")
    return errors


def run_replay_check(
    data_dir: Path,
    items: int = 600,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compare shuffled replay against per-record recompute on equality and budget."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    events = generate_replay_log(items)
    bin_ids = sorted({ev.telemetry.bin_id for ev in events if ev.telemetry is not None})
    final_as_of = max(ev.visibility_ts for ev in events) + 1.0

    reference, ref_wall, ref_peak = _measure(
        lambda: _run_per_record_recompute(events, data_dir, bin_ids, final_as_of)
    )

    # Historical spot-checks: re-query three mid-log checkpoints after full replay.
    spot_indices = sorted({len(events) // 3, len(events) // 2, (2 * len(events)) // 3})
    spot_refs = [reference["per_record"][idx] for idx in spot_indices]
    spot_keys = [(rec["bin_id"], rec["as_of_ts"]) for rec in spot_refs]
    replay, rep_wall, rep_peak = _measure(
        lambda: _run_out_of_order_replay(events, data_dir, bin_ids, final_as_of, seed, spot_keys)
    )

    errors: list[str] = []
    for bin_id in bin_ids:
        errors.extend(
            _compare_evaluations(
                reference["final_by_bin"][bin_id], replay["final_by_bin"][bin_id]
            )
        )
    for rec, spot in zip(spot_refs, replay["spot"]):
        errors.extend(_compare_evaluations(rec, spot))

    within_time = rep_wall <= ref_wall
    within_memory = rep_peak <= ref_peak
    if not within_time:
        errors.append(f"replay wall time {rep_wall:.4f}s exceeds recompute {ref_wall:.4f}s")
    if not within_memory:
        errors.append(f"replay peak memory {rep_peak}B exceeds recompute {ref_peak}B")

    return {
        "ok": not errors,
        "mode": "replay-check",
        "items": int(items),
        "event_count": len(events),
        "seed": int(seed),
        "bins_checked": len(bin_ids),
        "spot_checks": len(spot_keys),
        "recompute": {
            "wall_seconds": round(ref_wall, 4),
            "peak_memory_kb": round(ref_peak / 1024.0, 2),
            "evaluations": len(reference["per_record"]) + len(bin_ids),
        },
        "replay": {
            "wall_seconds": round(rep_wall, 4),
            "peak_memory_kb": round(rep_peak / 1024.0, 2),
            "evaluations": len(bin_ids) + len(spot_keys),
        },
        "within_time_budget": within_time,
        "within_memory_budget": within_memory,
        "errors": errors,
    }
