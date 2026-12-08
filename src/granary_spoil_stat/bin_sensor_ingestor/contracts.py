from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class IngestorError(ValueError):
    """Raised when telemetry or lab receipt payloads violate ingestion invariants."""


class GrainType(str, Enum):
    WHEAT = "wheat"
    CORN = "corn"
    PADDY_RICE = "paddy_rice"
    SOYBEAN = "soybean"

    @classmethod
    def parse(cls, raw: str | GrainType) -> GrainType:
        if isinstance(raw, cls):
            return raw
        normalized = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "rice": cls.PADDY_RICE,
            "paddy": cls.PADDY_RICE,
            "maize": cls.CORN,
            "soy": cls.SOYBEAN,
        }
        if normalized in aliases:
            return aliases[normalized]
        for member in cls:
            if member.value == normalized:
                return member
        raise IngestorError(f"Unsupported grain type: {raw!r}")


class ChannelQuality(str, Enum):
    OBSERVED = "observed"
    MISSING_NOT_MEASURED = "missing_not_measured"
    SENSOR_STUCK_SENTINEL = "sensor_stuck_sentinel"


@dataclass(frozen=True)
class SensorChannelReading:
    raw_value: float | None
    unit: str
    quality: ChannelQuality
    reason: str = ""

    @property
    def is_observed(self) -> bool:
        return self.quality == ChannelQuality.OBSERVED and self.raw_value is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_value": self.raw_value,
            "unit": self.unit,
            "quality": self.quality.value,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RawTelemetryInput:
    bin_id: str
    grain_type: str | GrainType
    event_ts: float
    arrival_ts: float | None = None
    layer_depth_m: float = 2.5
    temp_raw: Any = None
    temp_unit: str = "C"
    moisture_raw: Any = None
    moisture_unit: str = "pct"
    co2_raw: Any = None
    co2_unit: str = "ppm"
    sensor_status: str = "ok"
    reading_seq: int = 0
    grain_tons: float = 500.0


@dataclass(frozen=True)
class IngestedTelemetry:
    bin_id: str
    grain_type: GrainType
    event_ts: float
    arrival_ts: float
    layer_depth_m: float
    temp: SensorChannelReading
    moisture: SensorChannelReading
    co2: SensorChannelReading
    reading_seq: int
    grain_tons: float
    lag_seconds: float
    is_late_packet: bool
    missing_count: int
    fault_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_id": self.bin_id,
            "grain_type": self.grain_type.value,
            "event_ts": self.event_ts,
            "arrival_ts": self.arrival_ts,
            "layer_depth_m": self.layer_depth_m,
            "temp": self.temp.to_dict(),
            "moisture": self.moisture.to_dict(),
            "co2": self.co2.to_dict(),
            "reading_seq": self.reading_seq,
            "grain_tons": self.grain_tons,
            "lag_seconds": self.lag_seconds,
            "is_late_packet": self.is_late_packet,
            "missing_count": self.missing_count,
            "fault_count": self.fault_count,
        }


@dataclass(frozen=True)
class AssayReceiptInput:
    assay_id: str
    bin_id: str
    grain_type: str | GrainType
    sample_event_ts: float
    lab_arrival_ts: float
    mold_cfu_g: float
    aflatoxin_ppb: float
    spoilage_confirmed: bool
    stratum_propensity: float = 0.25
    retracted: bool = False
    reason: str = "lab_report"

    def to_dict(self) -> dict[str, Any]:
        return {
            "assay_id": self.assay_id,
            "bin_id": self.bin_id,
            "grain_type": GrainType.parse(self.grain_type).value,
            "sample_event_ts": self.sample_event_ts,
            "lab_arrival_ts": self.lab_arrival_ts,
            "mold_cfu_g": self.mold_cfu_g,
            "aflatoxin_ppb": self.aflatoxin_ppb,
            "spoilage_confirmed": self.spoilage_confirmed,
            "stratum_propensity": self.stratum_propensity,
            "retracted": self.retracted,
            "reason": self.reason,
        }
