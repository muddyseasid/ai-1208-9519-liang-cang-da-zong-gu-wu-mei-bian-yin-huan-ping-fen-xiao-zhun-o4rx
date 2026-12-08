from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from granary_spoil_stat.bin_sensor_ingestor.contracts import ChannelQuality, GrainType


class UnitConversionError(ValueError):
    """Raised when unit conversion or affine scaling parameters are invalid."""


@dataclass(frozen=True)
class AffineScaleSpec:
    slope: float = 1.0
    offset: float = 0.0

    def __post_init__(self) -> None:
        if self.slope <= 0.0:
            raise UnitConversionError(f"Affine scale slope must be positive, got {self.slope}")

    def forward(self, value: float) -> float:
        return self.slope * value + self.offset

    def scale_location(self, location: float, scale: float) -> tuple[float, float]:
        return self.slope * location + self.offset, self.slope * scale


@dataclass(frozen=True)
class GrainBaselineProfile:
    grain_type: GrainType
    temp_mean_c: float
    temp_scale_c: float
    moisture_mean_pct: float
    moisture_scale_pct: float
    co2_mean_ppm: float
    co2_scale_ppm: float
    unit_price_cny_per_ton: float
    safe_moisture_cap_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "grain_type": self.grain_type.value,
            "temp_mean_c": self.temp_mean_c,
            "temp_scale_c": self.temp_scale_c,
            "moisture_mean_pct": self.moisture_mean_pct,
            "moisture_scale_pct": self.moisture_scale_pct,
            "co2_mean_ppm": self.co2_mean_ppm,
            "co2_scale_ppm": self.co2_scale_ppm,
            "unit_price_cny_per_ton": self.unit_price_cny_per_ton,
            "safe_moisture_cap_pct": self.safe_moisture_cap_pct,
        }


@dataclass(frozen=True)
class CanonicalChannels:
    temp_c: float | None
    moisture_pct: float | None
    co2_ppm: float | None
    temp_quality: ChannelQuality
    moisture_quality: ChannelQuality
    co2_quality: ChannelQuality

    def to_dict(self) -> dict[str, Any]:
        return {
            "temp_c": self.temp_c,
            "moisture_pct": self.moisture_pct,
            "co2_ppm": self.co2_ppm,
            "temp_quality": self.temp_quality.value,
            "moisture_quality": self.moisture_quality.value,
            "co2_quality": self.co2_quality.value,
        }


@dataclass(frozen=True)
class NormalizedFeatureVector:
    bin_id: str
    grain_type: GrainType
    event_ts: float
    policy_version: int
    state_epoch: int
    temp_z: float
    moisture_z: float
    co2_z: float
    temp_moisture_cov_z: float
    observed_mask: dict[str, bool]
    missing_channels: tuple[str, ...]
    fault_channels: tuple[str, ...]
    effective_weight_ratio: float
    uncertainty_penalty: float
    canonical: CanonicalChannels

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_id": self.bin_id,
            "grain_type": self.grain_type.value,
            "event_ts": self.event_ts,
            "policy_version": self.policy_version,
            "state_epoch": self.state_epoch,
            "temp_z": self.temp_z,
            "moisture_z": self.moisture_z,
            "co2_z": self.co2_z,
            "temp_moisture_cov_z": self.temp_moisture_cov_z,
            "observed_mask": dict(self.observed_mask),
            "missing_channels": list(self.missing_channels),
            "fault_channels": list(self.fault_channels),
            "effective_weight_ratio": self.effective_weight_ratio,
            "uncertainty_penalty": self.uncertainty_penalty,
            "canonical": self.canonical.to_dict(),
        }
