from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class MomentTrackerError(ValueError):
    """Raised when invalid non-finite observations are supplied to moment trackers."""


class ChannelName(str, Enum):
    TEMP_C = "temp_c"
    MOISTURE_PCT = "moisture_pct"
    CO2_PPM = "co2_ppm"


@dataclass(frozen=True)
class MomentSnapshot:
    count: int
    mean: float
    m2: float
    variance: float
    std: float
    min_val: float | None
    max_val: float | None
    is_constant: bool
    anchor: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
            "variance": self.variance,
            "std": self.std,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "is_constant": self.is_constant,
            "anchor": self.anchor,
        }


@dataclass(frozen=True)
class BivariateSnapshot:
    count: int
    mean_x: float
    mean_y: float
    var_x: float
    var_y: float
    covariance: float
    correlation: float
    degenerate: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean_x": self.mean_x,
            "mean_y": self.mean_y,
            "var_x": self.var_x,
            "var_y": self.var_y,
            "covariance": self.covariance,
            "correlation": self.correlation,
            "degenerate": self.degenerate,
        }


@dataclass(frozen=True)
class BinMomentBundle:
    bin_id: str
    temp: MomentSnapshot
    moisture: MomentSnapshot
    co2: MomentSnapshot
    temp_moisture: BivariateSnapshot
    temp_co2: BivariateSnapshot
    skipped_missing: int
    skipped_fault: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_id": self.bin_id,
            "temp": self.temp.to_dict(),
            "moisture": self.moisture.to_dict(),
            "co2": self.co2.to_dict(),
            "temp_moisture": self.temp_moisture.to_dict(),
            "temp_co2": self.temp_co2.to_dict(),
            "skipped_missing": self.skipped_missing,
            "skipped_fault": self.skipped_fault,
        }
