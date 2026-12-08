from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class DriftLevel(str, Enum):
    STABLE = "stable"
    WATCH = "watch"
    CRITICAL = "critical"
    INSUFFICIENT_DATA = "insufficient"
    DEGENERATE_SINGLE_CLASS = "degenerate"


@dataclass(frozen=True)
class DriftObservation:
    bin_id: str
    grain_type: str
    event_ts: float
    composite_score: float
    temp_z: float
    moisture_z: float
    co2_z: float
    spoilage_label: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_id": self.bin_id,
            "grain_type": self.grain_type,
            "event_ts": self.event_ts,
            "composite_score": self.composite_score,
            "temp_z": self.temp_z,
            "moisture_z": self.moisture_z,
            "co2_z": self.co2_z,
            "spoilage_label": self.spoilage_label,
        }


@dataclass(frozen=True)
class BucketComparison:
    bucket_index: int
    lower: float
    upper: float
    ref_count: int
    cur_count: int
    ref_share: float
    cur_share: float
    divergence_contrib: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket_index": self.bucket_index,
            "lower": self.lower,
            "upper": self.upper,
            "ref_count": self.ref_count,
            "cur_count": self.cur_count,
            "ref_share": self.ref_share,
            "cur_share": self.cur_share,
            "divergence_contrib": self.divergence_contrib,
        }


@dataclass(frozen=True)
class DriftReport:
    grain_type: str
    policy_version: int
    state_epoch: int
    as_of_ts: float
    ref_count: int
    cur_count: int
    mean_shift: float
    variance_ratio: float
    histogram_divergence: float
    positive_rate_ref: float | None
    positive_rate_cur: float | None
    empty_bucket_count: int
    level: DriftLevel
    reasons: tuple[str, ...]
    buckets: tuple[BucketComparison, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "grain_type": self.grain_type,
            "policy_version": self.policy_version,
            "state_epoch": self.state_epoch,
            "as_of_ts": self.as_of_ts,
            "ref_count": self.ref_count,
            "cur_count": self.cur_count,
            "mean_shift": self.mean_shift,
            "variance_ratio": self.variance_ratio,
            "histogram_divergence": self.histogram_divergence,
            "positive_rate_ref": self.positive_rate_ref,
            "positive_rate_cur": self.positive_rate_cur,
            "empty_bucket_count": self.empty_bucket_count,
            "level": self.level.value,
            "reasons": list(self.reasons),
            "buckets": [b.to_dict() for b in self.buckets],
        }
