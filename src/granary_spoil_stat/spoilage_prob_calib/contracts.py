from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class CalibrationError(ValueError):
    """Raised when invalid non-finite scores or malformed calibration parameters occur."""


class SpoilageSeverityTier(str, Enum):
    SAFE = "safe"
    WATCH = "watch"
    MOLD_RISK = "mold_risk"
    CRITICAL_FERMENTATION = "critical_fermentation"


@dataclass(frozen=True)
class CalibrationConfig:
    temperature: float
    slope: float
    intercept: float
    feature_weights: dict[str, float]
    piecewise_knots: tuple[tuple[float, float], ...]
    ood_z_threshold: float
    ood_norm_threshold: float
    ood_prob_cap: float
    ood_prob_floor: float


@dataclass(frozen=True)
class OodDiagnostic:
    ood_detected: bool
    max_abs_z: float
    feature_norm: float
    fault_channel_count: int
    contradiction_score: float
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ood_detected": self.ood_detected,
            "max_abs_z": self.max_abs_z,
            "feature_norm": self.feature_norm,
            "fault_channel_count": self.fault_channel_count,
            "contradiction_score": self.contradiction_score,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class CalibratedSpoilageAssessment:
    bin_id: str
    grain_type: str
    event_ts: float
    policy_version: int
    state_epoch: int
    raw_logit: float
    calibrated_logit: float
    uncalibrated_prob: float
    calibrated_prob: float
    tier_probs: dict[str, float]
    dominant_tier: SpoilageSeverityTier
    ood: OodDiagnostic
    prior_logit_offset: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_id": self.bin_id,
            "grain_type": self.grain_type,
            "event_ts": self.event_ts,
            "policy_version": self.policy_version,
            "state_epoch": self.state_epoch,
            "raw_logit": self.raw_logit,
            "calibrated_logit": self.calibrated_logit,
            "uncalibrated_prob": self.uncalibrated_prob,
            "calibrated_prob": self.calibrated_prob,
            "tier_probs": dict(self.tier_probs),
            "dominant_tier": self.dominant_tier.value,
            "ood": self.ood.to_dict(),
            "prior_logit_offset": self.prior_logit_offset,
        }


@dataclass(frozen=True)
class CalibrationMetrics:
    sample_count: int
    brier_score: float
    expected_calibration_error: float
    non_empty_bins: int
    degenerate: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "brier_score": self.brier_score,
            "expected_calibration_error": self.expected_calibration_error,
            "non_empty_bins": self.non_empty_bins,
            "degenerate": self.degenerate,
        }
