from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class AssayCorrectorError(ValueError):
    """Raised when assay delay alignment or weighting inputs are invalid."""


@dataclass(frozen=True)
class BinRiskPrior:
    bin_id: str
    grain_type: str
    as_of_ts: float
    policy_version: int
    state_epoch: int
    raw_assay_count: int
    raw_positive_count: int
    raw_rate: float
    weighted_depot_rate: float
    shrunk_rate: float
    prior_logit_offset: float
    effective_sample_size: float
    causal_assay_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_id": self.bin_id,
            "grain_type": self.grain_type,
            "as_of_ts": self.as_of_ts,
            "policy_version": self.policy_version,
            "state_epoch": self.state_epoch,
            "raw_assay_count": self.raw_assay_count,
            "raw_positive_count": self.raw_positive_count,
            "raw_rate": self.raw_rate,
            "weighted_depot_rate": self.weighted_depot_rate,
            "shrunk_rate": self.shrunk_rate,
            "prior_logit_offset": self.prior_logit_offset,
            "effective_sample_size": self.effective_sample_size,
            "causal_assay_ids": list(self.causal_assay_ids),
        }


@dataclass(frozen=True)
class BinRiskPriorBounds:
    """Optimistic/pessimistic prior envelopes over assays still pending at ``as_of_ts``."""

    bin_id: str
    grain_type: str
    as_of_ts: float
    lower: BinRiskPrior
    upper: BinRiskPrior
    pending_assay_ids: tuple[str, ...]
    earliest_pending_arrival_ts: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_id": self.bin_id,
            "grain_type": self.grain_type,
            "as_of_ts": self.as_of_ts,
            "lower": self.lower.to_dict(),
            "upper": self.upper.to_dict(),
            "pending_assay_ids": list(self.pending_assay_ids),
            "earliest_pending_arrival_ts": self.earliest_pending_arrival_ts,
        }


@dataclass(frozen=True)
class RetroactiveAlignmentResult:
    bin_id: str
    grain_type: str
    as_of_ts: float
    previous_rate: float | None
    updated_rate: float
    rate_delta: float
    active_causal_count: int
    retracted_count: int
    policy_version: int
    state_epoch: int
    baseline_refresh_required: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_id": self.bin_id,
            "grain_type": self.grain_type,
            "as_of_ts": self.as_of_ts,
            "previous_rate": self.previous_rate,
            "updated_rate": self.updated_rate,
            "rate_delta": self.rate_delta,
            "active_causal_count": self.active_causal_count,
            "retracted_count": self.retracted_count,
            "policy_version": self.policy_version,
            "state_epoch": self.state_epoch,
            "baseline_refresh_required": self.baseline_refresh_required,
        }
