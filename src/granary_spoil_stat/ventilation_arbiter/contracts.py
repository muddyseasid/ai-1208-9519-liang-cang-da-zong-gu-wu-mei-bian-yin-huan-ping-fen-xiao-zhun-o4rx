from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ArbiterError(ValueError):
    """Raised when arbitration receives stale version state or invalid tonnage."""


class InterventionAction(str, Enum):
    HOLD_MONITOR = "hold_monitor"
    AERATE_LOW = "aerate_low"
    AERATE_INTENSIVE = "aerate_intensive"
    FUMIGATE_EMERGENCY = "fumigate_emergency"
    MANUAL_SAMPLING_HOLD = "manual_sampling_hold"


@dataclass(frozen=True)
class ActionCostEvaluation:
    action: InterventionAction
    residual_spoilage_loss_cny: float
    operating_cost_cny: float
    total_expected_cost_cny: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "residual_spoilage_loss_cny": round(self.residual_spoilage_loss_cny, 2),
            "operating_cost_cny": round(self.operating_cost_cny, 2),
            "total_expected_cost_cny": round(self.total_expected_cost_cny, 2),
        }


@dataclass(frozen=True)
class InterventionDecision:
    ticket_id: str
    idempotency_key: str
    bin_id: str
    grain_type: str
    event_ts: float
    grain_tons: float
    action: InterventionAction
    calibrated_prob: float
    expected_unmitigated_loss_cny: float
    selected_operating_cost_cny: float
    selected_total_cost_cny: float
    ood_flagged: bool
    drift_level: str
    policy_version: int
    state_epoch: int
    replayed: bool
    supersedes_ticket_id: str | None
    rationale: tuple[str, ...]
    candidates: tuple[ActionCostEvaluation, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "idempotency_key": self.idempotency_key,
            "bin_id": self.bin_id,
            "grain_type": self.grain_type,
            "event_ts": self.event_ts,
            "grain_tons": self.grain_tons,
            "action": self.action.value,
            "calibrated_prob": self.calibrated_prob,
            "expected_unmitigated_loss_cny": round(self.expected_unmitigated_loss_cny, 2),
            "selected_operating_cost_cny": round(self.selected_operating_cost_cny, 2),
            "selected_total_cost_cny": round(self.selected_total_cost_cny, 2),
            "ood_flagged": self.ood_flagged,
            "drift_level": self.drift_level,
            "policy_version": self.policy_version,
            "state_epoch": self.state_epoch,
            "replayed": self.replayed,
            "supersedes_ticket_id": self.supersedes_ticket_id,
            "rationale": list(self.rationale),
            "candidates": [c.to_dict() for c in self.candidates],
        }
