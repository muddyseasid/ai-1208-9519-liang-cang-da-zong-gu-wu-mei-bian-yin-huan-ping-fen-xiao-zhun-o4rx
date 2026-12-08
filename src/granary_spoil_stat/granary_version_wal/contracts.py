from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class VersionWalError(Exception):
    """Base error raised by the persistent policy and ledger WAL."""


class VersionConflictError(VersionWalError):
    """Raised when an optimistic-lock version check fails."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Policy version conflict: expected {expected_version}, active is {actual_version}"
        )


class VersionNotFoundError(VersionWalError):
    """Raised when a requested policy version does not exist."""


class IdempotencyMismatchError(VersionWalError):
    """Raised when an idempotency key is reused with conflicting payload."""


class AssayNotFoundError(VersionWalError):
    """Raised when an assay identifier cannot be located for retraction."""


class AssayRevisionStatus(str, Enum):
    ACTIVE = "active"
    RETRACTED = "retracted"
    SUPERSEDED = "superseded"


@dataclass(frozen=True)
class PolicyVersionRecord:
    version: int
    version_tag: str
    parent_version: int | None
    is_active: bool
    is_rolled_back: bool
    params: dict[str, Any]
    checksum: str
    created_at: float
    note: str = ""

    def section(self, key: str) -> dict[str, Any]:
        value = self.params.get(key, {})
        if not isinstance(value, dict):
            return {}
        return dict(value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "version_tag": self.version_tag,
            "parent_version": self.parent_version,
            "is_active": self.is_active,
            "is_rolled_back": self.is_rolled_back,
            "checksum": self.checksum,
            "created_at": self.created_at,
            "note": self.note,
            "params": self.params,
        }


@dataclass(frozen=True)
class StateEpochToken:
    policy_version: int
    state_epoch: int
    checksum: str
    updated_at: float

    def matches(self, other: StateEpochToken | None) -> bool:
        if other is None:
            return False
        return (
            self.policy_version == other.policy_version
            and self.state_epoch == other.state_epoch
            and self.checksum == other.checksum
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "state_epoch": self.state_epoch,
            "checksum": self.checksum,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class AssayRevisionEntry:
    assay_id: str
    revision_no: int
    bin_id: str
    grain_type: str
    sample_event_ts: float
    lab_arrival_ts: float
    mold_cfu_g: float
    aflatoxin_ppb: float
    spoilage_confirmed: bool
    stratum_propensity: float
    status: AssayRevisionStatus
    policy_version: int
    created_at: float
    reason: str = ""
    # Business time at which a retraction became known; None while not voided.
    voided_at_ts: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "assay_id": self.assay_id,
            "revision_no": self.revision_no,
            "bin_id": self.bin_id,
            "grain_type": self.grain_type,
            "sample_event_ts": self.sample_event_ts,
            "lab_arrival_ts": self.lab_arrival_ts,
            "mold_cfu_g": self.mold_cfu_g,
            "aflatoxin_ppb": self.aflatoxin_ppb,
            "spoilage_confirmed": self.spoilage_confirmed,
            "stratum_propensity": self.stratum_propensity,
            "status": self.status.value,
            "policy_version": self.policy_version,
            "created_at": self.created_at,
            "reason": self.reason,
            "voided_at_ts": self.voided_at_ts,
        }


@dataclass(frozen=True)
class InterventionSnapshot:
    ticket_id: str
    idempotency_key: str
    bin_id: str
    event_ts: float
    policy_version: int
    state_epoch: int
    action_code: str
    risk_prob: float
    expected_loss_cny: float
    energy_cost_cny: float
    ood_flagged: bool
    drift_level: str
    payload: dict[str, Any] = field(default_factory=dict)
    superseded_by: str | None = None
    created_at: float = 0.0
    replayed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "idempotency_key": self.idempotency_key,
            "bin_id": self.bin_id,
            "event_ts": self.event_ts,
            "policy_version": self.policy_version,
            "state_epoch": self.state_epoch,
            "action_code": self.action_code,
            "risk_prob": self.risk_prob,
            "expected_loss_cny": self.expected_loss_cny,
            "energy_cost_cny": self.energy_cost_cny,
            "ood_flagged": self.ood_flagged,
            "drift_level": self.drift_level,
            "payload": self.payload,
            "superseded_by": self.superseded_by,
            "created_at": self.created_at,
            "replayed": self.replayed,
        }
