from __future__ import annotations

import hashlib
from typing import Any

from granary_spoil_stat.granary_version_wal.service import GranaryVersionWal
from granary_spoil_stat.spoilage_prob_calib.contracts import CalibratedSpoilageAssessment
from granary_spoil_stat.storage_drift_monitor.contracts import DriftLevel, DriftReport
from granary_spoil_stat.ventilation_arbiter.contracts import (
    ActionCostEvaluation,
    ArbiterError,
    InterventionAction,
    InterventionDecision,
)


class VentilationArbiter:
    """Balances catastrophic whole-bin mold loss against aeration/fumigation cost and logs orders."""

    def __init__(self, wal: GranaryVersionWal) -> None:
        self._wal = wal

    @staticmethod
    def build_idempotency_key(
        bin_id: str,
        event_ts: float,
        policy_version: int,
        state_epoch: int,
        grain_tons: float,
    ) -> str:
        raw = f"{bin_id}|{event_ts:.6f}|{policy_version}|{state_epoch}|{grain_tons:.3f}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def _unit_price_for(self, grain_type: str, baselines: dict[str, Any]) -> float:
        entry = baselines.get(grain_type) or {}
        return float(entry.get("unit_price_cny_per_ton", 2800.0))

    def adjudicate(
        self,
        assessment: CalibratedSpoilageAssessment,
        grain_tons: float,
        drift_report: DriftReport | None = None,
        supersedes_ticket_id: str | None = None,
        persist: bool = True,
    ) -> InterventionDecision:
        if grain_tons <= 0.0:
            raise ArbiterError(f"grain_tons must be positive, got {grain_tons}")
        token = self._wal.current_epoch_token()
        if (
            assessment.policy_version != token.policy_version
            or assessment.state_epoch != token.state_epoch
        ):
            raise ArbiterError(
                f"Cannot adjudicate stale assessment version "
                f"{assessment.policy_version}/{assessment.state_epoch} against active "
                f"{token.policy_version}/{token.state_epoch}"
            )

        policy = self._wal.get_active_policy()
        arb = policy.section("arbitration")
        baselines = policy.section("grain_baselines")

        unit_price = self._unit_price_for(assessment.grain_type, baselines)
        salvage_ratio = float(arb.get("salvage_loss_ratio", 0.32))
        drift_level = DriftLevel.INSUFFICIENT_DATA if drift_report is None else drift_report.level
        tightening = float(arb.get("drift_margin_tightening", 0.08))

        effective_prob = max(0.0, min(1.0, float(assessment.calibrated_prob)))
        rationale: list[str] = []
        if drift_level == DriftLevel.CRITICAL:
            effective_prob = min(0.999, effective_prob + tightening)
            rationale.append(f"critical_drift_margin_applied:+{tightening:.2f}")
        elif drift_level == DriftLevel.DEGENERATE_SINGLE_CLASS:
            effective_prob = min(0.999, effective_prob + 0.5 * tightening)
            rationale.append("single_class_drift_caution_applied")

        bin_at_risk_value = float(grain_tons) * unit_price * salvage_ratio
        unmitigated_loss = bin_at_risk_value * effective_prob

        action_specs = (
            (
                InterventionAction.HOLD_MONITOR,
                0.0,
                0.0,
            ),
            (
                InterventionAction.AERATE_LOW,
                float(arb.get("aerate_low_cost_cny_per_ton", 3.5)) * grain_tons,
                float(arb.get("aerate_low_risk_reduction", 0.38)),
            ),
            (
                InterventionAction.AERATE_INTENSIVE,
                float(arb.get("aerate_intensive_cost_cny_per_ton", 11.0)) * grain_tons,
                float(arb.get("aerate_intensive_risk_reduction", 0.72)),
            ),
            (
                InterventionAction.FUMIGATE_EMERGENCY,
                float(arb.get("fumigate_cost_cny_per_ton", 28.0)) * grain_tons,
                float(arb.get("fumigate_risk_reduction", 0.94)),
            ),
        )

        candidates: list[ActionCostEvaluation] = []
        for action, op_cost, reduction in action_specs:
            residual = unmitigated_loss * max(0.0, 1.0 - reduction)
            candidates.append(
                ActionCostEvaluation(
                    action=action,
                    residual_spoilage_loss_cny=residual,
                    operating_cost_cny=op_cost,
                    total_expected_cost_cny=residual + op_cost,
                )
            )

        best = min(candidates, key=lambda c: (c.total_expected_cost_cny, c.operating_cost_cny))
        chosen = best.action
        chosen_op = best.operating_cost_cny
        chosen_total = best.total_expected_cost_cny

        watch_floor = float(arb.get("watch_prob_floor", 0.12))
        intensive_floor = float(arb.get("intensive_prob_floor", 0.35))
        fumigate_floor = float(arb.get("fumigate_prob_floor", 0.68))

        if effective_prob < watch_floor and chosen != InterventionAction.HOLD_MONITOR:
            # Guard against unnecessary fan energy burn on low-risk cold bins
            hold_eval = candidates[0]
            if hold_eval.total_expected_cost_cny <= chosen_total * 1.15:
                chosen = InterventionAction.HOLD_MONITOR
                chosen_op = hold_eval.operating_cost_cny
                chosen_total = hold_eval.total_expected_cost_cny
                rationale.append("low_risk_energy_guard_kept_hold")

        if effective_prob >= fumigate_floor and chosen != InterventionAction.FUMIGATE_EMERGENCY:
            fum_eval = candidates[3]
            chosen = InterventionAction.FUMIGATE_EMERGENCY
            chosen_op = fum_eval.operating_cost_cny
            chosen_total = fum_eval.total_expected_cost_cny
            rationale.append(f"high_risk_floor_triggered:{effective_prob:.3f}")

        if assessment.ood.ood_detected:
            rationale.append("ood_override:" + ",".join(assessment.ood.reasons))
            if (
                assessment.ood.fault_channel_count >= 2
                or chosen == InterventionAction.HOLD_MONITOR
                or effective_prob < intensive_floor
            ):
                chosen = InterventionAction.MANUAL_SAMPLING_HOLD
                chosen_op = float(arb.get("aerate_low_cost_cny_per_ton", 3.5)) * min(grain_tons, 150.0)
                chosen_total = unmitigated_loss * 0.75 + chosen_op
            elif chosen == InterventionAction.AERATE_LOW:
                inten_eval = candidates[2]
                chosen = InterventionAction.AERATE_INTENSIVE
                chosen_op = inten_eval.operating_cost_cny
                chosen_total = inten_eval.total_expected_cost_cny

        if not rationale:
            rationale.append(f"min_expected_cost_selected:{chosen.value}")

        idem_key = self.build_idempotency_key(
            bin_id=assessment.bin_id,
            event_ts=assessment.event_ts,
            policy_version=token.policy_version,
            state_epoch=token.state_epoch,
            grain_tons=grain_tons,
        )
        ticket_id = f"VO-v{token.policy_version}-e{token.state_epoch}-{idem_key[:10]}"

        replayed = False
        if persist:
            snap = self._wal.record_intervention(
                ticket_id=ticket_id,
                idempotency_key=idem_key,
                bin_id=assessment.bin_id,
                event_ts=assessment.event_ts,
                policy_version=token.policy_version,
                state_epoch=token.state_epoch,
                action_code=chosen.value,
                risk_prob=effective_prob,
                expected_loss_cny=unmitigated_loss,
                energy_cost_cny=chosen_op,
                ood_flagged=assessment.ood.ood_detected,
                drift_level=drift_level.value,
                payload={
                    "grain_type": assessment.grain_type,
                    "grain_tons": grain_tons,
                    "rationale": rationale,
                    "dominant_tier": assessment.dominant_tier.value,
                    "candidates": [c.to_dict() for c in candidates],
                },
                supersedes_ticket_id=supersedes_ticket_id,
            )
            ticket_id = snap.ticket_id
            replayed = snap.replayed

        return InterventionDecision(
            ticket_id=ticket_id,
            idempotency_key=idem_key,
            bin_id=assessment.bin_id,
            grain_type=assessment.grain_type,
            event_ts=assessment.event_ts,
            grain_tons=float(grain_tons),
            action=chosen,
            calibrated_prob=effective_prob,
            expected_unmitigated_loss_cny=unmitigated_loss,
            selected_operating_cost_cny=chosen_op,
            selected_total_cost_cny=chosen_total,
            ood_flagged=assessment.ood.ood_detected,
            drift_level=drift_level.value,
            policy_version=token.policy_version,
            state_epoch=token.state_epoch,
            replayed=replayed,
            supersedes_ticket_id=supersedes_ticket_id,
            rationale=tuple(rationale),
            candidates=tuple(candidates),
        )
