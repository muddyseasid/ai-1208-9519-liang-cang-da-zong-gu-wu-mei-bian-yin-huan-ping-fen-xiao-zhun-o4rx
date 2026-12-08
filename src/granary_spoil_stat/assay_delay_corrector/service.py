from __future__ import annotations

import math
from typing import Sequence

from granary_spoil_stat.assay_delay_corrector.contracts import (
    AssayCorrectorError,
    BinRiskPrior,
    BinRiskPriorBounds,
    RetroactiveAlignmentResult,
)
from granary_spoil_stat.bin_sensor_ingestor.contracts import GrainType
from granary_spoil_stat.granary_version_wal.contracts import (
    AssayRevisionEntry,
    AssayRevisionStatus,
    StateEpochToken,
)
from granary_spoil_stat.granary_version_wal.service import GranaryVersionWal


def _bounded_logit(prob: float, eps: float = 1e-6) -> float:
    clamped = max(eps, min(1.0 - eps, float(prob)))
    return math.log(clamped / (1.0 - clamped))


class AssayDelayCorrector:
    """Causal late-assay aligner with propensity reweighting and hierarchical small-bin smoothing."""

    def __init__(self, wal: GranaryVersionWal) -> None:
        self._wal = wal
        self._cached_token: StateEpochToken | None = None
        self._prior_cache: dict[tuple[str, str, int], BinRiskPrior] = {}
        self._last_bin_rate: dict[str, float] = {}
        self._cache_invalidations: int = 0

    @property
    def cache_invalidations(self) -> int:
        return self._cache_invalidations

    def _sync_epoch(self) -> tuple[StateEpochToken, dict[str, float]]:
        live = self._wal.current_epoch_token()
        if self._cached_token is None or not live.matches(self._cached_token):
            self._prior_cache.clear()
            self._cached_token = live
            self._cache_invalidations += 1
        cfg = self._wal.get_active_policy().section("assay_correction")
        params = {
            "min_propensity": max(1e-3, float(cfg.get("min_propensity", 0.05))),
            "prior_strength": max(0.5, float(cfg.get("prior_strength", 6.0))),
            "default_prior_rate": max(1e-4, min(0.999, float(cfg.get("default_prior_rate", 0.08)))),
            "max_weight_ratio": max(1.0, float(cfg.get("max_weight_ratio", 12.0))),
        }
        return live, params

    @staticmethod
    def _stabilized_weighted_rate(
        assays: Sequence[AssayRevisionEntry],
        min_propensity: float,
        max_weight_ratio: float,
        fallback_rate: float,
    ) -> tuple[float, float]:
        if not assays:
            return fallback_rate, 0.0
        clipped_props = [
            max(min_propensity, min(1.0, float(a.stratum_propensity))) for a in assays
        ]
        mean_prop = sum(clipped_props) / len(clipped_props)
        weights: list[float] = []
        weighted_pos = 0.0
        for assay, prop in zip(assays, clipped_props):
            raw_w = mean_prop / prop
            bounded_w = max(1.0 / max_weight_ratio, min(max_weight_ratio, raw_w))
            weights.append(bounded_w)
            if assay.spoilage_confirmed:
                weighted_pos += bounded_w
        sum_w = sum(weights)
        if sum_w <= 0.0:
            return fallback_rate, 0.0
        sum_w_sq = sum(w * w for w in weights)
        ess = (sum_w * sum_w) / sum_w_sq if sum_w_sq > 0.0 else 0.0
        rate = max(0.0, min(1.0, weighted_pos / sum_w))
        return rate, ess

    def _build_prior(
        self,
        bin_id: str,
        grain: GrainType,
        as_of_ts: float,
        token: StateEpochToken,
        params: dict[str, float],
        species_assays: Sequence[AssayRevisionEntry],
    ) -> BinRiskPrior:
        depot_rate, _ = self._stabilized_weighted_rate(
            species_assays,
            min_propensity=params["min_propensity"],
            max_weight_ratio=params["max_weight_ratio"],
            fallback_rate=params["default_prior_rate"],
        )

        bin_assays = [a for a in species_assays if a.bin_id == bin_id]
        raw_count = len(bin_assays)
        raw_pos = sum(1 for a in bin_assays if a.spoilage_confirmed)
        raw_rate = (raw_pos / raw_count) if raw_count > 0 else depot_rate

        bin_weighted_rate, bin_ess = self._stabilized_weighted_rate(
            bin_assays,
            min_propensity=params["min_propensity"],
            max_weight_ratio=params["max_weight_ratio"],
            fallback_rate=depot_rate,
        )

        # Shrink infrequent silos toward the propensity-adjusted species prevalence
        prior_strength = params["prior_strength"]
        shrunk_rate = (bin_ess * bin_weighted_rate + prior_strength * depot_rate) / (
            bin_ess + prior_strength
        )
        shrunk_rate = max(1e-4, min(1.0 - 1e-4, shrunk_rate))

        base_logit = _bounded_logit(params["default_prior_rate"])
        shrunk_logit = _bounded_logit(shrunk_rate)
        logit_offset = max(-3.0, min(3.0, shrunk_logit - base_logit))

        return BinRiskPrior(
            bin_id=bin_id,
            grain_type=grain.value,
            as_of_ts=float(as_of_ts),
            policy_version=token.policy_version,
            state_epoch=token.state_epoch,
            raw_assay_count=raw_count,
            raw_positive_count=raw_pos,
            raw_rate=raw_rate,
            weighted_depot_rate=depot_rate,
            shrunk_rate=shrunk_rate,
            prior_logit_offset=logit_offset,
            effective_sample_size=bin_ess,
            causal_assay_ids=tuple(a.assay_id for a in bin_assays),
        )

    def estimate_bin_prior(
        self,
        bin_id: str,
        grain_type: GrainType | str,
        as_of_ts: float,
    ) -> BinRiskPrior:
        if not bin_id:
            raise AssayCorrectorError("bin_id is required")
        grain = GrainType.parse(grain_type)
        token, params = self._sync_epoch()
        bucket_ts = int(round(float(as_of_ts)))
        cache_key = (bin_id, grain.value, bucket_ts)
        cached = self._prior_cache.get(cache_key)
        if cached is not None:
            return cached

        species_assays = self._wal.list_assay_revisions(
            grain_type=grain.value,
            as_of_ts=as_of_ts,
            active_only=True,
        )
        prior = self._build_prior(bin_id, grain, as_of_ts, token, params, species_assays)
        self._prior_cache[cache_key] = prior
        self._last_bin_rate[bin_id] = prior.shrunk_rate
        return prior

    @staticmethod
    def _with_confirmation(
        assays: Sequence[AssayRevisionEntry],
        confirmed: bool,
    ) -> list[AssayRevisionEntry]:
        return [
            AssayRevisionEntry(
                assay_id=a.assay_id,
                revision_no=a.revision_no,
                bin_id=a.bin_id,
                grain_type=a.grain_type,
                sample_event_ts=a.sample_event_ts,
                lab_arrival_ts=a.lab_arrival_ts,
                mold_cfu_g=a.mold_cfu_g,
                aflatoxin_ppb=a.aflatoxin_ppb,
                spoilage_confirmed=confirmed,
                stratum_propensity=a.stratum_propensity,
                status=a.status,
                policy_version=a.policy_version,
                created_at=a.created_at,
                reason=a.reason,
                voided_at_ts=a.voided_at_ts,
            )
            for a in assays
        ]

    def estimate_bin_prior_bounds(
        self,
        bin_id: str,
        grain_type: GrainType | str,
        as_of_ts: float,
    ) -> BinRiskPriorBounds:
        """Envelope of the bin prior over every outcome of the still-pending assays.

        The lower bound assumes every pending receipt comes back negative, the
        upper bound assumes every one comes back positive; both fold the pending
        slips into the same propensity-weighted, shrinkage-smoothed estimator so
        the envelope brackets whatever the late lab reports can induce.
        """
        if not bin_id:
            raise AssayCorrectorError("bin_id is required")
        grain = GrainType.parse(grain_type)
        token, params = self._sync_epoch()
        causal = self._wal.list_assay_revisions(
            grain_type=grain.value,
            as_of_ts=as_of_ts,
            active_only=True,
        )
        pending = self._wal.list_pending_assays(as_of_ts, grain_type=grain.value)

        lower = self._build_prior(
            bin_id,
            grain,
            as_of_ts,
            token,
            params,
            [*causal, *self._with_confirmation(pending, False)],
        )
        upper = self._build_prior(
            bin_id,
            grain,
            as_of_ts,
            token,
            params,
            [*causal, *self._with_confirmation(pending, True)],
        )
        pending_ids = tuple(a.assay_id for a in pending)
        earliest = min((a.lab_arrival_ts for a in pending), default=None)
        return BinRiskPriorBounds(
            bin_id=bin_id,
            grain_type=grain.value,
            as_of_ts=float(as_of_ts),
            lower=lower,
            upper=upper,
            pending_assay_ids=pending_ids,
            earliest_pending_arrival_ts=earliest,
        )

    def realign_after_revision(
        self,
        bin_id: str,
        grain_type: GrainType | str,
        as_of_ts: float,
    ) -> RetroactiveAlignmentResult:
        prev_rate = self._last_bin_rate.get(bin_id)
        updated = self.estimate_bin_prior(bin_id, grain_type, as_of_ts)
        all_bin_revs = self._wal.list_assay_revisions(bin_id=bin_id, active_only=False)
        retracted_cnt = sum(1 for r in all_bin_revs if r.status == AssayRevisionStatus.RETRACTED)
        delta = 0.0 if prev_rate is None else (updated.shrunk_rate - prev_rate)
        refresh_needed = (prev_rate is None) or (abs(delta) > 1e-6) or (retracted_cnt > 0)
        return RetroactiveAlignmentResult(
            bin_id=bin_id,
            grain_type=updated.grain_type,
            as_of_ts=float(as_of_ts),
            previous_rate=prev_rate,
            updated_rate=updated.shrunk_rate,
            rate_delta=delta,
            active_causal_count=updated.raw_assay_count,
            retracted_count=retracted_cnt,
            policy_version=updated.policy_version,
            state_epoch=updated.state_epoch,
            baseline_refresh_required=refresh_needed,
        )

    def summarize_species_bias(
        self,
        grain_type: GrainType | str,
        as_of_ts: float,
    ) -> dict[str, float | int | str]:
        grain = GrainType.parse(grain_type)
        token, params = self._sync_epoch()
        assays = self._wal.list_assay_revisions(
            grain_type=grain.value,
            as_of_ts=as_of_ts,
            active_only=True,
        )
        naive_rate = (
            sum(1 for a in assays if a.spoilage_confirmed) / len(assays)
            if assays
            else params["default_prior_rate"]
        )
        weighted_rate, ess = self._stabilized_weighted_rate(
            assays,
            min_propensity=params["min_propensity"],
            max_weight_ratio=params["max_weight_ratio"],
            fallback_rate=params["default_prior_rate"],
        )
        return {
            "grain_type": grain.value,
            "policy_version": token.policy_version,
            "state_epoch": token.state_epoch,
            "assay_count": len(assays),
            "naive_positive_rate": naive_rate,
            "weighted_positive_rate": weighted_rate,
            "selection_bias_gap": naive_rate - weighted_rate,
            "effective_sample_size": ess,
        }
