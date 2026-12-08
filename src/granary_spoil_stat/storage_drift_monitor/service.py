from __future__ import annotations

import math
from typing import Iterable, Sequence

from granary_spoil_stat.grain_norm_transform.contracts import NormalizedFeatureVector
from granary_spoil_stat.granary_moment_tracker.service import RunningScalarMoments
from granary_spoil_stat.granary_version_wal.contracts import StateEpochToken
from granary_spoil_stat.granary_version_wal.service import GranaryVersionWal
from granary_spoil_stat.storage_drift_monitor.contracts import (
    BucketComparison,
    DriftLevel,
    DriftObservation,
    DriftReport,
)


class StorageDriftMonitor:
    """Sliding-window seasonal grain drift monitor with empty-bucket and version-epoch guards."""

    def __init__(self, wal: GranaryVersionWal) -> None:
        self._wal = wal
        self._cached_token: StateEpochToken | None = None
        self._ref_by_grain: dict[str, list[DriftObservation]] = {}
        self._cur_by_grain: dict[str, list[DriftObservation]] = {}
        self._report_cache: dict[tuple[str, int], DriftReport] = {}
        self._cache_invalidations: int = 0

    @property
    def cache_invalidations(self) -> int:
        return self._cache_invalidations

    def _sync_state_epoch(self) -> tuple[StateEpochToken, dict[str, float]]:
        live = self._wal.current_epoch_token()
        if self._cached_token is None or not live.matches(self._cached_token):
            self._report_cache.clear()
            self._cached_token = live
            self._cache_invalidations += 1
        raw = self._wal.get_active_policy().section("drift")
        cfg = {
            "window_seconds": float(raw.get("window_seconds", 604800.0)),
            "min_window_samples": float(raw.get("min_window_samples", 12)),
            "histogram_bins": float(raw.get("histogram_bins", 8)),
            "warn_divergence": float(raw.get("warn_divergence", 0.12)),
            "critical_divergence": float(raw.get("critical_divergence", 0.28)),
            "warn_mean_shift": float(raw.get("warn_mean_shift", 1.0)),
            "critical_mean_shift": float(raw.get("critical_mean_shift", 2.0)),
        }
        return live, cfg

    @staticmethod
    def observation_from_features(
        features: NormalizedFeatureVector,
        composite_score: float | None = None,
        spoilage_label: bool | None = None,
    ) -> DriftObservation:
        score = (
            float(composite_score)
            if composite_score is not None
            else (0.35 * features.temp_z + 0.40 * features.moisture_z + 0.25 * features.co2_z)
        )
        return DriftObservation(
            bin_id=features.bin_id,
            grain_type=features.grain_type.value,
            event_ts=features.event_ts,
            composite_score=score,
            temp_z=features.temp_z,
            moisture_z=features.moisture_z,
            co2_z=features.co2_z,
            spoilage_label=spoilage_label,
        )

    def set_reference_baseline(
        self,
        grain_type: str,
        observations: Iterable[DriftObservation],
    ) -> int:
        key = str(grain_type).strip().lower()
        items = list(observations)
        self._ref_by_grain[key] = items
        self._report_cache.clear()
        return len(items)

    def record_observation(self, obs: DriftObservation, as_reference: bool = False) -> None:
        key = str(obs.grain_type).strip().lower()
        target = self._ref_by_grain if as_reference else self._cur_by_grain
        target.setdefault(key, []).append(obs)
        self._report_cache.clear()

    def record_batch(
        self,
        observations: Iterable[DriftObservation],
        as_reference: bool = False,
    ) -> int:
        count = 0
        for obs in observations:
            self.record_observation(obs, as_reference=as_reference)
            count += 1
        return count

    def invalidate_and_reset_window(self, grain_type: str | None = None) -> None:
        if grain_type is None:
            self._cur_by_grain.clear()
        else:
            self._cur_by_grain.pop(str(grain_type).strip().lower(), None)
        self._report_cache.clear()
        self._cache_invalidations += 1

    @staticmethod
    def _aggregate_moments(
        values: Sequence[float],
        chunk_size: int = 32,
    ) -> RunningScalarMoments:
        if not values:
            return RunningScalarMoments()
        merged = RunningScalarMoments()
        for start in range(0, len(values), max(1, chunk_size)):
            part = RunningScalarMoments()
            part.update_many(values[start : start + chunk_size])
            merged = merged.combine(part)
        return merged

    @staticmethod
    def _compute_histogram_divergence(
        ref_scores: Sequence[float],
        cur_scores: Sequence[float],
        num_bins: int,
        smoothing_alpha: float = 0.5,
    ) -> tuple[float, int, tuple[BucketComparison, ...]]:
        bins = max(2, int(num_bins))
        sorted_ref = sorted(float(v) for v in ref_scores)
        all_vals = sorted_ref + [float(v) for v in cur_scores]
        lo = min(all_vals)
        hi = max(all_vals)
        if hi - lo <= 1e-12:
            lo -= 0.5
            hi += 0.5

        # Build interior cutpoints from reference quantiles with midpoint tie-smoothing
        cutpoints: list[float] = []
        n_ref = len(sorted_ref)
        for j in range(1, bins):
            pos = int(j * n_ref / bins)
            pos = max(1, min(n_ref - 1, pos))
            mid = 0.5 * (sorted_ref[pos - 1] + sorted_ref[pos])
            if sorted_ref[pos] > sorted_ref[pos - 1] and (not cutpoints or mid > cutpoints[-1] + 1e-12):
                cutpoints.append(mid)
        if not cutpoints:
            width = (hi - lo) / bins
            cutpoints = [lo + j * width for j in range(1, bins)]
        else:
            # Ensure tail beyond reference max has a dedicated upper bucket when current shifts out
            ref_max = sorted_ref[-1]
            ref_span = max(1e-6, sorted_ref[-1] - sorted_ref[0])
            upper_edge = ref_max + 0.25 * ref_span
            if hi > upper_edge and upper_edge > cutpoints[-1] + 1e-12:
                cutpoints.append(upper_edge)
            lower_edge = sorted_ref[0] - 0.25 * ref_span
            if lo < lower_edge and lower_edge < cutpoints[0] - 1e-12:
                cutpoints.insert(0, lower_edge)

        eff_bins = len(cutpoints) + 1
        edges = [lo] + cutpoints + [hi]

        def _bin_index(value: float) -> int:
            for idx, cut in enumerate(cutpoints):
                if value <= cut:
                    return idx
            return len(cutpoints)

        ref_counts = [0] * eff_bins
        cur_counts = [0] * eff_bins
        for val in ref_scores:
            ref_counts[_bin_index(float(val))] += 1
        for val in cur_scores:
            cur_counts[_bin_index(float(val))] += 1

        ref_denom = len(ref_scores) + smoothing_alpha * eff_bins
        cur_denom = len(cur_scores) + smoothing_alpha * eff_bins
        divergence = 0.0
        empty_buckets = 0
        comparisons: list[BucketComparison] = []
        for idx in range(eff_bins):
            rc = ref_counts[idx]
            cc = cur_counts[idx]
            if rc == 0 or cc == 0:
                empty_buckets += 1
            p_ref = (rc + smoothing_alpha) / ref_denom
            p_cur = (cc + smoothing_alpha) / cur_denom
            contrib = (p_cur - p_ref) * math.log(p_cur / p_ref)
            divergence += contrib
            comparisons.append(
                BucketComparison(
                    bucket_index=idx,
                    lower=edges[idx],
                    upper=edges[idx + 1],
                    ref_count=rc,
                    cur_count=cc,
                    ref_share=p_ref,
                    cur_share=p_cur,
                    divergence_contrib=contrib,
                )
            )
        return max(0.0, divergence), empty_buckets, tuple(comparisons)

    @staticmethod
    def _label_positive_rate(observations: Sequence[DriftObservation]) -> tuple[float | None, int, bool]:
        labeled = [obs.spoilage_label for obs in observations if obs.spoilage_label is not None]
        if not labeled:
            return None, 0, False
        pos = sum(1 for flag in labeled if flag)
        rate = pos / len(labeled)
        single_class = (pos == 0) or (pos == len(labeled))
        return rate, len(labeled), single_class

    def evaluate_drift(
        self,
        grain_type: str,
        as_of_ts: float,
        window_seconds: float | None = None,
    ) -> DriftReport:
        key = str(grain_type).strip().lower()
        token, cfg = self._sync_state_epoch()
        win_sec = cfg["window_seconds"] if window_seconds is None else float(window_seconds)
        min_samples = int(cfg["min_window_samples"])
        cache_key = (key, int(round(float(as_of_ts))))
        if window_seconds is None and cache_key in self._report_cache:
            return self._report_cache[cache_key]

        ref_obs = [
            obs for obs in self._ref_by_grain.get(key, []) if obs.event_ts <= as_of_ts
        ]
        cur_obs = [
            obs
            for obs in self._cur_by_grain.get(key, [])
            if (as_of_ts - win_sec) <= obs.event_ts <= as_of_ts
        ]

        ref_rate, ref_labeled_cnt, ref_single = self._label_positive_rate(ref_obs)
        cur_rate, cur_labeled_cnt, cur_single = self._label_positive_rate(cur_obs)

        if len(ref_obs) < min_samples or len(cur_obs) < min_samples:
            report = DriftReport(
                grain_type=key,
                policy_version=token.policy_version,
                state_epoch=token.state_epoch,
                as_of_ts=float(as_of_ts),
                ref_count=len(ref_obs),
                cur_count=len(cur_obs),
                mean_shift=0.0,
                variance_ratio=1.0,
                histogram_divergence=0.0,
                positive_rate_ref=ref_rate,
                positive_rate_cur=cur_rate,
                empty_bucket_count=0,
                level=DriftLevel.INSUFFICIENT_DATA,
                reasons=(
                    f"insufficient_samples:ref={len(ref_obs)},cur={len(cur_obs)},min={min_samples}",
                ),
                buckets=(),
            )
            if window_seconds is None:
                self._report_cache[cache_key] = report
            return report

        ref_scores = [obs.composite_score for obs in ref_obs]
        cur_scores = [obs.composite_score for obs in cur_obs]
        ref_mom = self._aggregate_moments(ref_scores)
        cur_mom = self._aggregate_moments(cur_scores)

        ref_std = ref_mom.std(ddof=0)
        if ref_std <= 1e-9:
            mean_shift = abs(cur_mom.mean - ref_mom.mean)
            variance_ratio = 1.0 if cur_mom.variance(ddof=0) <= 1e-12 else 10.0
        else:
            mean_shift = abs(cur_mom.mean - ref_mom.mean) / ref_std
            variance_ratio = max(0.0, cur_mom.variance(ddof=0)) / max(1e-12, ref_mom.variance(ddof=0))

        hist_div, empty_buckets, buckets = self._compute_histogram_divergence(
            ref_scores,
            cur_scores,
            num_bins=int(cfg["histogram_bins"]),
        )

        reasons: list[str] = []
        if hist_div >= cfg["critical_divergence"] or mean_shift >= cfg["critical_mean_shift"]:
            level = DriftLevel.CRITICAL
            reasons.append(f"critical_shift:div={hist_div:.3f},mean_shift={mean_shift:.3f}")
        elif cur_labeled_cnt >= min_samples and cur_single and (
            ref_labeled_cnt == 0 or not ref_single or ref_rate != cur_rate
        ):
            level = DriftLevel.DEGENERATE_SINGLE_CLASS
            label_tag = "all_positive" if cur_rate == 1.0 else "all_negative"
            reasons.append(f"single_class_window:{label_tag}")
        elif hist_div >= cfg["warn_divergence"] or mean_shift >= cfg["warn_mean_shift"]:
            level = DriftLevel.WATCH
            reasons.append(f"moderate_shift:div={hist_div:.3f},mean_shift={mean_shift:.3f}")
        else:
            level = DriftLevel.STABLE
            reasons.append("within_seasonal_tolerance")

        if empty_buckets > 0:
            reasons.append(f"smoothed_empty_buckets:{empty_buckets}")

        report = DriftReport(
            grain_type=key,
            policy_version=token.policy_version,
            state_epoch=token.state_epoch,
            as_of_ts=float(as_of_ts),
            ref_count=len(ref_obs),
            cur_count=len(cur_obs),
            mean_shift=mean_shift,
            variance_ratio=variance_ratio,
            histogram_divergence=hist_div,
            positive_rate_ref=ref_rate,
            positive_rate_cur=cur_rate,
            empty_bucket_count=empty_buckets,
            level=level,
            reasons=tuple(reasons),
            buckets=buckets,
        )
        if window_seconds is None:
            self._report_cache[cache_key] = report
        return report

    def tracked_grain_types(self) -> list[str]:
        return sorted(set(self._ref_by_grain) | set(self._cur_by_grain))
