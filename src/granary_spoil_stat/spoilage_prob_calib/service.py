from __future__ import annotations

import math
from typing import Sequence

from granary_spoil_stat.assay_delay_corrector.contracts import BinRiskPrior
from granary_spoil_stat.grain_norm_transform.contracts import NormalizedFeatureVector
from granary_spoil_stat.granary_version_wal.contracts import StateEpochToken
from granary_spoil_stat.granary_version_wal.service import GranaryVersionWal
from granary_spoil_stat.spoilage_prob_calib.contracts import (
    CalibratedSpoilageAssessment,
    CalibrationConfig,
    CalibrationError,
    CalibrationMetrics,
    OodDiagnostic,
    SpoilageSeverityTier,
)


def stable_sigmoid(logit: float) -> float:
    x = float(logit)
    if math.isnan(x):
        raise CalibrationError("Cannot transform NaN logit into probability")
    if math.isinf(x):
        return 1.0 if x > 0.0 else 0.0
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def stable_softplus(logit: float) -> float:
    x = float(logit)
    if math.isnan(x):
        raise CalibrationError("Cannot compute softplus on NaN")
    if math.isinf(x):
        return float("inf") if x > 0.0 else 0.0
    return max(x, 0.0) + math.log1p(math.exp(-abs(x)))


def stable_log_sum_exp(logits: Sequence[float]) -> float:
    if not logits:
        raise CalibrationError("Logit sequence cannot be empty")
    vals = [float(v) for v in logits]
    if any(math.isnan(v) for v in vals):
        raise CalibrationError("Logit sequence contains NaN")
    peak = max(vals)
    if math.isinf(peak):
        return peak
    shifted_sum = sum(math.exp(v - peak) for v in vals)
    return peak + math.log(shifted_sum)


def stable_softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        raise CalibrationError("Logit sequence cannot be empty")
    vals = [float(v) for v in logits]
    if any(math.isnan(v) for v in vals):
        raise CalibrationError("Logit sequence contains NaN")
    peak = max(vals)
    if math.isinf(peak):
        if peak > 0.0:
            flags = [1.0 if math.isinf(v) and v > 0.0 else 0.0 for v in vals]
            total = sum(flags)
            return [f / total for f in flags]
        return [1.0 / len(vals) for _ in vals]
    lse = stable_log_sum_exp(vals)
    probs = [math.exp(v - lse) for v in vals]
    total = sum(probs)
    return [p / total for p in probs]


class SpoilageProbCalibrator:
    """Numerically safe probability calibrator with OOD rejection and version-synced parameters."""

    def __init__(self, wal: GranaryVersionWal) -> None:
        self._wal = wal
        self._cached_token: StateEpochToken | None = None
        self._config: CalibrationConfig | None = None
        self._cache_reloads: int = 0

    @property
    def cache_reloads(self) -> int:
        return self._cache_reloads

    def _load_config(self) -> tuple[StateEpochToken, CalibrationConfig]:
        live = self._wal.current_epoch_token()
        if self._cached_token is not None and self._config is not None and live.matches(self._cached_token):
            return live, self._config
        raw = self._wal.get_active_policy().section("calibration")
        temperature = float(raw.get("temperature", 1.0))
        if temperature <= 0.0:
            raise CalibrationError(f"Calibration temperature must be positive, got {temperature}")
        raw_knots = raw.get("piecewise_knots") or [(0.0, 0.01), (0.5, 0.5), (1.0, 0.99)]
        parsed_knots = tuple(sorted((float(x), float(y)) for x, y in raw_knots))
        weights_raw = raw.get("feature_weights") or {}
        weights = {
            "temp_z": float(weights_raw.get("temp_z", 0.95)),
            "moisture_z": float(weights_raw.get("moisture_z", 1.35)),
            "co2_z": float(weights_raw.get("co2_z", 1.10)),
            "temp_moisture_cov_z": float(weights_raw.get("temp_moisture_cov_z", 0.40)),
        }
        cfg = CalibrationConfig(
            temperature=temperature,
            slope=float(raw.get("slope", 1.0)),
            intercept=float(raw.get("intercept", 0.0)),
            feature_weights=weights,
            piecewise_knots=parsed_knots,
            ood_z_threshold=float(raw.get("ood_z_threshold", 5.5)),
            ood_norm_threshold=float(raw.get("ood_norm_threshold", 7.5)),
            ood_prob_cap=float(raw.get("ood_prob_cap", 0.65)),
            ood_prob_floor=float(raw.get("ood_prob_floor", 0.35)),
        )
        self._config = cfg
        self._cached_token = live
        self._cache_reloads += 1
        return live, cfg

    @staticmethod
    def _apply_piecewise(prob: float, knots: Sequence[tuple[float, float]]) -> float:
        p = max(0.0, min(1.0, float(prob)))
        if len(knots) < 2:
            return p
        if p <= knots[0][0]:
            return max(0.0, min(1.0, knots[0][1]))
        if p >= knots[-1][0]:
            return max(0.0, min(1.0, knots[-1][1]))
        for idx in range(len(knots) - 1):
            x0, y0 = knots[idx]
            x1, y1 = knots[idx + 1]
            if x0 <= p <= x1:
                if x1 - x0 <= 1e-12:
                    return max(0.0, min(1.0, y1))
                frac = (p - x0) / (x1 - x0)
                return max(0.0, min(1.0, y0 + frac * (y1 - y0)))
        return p

    def calibrate_extreme_logit(self, raw_logit: float) -> float:
        _, cfg = self._load_config()
        scaled = (cfg.slope * float(raw_logit) + cfg.intercept) / cfg.temperature
        sig = stable_sigmoid(scaled)
        return self._apply_piecewise(sig, cfg.piecewise_knots)

    @staticmethod
    def _evaluate_ood(features: NormalizedFeatureVector, cfg: CalibrationConfig) -> OodDiagnostic:
        z_vals = (features.temp_z, features.moisture_z, features.co2_z)
        max_abs_z = max(abs(z) for z in z_vals)
        norm = math.sqrt(sum(z * z for z in z_vals))
        fault_cnt = len(features.fault_channels)

        # Detect physically discordant fermentation spikes or sensor divergence
        contradiction = 0.0
        if features.co2_z > 3.5 and features.temp_z < -1.0:
            contradiction = max(contradiction, features.co2_z - features.temp_z)
        if features.temp_z > 4.0 and features.moisture_z < -2.0:
            contradiction = max(contradiction, features.temp_z - features.moisture_z)
        if features.co2_z > 6.0:
            contradiction = max(contradiction, features.co2_z)

        reasons: list[str] = []
        if max_abs_z >= cfg.ood_z_threshold:
            reasons.append(f"extreme_channel_z:{max_abs_z:.2f}")
        if norm >= cfg.ood_norm_threshold:
            reasons.append(f"extreme_feature_norm:{norm:.2f}")
        if fault_cnt >= 2:
            reasons.append(f"multi_sensor_fault:{fault_cnt}")
        if features.effective_weight_ratio <= 0.0:
            reasons.append("zero_observed_channels")
        if contradiction >= 4.5:
            reasons.append(f"fermentation_or_channel_contradiction:{contradiction:.2f}")

        return OodDiagnostic(
            ood_detected=bool(reasons),
            max_abs_z=max_abs_z,
            feature_norm=norm,
            fault_channel_count=fault_cnt,
            contradiction_score=contradiction,
            reasons=tuple(reasons),
        )

    def assess(
        self,
        features: NormalizedFeatureVector,
        prior: BinRiskPrior | None = None,
    ) -> CalibratedSpoilageAssessment:
        token, cfg = self._load_config()
        if (
            features.policy_version != token.policy_version
            or features.state_epoch != token.state_epoch
        ):
            raise CalibrationError(
                f"Stale feature version ({features.policy_version}/{features.state_epoch}) "
                f"does not match active state ({token.policy_version}/{token.state_epoch})"
            )

        w = cfg.feature_weights
        prior_offset = 0.0 if prior is None else float(prior.prior_logit_offset)
        raw_logit = (
            w["temp_z"] * features.temp_z
            + w["moisture_z"] * features.moisture_z
            + w["co2_z"] * features.co2_z
            + w["temp_moisture_cov_z"] * features.temp_moisture_cov_z
            + prior_offset
            + 0.35 * features.uncertainty_penalty
        )
        uncalibrated_prob = stable_sigmoid(raw_logit)
        calibrated_logit = (cfg.slope * raw_logit + cfg.intercept) / cfg.temperature
        calibrated_prob = self._apply_piecewise(
            stable_sigmoid(calibrated_logit),
            cfg.piecewise_knots,
        )

        ood = self._evaluate_ood(features, cfg)
        if ood.ood_detected:
            # Reject overconfident false-safe or unverified saturation under OOD telemetry
            if calibrated_prob < cfg.ood_prob_floor:
                calibrated_prob = cfg.ood_prob_floor
            elif calibrated_prob > cfg.ood_prob_cap and ood.fault_channel_count >= 2:
                calibrated_prob = cfg.ood_prob_cap

        tier_logits = [
            -1.4 * calibrated_logit + 0.8,
            0.2 * calibrated_logit + 0.2,
            1.0 * calibrated_logit - 0.6,
            1.8 * calibrated_logit - 2.4 + (1.2 if ood.contradiction_score >= 4.5 else 0.0),
        ]
        tier_weights = stable_softmax(tier_logits)
        tiers = [
            SpoilageSeverityTier.SAFE,
            SpoilageSeverityTier.WATCH,
            SpoilageSeverityTier.MOLD_RISK,
            SpoilageSeverityTier.CRITICAL_FERMENTATION,
        ]
        tier_probs = {tier.value: prob for tier, prob in zip(tiers, tier_weights)}
        dominant_idx = max(range(len(tiers)), key=lambda i: tier_weights[i])
        dominant_tier = tiers[dominant_idx]

        return CalibratedSpoilageAssessment(
            bin_id=features.bin_id,
            grain_type=features.grain_type.value,
            event_ts=features.event_ts,
            policy_version=token.policy_version,
            state_epoch=token.state_epoch,
            raw_logit=raw_logit,
            calibrated_logit=calibrated_logit,
            uncalibrated_prob=uncalibrated_prob,
            calibrated_prob=calibrated_prob,
            tier_probs=tier_probs,
            dominant_tier=dominant_tier,
            ood=ood,
            prior_logit_offset=prior_offset,
        )

    @staticmethod
    def evaluate_reliability(
        probabilities: Sequence[float],
        labels: Sequence[bool],
        num_bins: int = 10,
    ) -> CalibrationMetrics:
        if len(probabilities) != len(labels):
            raise CalibrationError("Probabilities and labels must have equal length")
        n = len(probabilities)
        if n == 0:
            return CalibrationMetrics(0, 0.0, 0.0, 0, True)
        bins = max(1, int(num_bins))
        bucket_probs: list[list[float]] = [[] for _ in range(bins)]
        bucket_labels: list[list[float]] = [[] for _ in range(bins)]
        brier_acc = 0.0
        for p_raw, y_raw in zip(probabilities, labels):
            p = max(0.0, min(1.0, float(p_raw)))
            y = 1.0 if y_raw else 0.0
            brier_acc += (p - y) ** 2
            idx = min(bins - 1, int(p * bins))
            bucket_probs[idx].append(p)
            bucket_labels[idx].append(y)

        ece = 0.0
        non_empty = 0
        for bp, bl in zip(bucket_probs, bucket_labels):
            if not bp:
                continue
            non_empty += 1
            avg_p = sum(bp) / len(bp)
            avg_y = sum(bl) / len(bl)
            ece += (len(bp) / n) * abs(avg_p - avg_y)

        return CalibrationMetrics(
            sample_count=n,
            brier_score=brier_acc / n,
            expected_calibration_error=ece,
            non_empty_bins=non_empty,
            degenerate=(non_empty <= 1),
        )
