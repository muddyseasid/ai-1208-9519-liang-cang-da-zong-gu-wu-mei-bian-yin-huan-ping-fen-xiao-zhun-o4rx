from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from granary_spoil_stat.assay_delay_corrector import (
    AssayDelayCorrector,
    BinRiskPrior,
    BinRiskPriorBounds,
    RetroactiveAlignmentResult,
)
from granary_spoil_stat.bin_sensor_ingestor import (
    AssayReceiptInput,
    BinSensorIngestor,
    GrainType,
    IngestedTelemetry,
    RawTelemetryInput,
)
from granary_spoil_stat.grain_norm_transform import (
    AffineScaleSpec,
    GrainNormTransform,
    NormalizedFeatureVector,
)
from granary_spoil_stat.granary_moment_tracker import GranaryMomentTracker
from granary_spoil_stat.granary_version_wal import (
    AssayRevisionEntry,
    GranaryVersionWal,
    InterventionSnapshot,
    PolicyVersionRecord,
    StateEpochToken,
)
from granary_spoil_stat.spoilage_prob_calib import (
    CalibratedSpoilageAssessment,
    SpoilageProbCalibrator,
)
from granary_spoil_stat.storage_drift_monitor import (
    DriftObservation,
    DriftReport,
    StorageDriftMonitor,
)
from granary_spoil_stat.ventilation_arbiter import (
    InterventionDecision,
    VentilationArbiter,
)


def default_data_dir() -> Path:
    env_dir = os.environ.get("DATA_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(tempfile.gettempdir()) / "granary_spoil_stat"


def load_default_policy(config_path: str | Path | None = None) -> dict[str, Any]:
    candidates: list[Path] = []
    if config_path is not None:
        candidates.append(Path(config_path))
    repo_guess = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    candidates.append(repo_guess)
    candidates.append(Path.cwd() / "config" / "defaults.json")
    for path in candidates:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError("Could not locate config/defaults.json")


class _VersionGate:
    """Writer-preference read/write gate keeping scores and orders on one version.

    Evaluations (readers) always run against a single ``(policy_version,
    state_epoch)`` snapshot: a version switch can only happen between two
    evaluations, never in the middle of one. Writers (policy publish/rollback,
    assay revision/retraction) wait for in-flight readers and block new ones
    only for the duration of the switch, so scoring requests keep being served
    instead of failing on stale-version errors.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._readers = 0
        self._writer_active = False
        self._writers_waiting = 0

    @contextmanager
    def read(self) -> Iterator[None]:
        with self._cond:
            while self._writer_active or self._writers_waiting > 0:
                self._cond.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                if self._readers == 0:
                    self._cond.notify_all()

    @contextmanager
    def write(self) -> Iterator[None]:
        with self._cond:
            self._writers_waiting += 1
            try:
                while self._writer_active or self._readers > 0:
                    self._cond.wait()
                self._writer_active = True
            finally:
                self._writers_waiting -= 1
        try:
            yield
        finally:
            with self._cond:
                self._writer_active = False
                self._cond.notify_all()


class GranarySpoilCoordinator:
    """End-to-end orchestrator propagating consistent policy versions across all eight subsystems."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        db_filename: str = "granary_spoil_stat.sqlite3",
        default_policy: dict[str, Any] | None = None,
    ) -> None:
        self._data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = self._data_dir / db_filename

        policy_cfg = copy.deepcopy(default_policy) if default_policy is not None else load_default_policy()
        version_tag = str(policy_cfg.get("version_tag", "grain-policy-2026.1"))

        self.wal = GranaryVersionWal(self._db_path)
        self.wal.bootstrap_policy(policy_cfg, version_tag=version_tag)

        self.ingestor = BinSensorIngestor()
        self.moments = GranaryMomentTracker()
        self.normalizer = GrainNormTransform(self.wal)
        self.delay_corrector = AssayDelayCorrector(self.wal)
        self.calibrator = SpoilageProbCalibrator(self.wal)
        self.drift_monitor = StorageDriftMonitor(self.wal)
        self.arbiter = VentilationArbiter(self.wal)

        self._raw_history: list[tuple[IngestedTelemetry, bool, bool | None]] = []
        self._gate = _VersionGate()

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    def close(self) -> None:
        self.wal.close()

    def ingest_telemetry(
        self,
        raw: RawTelemetryInput,
        as_drift_reference: bool = False,
        spoilage_label: bool | None = None,
    ) -> dict[str, Any]:
        with self._gate.read():
            ingested = self.ingestor.ingest_telemetry(raw)
            canonical = self.normalizer.to_canonical(ingested)
            self.moments.update_reading(
                bin_id=ingested.bin_id,
                temp_c=canonical.temp_c,
                moisture_pct=canonical.moisture_pct,
                co2_ppm=canonical.co2_ppm,
                missing_channels=ingested.missing_count,
                fault_channels=ingested.fault_count,
            )
            bundle = self.moments.snapshot_bin(ingested.bin_id)
            features = self.normalizer.transform_reading(ingested, moment_bundle=bundle)
            obs = self.drift_monitor.observation_from_features(
                features,
                spoilage_label=spoilage_label,
            )
            self.drift_monitor.record_observation(obs, as_reference=as_drift_reference)
            self._raw_history.append((ingested, as_drift_reference, spoilage_label))
            return {
                "telemetry": ingested.to_dict(),
                "features": features.to_dict(),
            }

    def ingest_telemetry_batch(
        self,
        items: Iterable[RawTelemetryInput],
        as_drift_reference: bool = False,
    ) -> list[dict[str, Any]]:
        return [
            self.ingest_telemetry(item, as_drift_reference=as_drift_reference)
            for item in items
        ]

    def submit_assay(self, receipt: AssayReceiptInput) -> dict[str, Any]:
        with self._gate.write():
            normalized = self.ingestor.register_assay(receipt)
            entry, token = self.wal.record_assay_revision(
                assay_id=normalized.assay_id,
                bin_id=normalized.bin_id,
                grain_type=GrainType.parse(normalized.grain_type).value,
                sample_event_ts=normalized.sample_event_ts,
                lab_arrival_ts=normalized.lab_arrival_ts,
                mold_cfu_g=normalized.mold_cfu_g,
                aflatoxin_ppb=normalized.aflatoxin_ppb,
                spoilage_confirmed=normalized.spoilage_confirmed,
                stratum_propensity=normalized.stratum_propensity,
                reason=normalized.reason,
            )
            alignment = self.delay_corrector.realign_after_revision(
                bin_id=entry.bin_id,
                grain_type=entry.grain_type,
                as_of_ts=entry.lab_arrival_ts,
            )
            if alignment.baseline_refresh_required:
                self._rebuild_drift_baselines(grain_filter=entry.grain_type)
            return {
                "assay": entry.to_dict(),
                "epoch_token": token.to_dict(),
                "alignment": alignment.to_dict(),
            }

    def retract_assay(
        self,
        assay_id: str,
        as_of_ts: float,
        reason: str = "reagent_contamination",
    ) -> dict[str, Any]:
        with self._gate.write():
            entry, token = self.wal.retract_assay(
                assay_id,
                reason=reason,
                voided_at_ts=float(as_of_ts),
            )
            self.ingestor.mark_assay_retracted(assay_id, reason=reason)
            alignment = self.delay_corrector.realign_after_revision(
                bin_id=entry.bin_id,
                grain_type=entry.grain_type,
                as_of_ts=as_of_ts,
            )
            self._rebuild_drift_baselines(grain_filter=entry.grain_type)
            return {
                "retracted_assay": entry.to_dict(),
                "epoch_token": token.to_dict(),
                "alignment": alignment.to_dict(),
            }

    def _rebuild_drift_baselines(self, grain_filter: str | None = None) -> int:
        ref_groups: dict[str, list[DriftObservation]] = {}
        cur_groups: dict[str, list[DriftObservation]] = {}
        rebuilt_count = 0
        for ingested, is_ref, label in self._raw_history:
            grain_key = ingested.grain_type.value
            if grain_filter is not None and grain_key != grain_filter:
                continue
            bundle = self.moments.snapshot_bin(ingested.bin_id)
            features = self.normalizer.transform_reading(ingested, moment_bundle=bundle)
            obs = self.drift_monitor.observation_from_features(features, spoilage_label=label)
            if is_ref:
                ref_groups.setdefault(grain_key, []).append(obs)
            else:
                cur_groups.setdefault(grain_key, []).append(obs)
            rebuilt_count += 1
        target_grains = set(ref_groups) | set(cur_groups)
        if grain_filter is not None:
            target_grains.add(grain_filter)
        for grain_key in target_grains:
            self.drift_monitor.set_reference_baseline(grain_key, ref_groups.get(grain_key, []))
            self.drift_monitor.invalidate_and_reset_window(grain_key)
            self.drift_monitor.record_batch(cur_groups.get(grain_key, []), as_reference=False)
        return rebuilt_count

    def publish_policy(
        self,
        params: dict[str, Any],
        version_tag: str,
        expected_version: int,
        note: str = "",
    ) -> dict[str, Any]:
        with self._gate.write():
            record, token = self.wal.publish_policy(
                params=params,
                version_tag=version_tag,
                expected_version=expected_version,
                note=note,
            )
            rebuilt = self._rebuild_drift_baselines()
            return {
                "policy": record.to_dict(),
                "epoch_token": token.to_dict(),
                "rebuilt_drift_observations": rebuilt,
            }

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        note: str = "rollback",
    ) -> dict[str, Any]:
        with self._gate.write():
            record, token = self.wal.rollback_policy(
                target_version=target_version,
                expected_version=expected_version,
                note=note,
            )
            rebuilt = self._rebuild_drift_baselines()
            return {
                "policy": record.to_dict(),
                "epoch_token": token.to_dict(),
                "rebuilt_drift_observations": rebuilt,
            }

    def evaluate_bin(
        self,
        bin_id: str,
        as_of_ts: float,
        grain_tons: float | None = None,
        channel_affine: Mapping[str, AffineScaleSpec] | None = None,
        supersedes_ticket_id: str | None = None,
        persist: bool = True,
        prior_override: BinRiskPrior | None = None,
    ) -> dict[str, Any]:
        with self._gate.read():
            return self._evaluate_bin_impl(
                bin_id,
                as_of_ts,
                grain_tons=grain_tons,
                channel_affine=channel_affine,
                supersedes_ticket_id=supersedes_ticket_id,
                persist=persist,
                prior_override=prior_override,
            )

    def _evaluate_bin_impl(
        self,
        bin_id: str,
        as_of_ts: float,
        grain_tons: float | None = None,
        channel_affine: Mapping[str, AffineScaleSpec] | None = None,
        supersedes_ticket_id: str | None = None,
        persist: bool = True,
        prior_override: BinRiskPrior | None = None,
    ) -> dict[str, Any]:
        causal_records = self.ingestor.causal_telemetry(bin_id, as_of_ts)
        if not causal_records:
            raise ValueError(f"No causal telemetry available for bin {bin_id} at {as_of_ts}")

        latest = causal_records[-1]
        causal_tracker = GranaryMomentTracker()
        for rec in causal_records:
            can = self.normalizer.to_canonical(rec)
            causal_tracker.update_reading(
                bin_id=rec.bin_id,
                temp_c=can.temp_c,
                moisture_pct=can.moisture_pct,
                co2_ppm=can.co2_ppm,
                missing_channels=rec.missing_count,
                fault_channels=rec.fault_count,
            )
        bundle = causal_tracker.snapshot_bin(bin_id)
        features: NormalizedFeatureVector = self.normalizer.transform_reading(
            latest,
            moment_bundle=bundle,
            channel_affine=channel_affine,
        )
        if prior_override is None:
            prior: BinRiskPrior = self.delay_corrector.estimate_bin_prior(
                bin_id=bin_id,
                grain_type=latest.grain_type,
                as_of_ts=as_of_ts,
            )
        else:
            prior = prior_override
        assessment: CalibratedSpoilageAssessment = self.calibrator.assess(features, prior=prior)
        drift: DriftReport = self.drift_monitor.evaluate_drift(
            grain_type=latest.grain_type.value,
            as_of_ts=as_of_ts,
        )
        tonnage = latest.grain_tons if grain_tons is None else float(grain_tons)
        decision: InterventionDecision = self.arbiter.adjudicate(
            assessment=assessment,
            grain_tons=tonnage,
            drift_report=drift,
            supersedes_ticket_id=supersedes_ticket_id,
            persist=persist,
        )
        return {
            "bin_id": bin_id,
            "as_of_ts": float(as_of_ts),
            "causal_telemetry_count": len(causal_records),
            "moments": bundle.to_dict(),
            "features": features.to_dict(),
            "prior": prior.to_dict(),
            "assessment": assessment.to_dict(),
            "drift": drift.to_dict(),
            "decision": decision.to_dict(),
        }

    def triage_issuance(
        self,
        bin_ids: Iterable[str],
        as_of_ts: float,
        grain_tons: float | None = None,
        persist_signed: bool = True,
    ) -> dict[str, Any]:
        """Decide which bins may be signed now while assay receipts are incomplete.

        A bin is cleared for immediate signing only when its ventilation action
        is provably insensitive to every still-pending lab receipt: the action
        chosen under the optimistic envelope (all pending assays negative) must
        equal the one under the pessimistic envelope (all positive). Bins whose
        action could flip are held back with their pending assay ids and the
        earliest expected receipt time, so the shift handover neither stalls
        ventilation on stable bins nor locks in a wrong fan level on borderline
        ones.
        """
        with self._gate.read():
            sign_now: list[dict[str, Any]] = []
            await_assays: list[dict[str, Any]] = []
            skipped: list[dict[str, Any]] = []
            for bin_id in bin_ids:
                if not self.ingestor.causal_telemetry(bin_id, as_of_ts):
                    skipped.append({"bin_id": bin_id, "reason": "no_causal_telemetry"})
                    continue
                current = self._evaluate_bin_impl(
                    bin_id, as_of_ts=as_of_ts, grain_tons=grain_tons, persist=False
                )
                grain_type = current["assessment"]["grain_type"]
                bounds: BinRiskPriorBounds = self.delay_corrector.estimate_bin_prior_bounds(
                    bin_id=bin_id,
                    grain_type=grain_type,
                    as_of_ts=as_of_ts,
                )
                low_eval = self._evaluate_bin_impl(
                    bin_id,
                    as_of_ts=as_of_ts,
                    grain_tons=grain_tons,
                    persist=False,
                    prior_override=bounds.lower,
                )
                high_eval = self._evaluate_bin_impl(
                    bin_id,
                    as_of_ts=as_of_ts,
                    grain_tons=grain_tons,
                    persist=False,
                    prior_override=bounds.upper,
                )
                action_low = low_eval["decision"]["action"]
                action_high = high_eval["decision"]["action"]
                entry: dict[str, Any] = {
                    "bin_id": bin_id,
                    "current_action": current["decision"]["action"],
                    "current_calibrated_prob": current["assessment"]["calibrated_prob"],
                    "action_if_all_pending_negative": action_low,
                    "action_if_all_pending_positive": action_high,
                    "prob_if_all_pending_negative": low_eval["assessment"]["calibrated_prob"],
                    "prob_if_all_pending_positive": high_eval["assessment"]["calibrated_prob"],
                    "pending_assay_ids": list(bounds.pending_assay_ids),
                    "earliest_pending_arrival_ts": bounds.earliest_pending_arrival_ts,
                }
                if action_low == action_high:
                    signed = None
                    if persist_signed:
                        signed = self._evaluate_bin_impl(
                            bin_id, as_of_ts=as_of_ts, grain_tons=grain_tons, persist=True
                        )["decision"]
                    entry["signed_decision"] = signed
                    sign_now.append(entry)
                else:
                    await_assays.append(entry)
            return {
                "as_of_ts": float(as_of_ts),
                "epoch_token": self.wal.current_epoch_token().to_dict(),
                "sign_now": sign_now,
                "await_assays": await_assays,
                "skipped": skipped,
            }

    def drift_summary(self, as_of_ts: float, grain_type: str | None = None) -> dict[str, Any]:
        with self._gate.read():
            token = self.wal.current_epoch_token()
            grains = [grain_type.strip().lower()] if grain_type else self.drift_monitor.tracked_grain_types()
            reports = {
                grain: self.drift_monitor.evaluate_drift(grain, as_of_ts=as_of_ts).to_dict()
                for grain in grains
            }
            return {
                "as_of_ts": float(as_of_ts),
                "epoch_token": token.to_dict(),
                "reports": reports,
            }

    def policy_summary(self) -> dict[str, Any]:
        active: PolicyVersionRecord = self.wal.get_active_policy()
        token: StateEpochToken = self.wal.current_epoch_token()
        versions: list[PolicyVersionRecord] = self.wal.list_policies()
        return {
            "active": active.to_dict(),
            "epoch_token": token.to_dict(),
            "history": [
                {
                    "version": p.version,
                    "version_tag": p.version_tag,
                    "parent_version": p.parent_version,
                    "is_active": p.is_active,
                    "is_rolled_back": p.is_rolled_back,
                    "checksum": p.checksum,
                    "note": p.note,
                }
                for p in versions
            ],
        }

    def list_interventions(self, bin_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        snaps: list[InterventionSnapshot] = self.wal.list_interventions(bin_id=bin_id, limit=limit)
        return [s.to_dict() for s in snaps]
