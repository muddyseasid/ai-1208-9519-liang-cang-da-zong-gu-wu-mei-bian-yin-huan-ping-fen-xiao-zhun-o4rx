from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

from granary_spoil_stat.bin_sensor_ingestor import AssayReceiptInput, RawTelemetryInput
from granary_spoil_stat.coordinator import GranarySpoilCoordinator, default_data_dir
from granary_spoil_stat.grain_norm_transform import AffineScaleSpec
from granary_spoil_stat.granary_moment_tracker import RunningScalarMoments
from granary_spoil_stat.granary_version_wal import VersionConflictError
from granary_spoil_stat.http_api import create_http_server
from granary_spoil_stat.replay_harness import run_replay_check
from granary_spoil_stat.spoilage_prob_calib import (
    stable_log_sum_exp,
    stable_sigmoid,
    stable_softmax,
)
from granary_spoil_stat.storage_drift_monitor import DriftLevel, DriftObservation


def _run_demo(data_dir: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="granary_demo_", dir=str(data_dir)) as run_dir:
        coord = GranarySpoilCoordinator(data_dir=run_dir)
        try:
            base_ts = 1_760_000_000.0
            # Seed seasonal wheat reference window
            for idx in range(16):
                coord.ingest_telemetry(
                    RawTelemetryInput(
                        bin_id="BIN-W01",
                        grain_type="wheat",
                        event_ts=base_ts - 86400 * 14 + idx * 3600,
                        arrival_ts=base_ts - 86400 * 14 + idx * 3600 + 20,
                        temp_raw=17.5 + (idx % 4) * 0.4,
                        temp_unit="C",
                        moisture_raw=12.4 + (idx % 3) * 0.2,
                        moisture_unit="pct",
                        co2_raw=630.0 + idx * 8.0,
                        co2_unit="ppm",
                        grain_tons=600.0,
                    ),
                    as_drift_reference=True,
                    spoilage_label=(idx % 8 == 0),
                )

            # Ingest active readings using heterogeneous units (F, g_per_kg, vol_pct) and a stuck probe
            for idx in range(14):
                temp_c = 25.5 + idx * 0.35
                temp_f = temp_c * 9.0 / 5.0 + 32.0
                coord.ingest_telemetry(
                    RawTelemetryInput(
                        bin_id="BIN-W01",
                        grain_type="wheat",
                        event_ts=base_ts + idx * 3600,
                        arrival_ts=base_ts + idx * 3600 + 30,
                        temp_raw=temp_f,
                        temp_unit="F",
                        moisture_raw=148.0 + idx * 1.2,
                        moisture_unit="g_per_kg",
                        co2_raw=0.14 + idx * 0.012,
                        co2_unit="vol_pct",
                        grain_tons=600.0,
                    ),
                    as_drift_reference=False,
                    spoilage_label=(idx >= 10),
                )

            # Submit one timely assay and one delayed lab assay arriving 48h later
            coord.submit_assay(
                AssayReceiptInput(
                    assay_id="LAB-W01-A",
                    bin_id="BIN-W01",
                    grain_type="wheat",
                    sample_event_ts=base_ts + 3600 * 2,
                    lab_arrival_ts=base_ts + 3600 * 8,
                    mold_cfu_g=1.8e5,
                    aflatoxin_ppb=14.2,
                    spoilage_confirmed=True,
                    stratum_propensity=0.60,
                )
            )
            coord.submit_assay(
                AssayReceiptInput(
                    assay_id="LAB-W01-LATE",
                    bin_id="BIN-W01",
                    grain_type="wheat",
                    sample_event_ts=base_ts + 3600 * 6,
                    lab_arrival_ts=base_ts + 3600 * 60,
                    mold_cfu_g=4.5e5,
                    aflatoxin_ppb=28.0,
                    spoilage_confirmed=True,
                    stratum_propensity=0.15,
                )
            )

            eval_t1 = coord.evaluate_bin("BIN-W01", as_of_ts=base_ts + 3600 * 13)
            replay_t1 = coord.evaluate_bin("BIN-W01", as_of_ts=base_ts + 3600 * 13)

            # Ingest an abnormal anaerobic fermentation OOD spike in a corn silo
            coord.ingest_telemetry(
                RawTelemetryInput(
                    bin_id="BIN-C09",
                    grain_type="corn",
                    event_ts=base_ts + 3600 * 14,
                    arrival_ts=base_ts + 3600 * 14 + 5,
                    temp_raw=14.0,
                    temp_unit="C",
                    moisture_raw=-999.9,
                    moisture_unit="pct",
                    co2_raw=18500.0,
                    co2_unit="ppm",
                    grain_tons=420.0,
                )
            )
            eval_ood = coord.evaluate_bin("BIN-C09", as_of_ts=base_ts + 3600 * 14 + 10)

            # Publish policy v2, retract the late assay, then rollback to v1
            v1_params = copy.deepcopy(coord.wal.get_active_policy().params)
            v2_params = copy.deepcopy(v1_params)
            v2_params["calibration"]["temperature"] = 0.85
            pub = coord.publish_policy(v2_params, "grain-policy-2026.2", expected_version=1, note="summer_tighten")
            retract = coord.retract_assay("LAB-W01-LATE", as_of_ts=base_ts + 3600 * 72, reason="reagent_drift")
            rb = coord.rollback_policy(target_version=1, expected_version=2, note="revert_after_retraction")
            re_eval = coord.evaluate_bin(
                "BIN-W01",
                as_of_ts=base_ts + 3600 * 72,
                supersedes_ticket_id=eval_t1["decision"]["ticket_id"],
            )

            # Shift handover with a lab receipt still pending: sign only bins
            # whose action cannot be flipped by the outstanding verdict.
            coord.submit_assay(
                AssayReceiptInput(
                    assay_id="LAB-W01-PENDING",
                    bin_id="BIN-W01",
                    grain_type="wheat",
                    sample_event_ts=base_ts + 3600 * 70,
                    lab_arrival_ts=base_ts + 3600 * 140,
                    mold_cfu_g=3.0e5,
                    aflatoxin_ppb=18.0,
                    spoilage_confirmed=True,
                    stratum_propensity=0.4,
                )
            )
            triage = coord.triage_issuance(
                ["BIN-W01", "BIN-C09"], as_of_ts=base_ts + 3600 * 80, persist_signed=True
            )

            return {
                "ok": True,
                "mode": "demo",
                "causal_assay_ids_at_t1": eval_t1["prior"]["causal_assay_ids"],
                "initial_decision": eval_t1["decision"],
                "idempotent_replayed": replay_t1["decision"]["replayed"],
                "ood_bin_decision": {
                    "bin_id": "BIN-C09",
                    "action": eval_ood["decision"]["action"],
                    "ood_flagged": eval_ood["decision"]["ood_flagged"],
                    "ood_reasons": eval_ood["assessment"]["ood"]["reasons"],
                },
                "policy_transition": {
                    "published_version": pub["policy"]["version"],
                    "retracted_assay": retract["retracted_assay"]["assay_id"],
                    "rolled_back_to": rb["policy"]["version"],
                    "final_state_epoch": rb["epoch_token"]["state_epoch"],
                },
                "re_adjudicated_ticket": re_eval["decision"]["ticket_id"],
                "shift_handover_triage": {
                    "sign_now": [e["bin_id"] for e in triage["sign_now"]],
                    "await_assays": [
                        {
                            "bin_id": e["bin_id"],
                            "pending_assay_ids": e["pending_assay_ids"],
                            "earliest_pending_arrival_ts": e["earliest_pending_arrival_ts"],
                        }
                        for e in triage["await_assays"]
                    ],
                },
                "total_persisted_interventions": len(coord.list_interventions(limit=20)),
                "quarantine": coord.ingestor.quarantine_summary(),
            }
        finally:
            coord.close()


def _run_bench(data_dir: Path, items: int) -> dict[str, Any]:
    count = max(50, int(items))
    with tempfile.TemporaryDirectory(prefix="granary_bench_", dir=str(data_dir)) as run_dir:
        coord = GranarySpoilCoordinator(data_dir=run_dir)
        rng = random.Random(2026)
        base_ts = 1_760_100_000.0
        latencies_ms: list[float] = []
        tracemalloc.start()
        t_start = time.perf_counter()
        try:
            for idx in range(count):
                bin_id = f"BIN-B{idx % 6:02d}"
                grain = ("wheat", "corn", "paddy_rice", "soybean")[idx % 4]
                ts = base_ts + idx * 60.0
                t0 = time.perf_counter()
                coord.ingest_telemetry(
                    RawTelemetryInput(
                        bin_id=bin_id,
                        grain_type=grain,
                        event_ts=ts,
                        arrival_ts=ts + rng.uniform(0.0, 20.0),
                        temp_raw=18.0 + rng.gauss(0.0, 3.0),
                        moisture_raw=13.0 + rng.gauss(0.0, 0.9),
                        co2_raw=680.0 + rng.gauss(0.0, 140.0),
                        grain_tons=500.0,
                    ),
                    as_drift_reference=(idx < min(80, count // 4)),
                )
                if idx >= 12 and idx % 10 == 0:
                    coord.evaluate_bin(bin_id, as_of_ts=ts, persist=False)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            wall_s = time.perf_counter() - t_start
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
            coord.close()

        latencies_ms.sort()
        p95_idx = min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.95))
        return {
            "ok": True,
            "mode": "bench",
            "items": count,
            "wall_seconds": round(wall_s, 4),
            "throughput_items_per_sec": round(count / max(1e-9, wall_s), 2),
            "p95_latency_ms": round(latencies_ms[p95_idx], 4),
            "peak_memory_kb": round(peak_bytes / 1024.0, 2),
        }


def _run_fuzz(data_dir: Path, seed: int, iterations: int) -> dict[str, Any]:
    rng = random.Random(int(seed))
    iters = max(5, int(iterations))
    errors: list[str] = []
    checks = 0

    with tempfile.TemporaryDirectory(prefix="granary_fuzz_", dir=str(data_dir)) as run_dir:
        coord = GranarySpoilCoordinator(data_dir=run_dir)
        try:
            # 1. Large-offset moment order & arbitrary batch-split invariance
            for i in range(iters):
                offset = 10.0 ** rng.uniform(6.0, 9.5)
                vals = [offset + rng.gauss(0.0, 2.5) for _ in range(rng.randint(8, 30))]
                seq_m = RunningScalarMoments()
                seq_m.update_many(vals)

                shuffled = list(vals)
                rng.shuffle(shuffled)
                chunk_m = RunningScalarMoments()
                pos = 0
                while pos < len(shuffled):
                    step = rng.randint(1, 5)
                    sub = RunningScalarMoments()
                    sub.update_many(shuffled[pos : pos + step])
                    chunk_m = chunk_m.combine(sub)
                    pos += step
                if abs(seq_m.mean - chunk_m.mean) > 1e-6 or abs(seq_m.variance() - chunk_m.variance()) > 1e-6:
                    errors.append(f"moment_mismatch_iter_{i}")
                checks += 1

            # 2. Extreme logit numerical stability & shift invariance
            for logit in (-1e6, -1000.0, -50.0, 0.0, 50.0, 1000.0, 1e6):
                p = stable_sigmoid(logit)
                if not (math.isfinite(p) and 0.0 <= p <= 1.0):
                    errors.append(f"sigmoid_unstable:{logit}")
                vec = [logit, logit - 2.0, logit - 5.0]
                lse = stable_log_sum_exp(vec)
                sm = stable_softmax(vec)
                if not (math.isfinite(lse) and abs(sum(sm) - 1.0) < 1e-9):
                    errors.append(f"softmax_unstable:{logit}")
                checks += 1

            # 3. Affine scale & shift invariance + unit conversion equivalence
            base_ts = 1_760_200_000.0
            for i in range(min(iters, 15)):
                temp_c = rng.uniform(5.0, 40.0)
                moist = rng.uniform(9.0, 22.0)
                co2 = rng.uniform(350.0, 4000.0)
                r1 = coord.ingestor.ingest_telemetry(
                    RawTelemetryInput("BIN-FZ", "wheat", base_ts + i, temp_raw=temp_c, temp_unit="C", moisture_raw=moist, moisture_unit="pct", co2_raw=co2, co2_unit="ppm")
                )
                r2 = coord.ingestor.ingest_telemetry(
                    RawTelemetryInput("BIN-FZ", "wheat", base_ts + i, temp_raw=temp_c * 9 / 5 + 32, temp_unit="F", moisture_raw=moist * 10, moisture_unit="g_per_kg", co2_raw=co2 / 10000.0, co2_unit="vol_pct")
                )
                aff = {"temp": AffineScaleSpec(rng.uniform(0.5, 5.0), rng.uniform(-100.0, 100.0))}
                f1 = coord.normalizer.transform_reading(r1)
                f2 = coord.normalizer.transform_reading(r2, channel_affine=aff)
                if (
                    abs(f1.temp_z - f2.temp_z) > 1e-9
                    or abs(f1.moisture_z - f2.moisture_z) > 1e-9
                    or abs(f1.co2_z - f2.co2_z) > 1e-9
                ):
                    errors.append(f"affine_unit_mismatch_{i}")
                checks += 1

            # 4. Degenerate drift windows (empty, constant, single-class) & optimistic-lock conflict
            empty_rep = coord.drift_monitor.evaluate_drift("soybean", as_of_ts=base_ts)
            if empty_rep.level != DriftLevel.INSUFFICIENT_DATA:
                errors.append("empty_drift_not_insufficient")
            checks += 1

            for idx in range(15):
                coord.drift_monitor.record_observation(
                    DriftObservation("BIN-D", "soybean", base_ts - 1000 + idx, 0.5, 0.5, 0.5, 0.5, spoilage_label=(idx % 2 == 0)),
                    as_reference=True,
                )
                coord.drift_monitor.record_observation(
                    DriftObservation("BIN-D", "soybean", base_ts + idx, 0.5, 0.5, 0.5, 0.5, spoilage_label=False),
                    as_reference=False,
                )
            deg_rep = coord.drift_monitor.evaluate_drift("soybean", as_of_ts=base_ts + 20)
            if deg_rep.level != DriftLevel.DEGENERATE_SINGLE_CLASS or not math.isfinite(deg_rep.histogram_divergence):
                errors.append("single_class_drift_guard_failed")
            checks += 1

            try:
                coord.publish_policy(coord.wal.get_active_policy().params, "conflict-test", expected_version=99)
                errors.append("optimistic_lock_failed")
            except VersionConflictError:
                checks += 1

            # Inject adversarial missing & sentinel readings to verify quarantine separation
            coord.ingest_telemetry(
                RawTelemetryInput("BIN-Q", "corn", base_ts + 50, temp_raw=None, moisture_raw=-999.0, co2_raw="N/A")
            )
            quarantine = coord.ingestor.quarantine_summary()
            if quarantine["missing_channels"] < 2 or quarantine["fault_channels"] < 1:
                errors.append("quarantine_three_state_failed")
            checks += 1
        finally:
            coord.close()

    return {
        "ok": len(errors) == 0,
        "mode": "fuzz",
        "seed": int(seed),
        "iterations": iters,
        "invariants_checked": checks,
        "quarantine_counts": quarantine,
        "errors": errors,
    }


def _run_serve(data_dir: Path, host: str, port: int) -> int:
    coord = GranarySpoilCoordinator(data_dir=data_dir)
    server = create_http_server(coord, host=host, port=port)
    print(
        json.dumps(
            {
                "ok": True,
                "mode": "serve",
                "host": host,
                "port": server.server_address[1],
                "data_dir": str(data_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        coord.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="granary-spoil-stat",
        description="Granary spoilage probability calibration, late assay alignment, and ventilation arbitration.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end granary monitoring and arbitration demo.")
    p_demo.add_argument("--data-dir", default=None, help="Writable runtime directory.")

    p_bench = sub.add_parser("bench", help="Benchmark streaming throughput, P95 latency, and memory.")
    p_bench.add_argument("--items", type=int, default=600, help="Number of streaming records.")
    p_bench.add_argument("--data-dir", default=None, help="Writable runtime directory.")

    p_fuzz = sub.add_parser("fuzz", help="Run randomized statistical and version-consistency verification.")
    p_fuzz.add_argument("--seed", type=int, default=42, help="PRNG seed.")
    p_fuzz.add_argument("--iterations", type=int, default=40, help="Iteration count.")
    p_fuzz.add_argument("--data-dir", default=None, help="Writable runtime directory.")

    p_replay = sub.add_parser(
        "replay-check",
        help="Verify shuffled replay matches per-record recompute within its time/memory budget.",
    )
    p_replay.add_argument("--items", type=int, default=600, help="Number of telemetry records.")
    p_replay.add_argument("--seed", type=int, default=2026, help="Shuffle seed.")
    p_replay.add_argument("--data-dir", default=None, help="Writable runtime directory.")

    p_serve = sub.add_parser("serve", help="Run standard-library HTTP API server.")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host.")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port.")
    p_serve.add_argument("--data-dir", default=None, help="Writable runtime directory.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    data_dir = Path(args.data_dir) if args.data_dir else default_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "demo":
        payload = _run_demo(data_dir)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload.get("ok") else 1
    if args.command == "bench":
        payload = _run_bench(data_dir, items=args.items)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload.get("ok") else 1
    if args.command == "fuzz":
        payload = _run_fuzz(data_dir, seed=args.seed, iterations=args.iterations)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload.get("ok") else 1
    if args.command == "replay-check":
        payload = run_replay_check(data_dir, items=args.items, seed=args.seed)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload.get("ok") else 1
    if args.command == "serve":
        return _run_serve(data_dir, host=args.host, port=args.port)
    return 1


if __name__ == "__main__":
    sys.exit(main())
