from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from granary_spoil_stat.coordinator import GranarySpoilCoordinator
from granary_spoil_stat.http_api import create_http_server


def _http_json(
    url: str,
    method: str = "GET",
    body: dict | None = None,
) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self.src_dir = Path(__file__).resolve().parents[1] / "src"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_cli(self, *args: str) -> dict:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(self.src_dir)
        env["DATA_DIR"] = str(self.data_dir)
        proc = subprocess.run(
            [sys.executable, "-m", "granary_spoil_stat.cli", *args, "--data-dir", str(self.data_dir)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"CLI failed: {proc.stderr}\n{proc.stdout}")
        return json.loads(proc.stdout)

    def test_cli_demo_end_to_end_succeeds(self) -> None:
        out = self._run_cli("demo")
        self.assertTrue(out["ok"])
        self.assertEqual(out["mode"], "demo")
        self.assertEqual(out["causal_assay_ids_at_t1"], ["LAB-W01-A"])
        self.assertTrue(out["idempotent_replayed"])
        self.assertTrue(out["ood_bin_decision"]["ood_flagged"])
        self.assertEqual(out["policy_transition"]["rolled_back_to"], 1)

    def test_cli_bench_reports_latency_and_memory(self) -> None:
        out = self._run_cli("bench", "--items", "200")
        self.assertTrue(out["ok"])
        self.assertEqual(out["items"], 200)
        self.assertGreater(out["throughput_items_per_sec"], 50.0)
        self.assertGreaterEqual(out["p95_latency_ms"], 0.0)
        self.assertGreater(out["peak_memory_kb"], 0.0)

    def test_cli_fuzz_passes_all_statistical_invariants(self) -> None:
        out = self._run_cli("fuzz", "--seed", "7", "--iterations", "15")
        self.assertTrue(out["ok"], msg=f"Fuzz errors: {out.get('errors')}")
        self.assertGreaterEqual(out["invariants_checked"], 30)
        self.assertEqual(out["errors"], [])

    def test_http_healthz_and_routes_on_ephemeral_port(self) -> None:
        coord = GranarySpoilCoordinator(data_dir=self.data_dir / "srv1")
        server = create_http_server(coord, host="127.0.0.1", port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            st_h, health = _http_json(f"{base}/healthz")
            self.assertEqual(st_h, 200)
            self.assertTrue(health["ok"])
            self.assertEqual(health["policy_version"], 1)
            self.assertEqual(health["journal_mode"], "wal")

            st_r, routes = _http_json(f"{base}/routes")
            self.assertEqual(st_r, 200)
            paths = {item["path"] for item in routes["routes"]}
            self.assertIn("/api/v1/telemetry", paths)
            self.assertIn("/api/v1/evaluate", paths)
            self.assertIn("/api/v1/policy", paths)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            coord.close()

    def test_http_business_workflow_telemetry_assay_evaluate_and_interventions(self) -> None:
        coord = GranarySpoilCoordinator(data_dir=self.data_dir / "srv2")
        server = create_http_server(coord, host="127.0.0.1", port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            t0 = 1_760_500_000.0
            st1, tel = _http_json(
                f"{base}/api/v1/telemetry",
                method="POST",
                body={
                    "bin_id": "BIN-API-1",
                    "grain_type": "wheat",
                    "event_ts": t0,
                    "arrival_ts": t0 + 10,
                    "temp_raw": 84.2,
                    "temp_unit": "F",
                    "moisture_raw": 152.0,
                    "moisture_unit": "g_per_kg",
                    "co2_raw": 1450.0,
                    "co2_unit": "ppm",
                    "grain_tons": 500.0,
                },
            )
            self.assertEqual(st1, 200)
            self.assertTrue(tel["ok"])

            st2, assay = _http_json(
                f"{base}/api/v1/assays",
                method="POST",
                body={
                    "assay_id": "LAB-API-1",
                    "bin_id": "BIN-API-1",
                    "grain_type": "wheat",
                    "sample_event_ts": t0 - 1000,
                    "lab_arrival_ts": t0 + 5,
                    "mold_cfu_g": 2.2e5,
                    "aflatoxin_ppb": 16.0,
                    "spoilage_confirmed": True,
                    "stratum_propensity": 0.35,
                },
            )
            self.assertEqual(st2, 200)
            self.assertTrue(assay["ok"])

            st3, ev = _http_json(
                f"{base}/api/v1/evaluate",
                method="POST",
                body={"bin_id": "BIN-API-1", "as_of_ts": t0 + 20},
            )
            self.assertEqual(st3, 200)
            self.assertTrue(ev["ok"])
            self.assertEqual(ev["prior"]["causal_assay_ids"], ["LAB-API-1"])

            st4, ledger = _http_json(f"{base}/api/v1/interventions?bin_id=BIN-API-1")
            self.assertEqual(st4, 200)
            self.assertEqual(ledger["count"], 1)

            st5, drift = _http_json(f"{base}/api/v1/drift?grain_type=wheat&as_of_ts={t0 + 20}")
            self.assertEqual(st5, 200)
            self.assertIn("wheat", drift["reports"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            coord.close()

    def test_http_policy_optimistic_lock_conflict_and_rollback(self) -> None:
        coord = GranarySpoilCoordinator(data_dir=self.data_dir / "srv3")
        server = create_http_server(coord, host="127.0.0.1", port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            st_g, pol = _http_json(f"{base}/api/v1/policy")
            self.assertEqual(st_g, 200)
            params = copy.deepcopy(pol["active"]["params"])
            params["calibration"]["temperature"] = 0.9

            st_pub, pub = _http_json(
                f"{base}/api/v1/policy",
                method="POST",
                body={
                    "params": params,
                    "version_tag": "api-v2",
                    "expected_version": 1,
                    "note": "http_upgrade",
                },
            )
            self.assertEqual(st_pub, 200)
            self.assertEqual(pub["policy"]["version"], 2)

            # Stale expected_version=1 must yield HTTP 409 Conflict
            st_conf, conf = _http_json(
                f"{base}/api/v1/policy",
                method="POST",
                body={"params": params, "version_tag": "stale", "expected_version": 1},
            )
            self.assertEqual(st_conf, 409)
            self.assertFalse(conf["ok"])

            st_rb, rb = _http_json(
                f"{base}/api/v1/policy/rollback",
                method="POST",
                body={"target_version": 1, "expected_version": 2, "note": "revert"},
            )
            self.assertEqual(st_rb, 200)
            self.assertEqual(rb["policy"]["version"], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            coord.close()

    def test_cli_replay_check_within_recompute_budget(self) -> None:
        out = self._run_cli("replay-check", "--items", "150", "--seed", "3")
        self.assertTrue(out["ok"], msg=f"Replay errors: {out.get('errors')}")
        self.assertEqual(out["items"], 150)
        self.assertTrue(out["within_time_budget"])
        self.assertTrue(out["within_memory_budget"])
        self.assertEqual(out["errors"], [])

    def test_http_triage_classifies_pending_sensitive_bins(self) -> None:
        coord = GranarySpoilCoordinator(data_dir=self.data_dir / "srv4")
        server = create_http_server(coord, host="127.0.0.1", port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            t0 = 1_760_600_000.0
            for i in range(16):
                for bin_id, grain, temp in (
                    ("BIN-T-CALM", "wheat", 17.0),
                    ("BIN-T-LIMBO", "corn", 15.0),
                ):
                    st_t, _ = _http_json(
                        f"{base}/api/v1/telemetry",
                        method="POST",
                        body={
                            "bin_id": bin_id,
                            "grain_type": grain,
                            "event_ts": t0 + i * 3600,
                            "arrival_ts": t0 + i * 3600 + 10,
                            "temp_raw": temp + (i % 3) * 0.05,
                            "moisture_raw": 12.5 + (i % 4) * 0.04,
                            "co2_raw": 620.0 + (i % 5) * 3.0,
                            "grain_tons": 500.0,
                        },
                    )
                    self.assertEqual(st_t, 200)
            now = t0 + 16 * 3600
            st_a, _ = _http_json(
                f"{base}/api/v1/assays",
                method="POST",
                body={
                    "assay_id": "PEND-API-1",
                    "bin_id": "BIN-T-LIMBO",
                    "grain_type": "corn",
                    "sample_event_ts": t0 + 3600 * 10,
                    "lab_arrival_ts": now + 3600 * 40,
                    "mold_cfu_g": 4e5,
                    "aflatoxin_ppb": 20.0,
                    "spoilage_confirmed": True,
                    "stratum_propensity": 0.5,
                },
            )
            self.assertEqual(st_a, 200)

            st_tr, triage = _http_json(
                f"{base}/api/v1/triage",
                method="POST",
                body={
                    "bin_ids": ["BIN-T-CALM", "BIN-T-LIMBO"],
                    "as_of_ts": now,
                    "persist_signed": True,
                },
            )
            self.assertEqual(st_tr, 200)
            self.assertTrue(triage["ok"])
            signed = {e["bin_id"] for e in triage["sign_now"]}
            waiting = {e["bin_id"] for e in triage["await_assays"]}
            self.assertEqual(signed, {"BIN-T-CALM"})
            self.assertEqual(waiting, {"BIN-T-LIMBO"})

            st_l, ledger = _http_json(f"{base}/api/v1/interventions")
            self.assertEqual(st_l, 200)
            self.assertEqual({item["bin_id"] for item in ledger["interventions"]}, {"BIN-T-CALM"})
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            coord.close()


if __name__ == "__main__":
    unittest.main()
