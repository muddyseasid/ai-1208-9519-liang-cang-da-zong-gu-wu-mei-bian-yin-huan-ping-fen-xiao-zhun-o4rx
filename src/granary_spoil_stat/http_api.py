from __future__ import annotations

import json
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from granary_spoil_stat.bin_sensor_ingestor import AssayReceiptInput, RawTelemetryInput
from granary_spoil_stat.coordinator import GranarySpoilCoordinator
from granary_spoil_stat.granary_version_wal import (
    AssayNotFoundError,
    IdempotencyMismatchError,
    VersionConflictError,
    VersionNotFoundError,
)

ROUTE_TABLE = [
    {"method": "GET", "path": "/healthz", "description": "Service health and active policy epoch"},
    {"method": "GET", "path": "/routes", "description": "Registered HTTP API route directory"},
    {"method": "POST", "path": "/api/v1/telemetry", "description": "Ingest single or batch granary telemetry"},
    {"method": "POST", "path": "/api/v1/assays", "description": "Register late laboratory assay receipt"},
    {"method": "POST", "path": "/api/v1/assays/retract", "description": "Retract assay and refresh causal baselines"},
    {"method": "POST", "path": "/api/v1/evaluate", "description": "Run causal risk calibration and ventilation arbitration"},
    {"method": "POST", "path": "/api/v1/triage", "description": "Classify bins sign-now vs await-assays while receipts are pending"},
    {"method": "GET", "path": "/api/v1/drift", "description": "Query seasonal sliding-window drift reports"},
    {"method": "GET", "path": "/api/v1/policy", "description": "Read active policy version and history"},
    {"method": "POST", "path": "/api/v1/policy", "description": "Publish new policy version with optimistic lock"},
    {"method": "POST", "path": "/api/v1/policy/rollback", "description": "Rollback policy to target version"},
    {"method": "GET", "path": "/api/v1/interventions", "description": "List idempotent intervention work orders"},
]


def _parse_telemetry_payload(body: dict[str, Any]) -> RawTelemetryInput:
    return RawTelemetryInput(
        bin_id=str(body["bin_id"]),
        grain_type=str(body["grain_type"]),
        event_ts=float(body["event_ts"]),
        arrival_ts=None if body.get("arrival_ts") is None else float(body["arrival_ts"]),
        layer_depth_m=float(body.get("layer_depth_m", 2.5)),
        temp_raw=body.get("temp_raw"),
        temp_unit=str(body.get("temp_unit", "C")),
        moisture_raw=body.get("moisture_raw"),
        moisture_unit=str(body.get("moisture_unit", "pct")),
        co2_raw=body.get("co2_raw"),
        co2_unit=str(body.get("co2_unit", "ppm")),
        sensor_status=str(body.get("sensor_status", "ok")),
        reading_seq=int(body.get("reading_seq", 0)),
        grain_tons=float(body.get("grain_tons", 500.0)),
    )


def _parse_assay_payload(body: dict[str, Any]) -> AssayReceiptInput:
    return AssayReceiptInput(
        assay_id=str(body["assay_id"]),
        bin_id=str(body["bin_id"]),
        grain_type=str(body["grain_type"]),
        sample_event_ts=float(body["sample_event_ts"]),
        lab_arrival_ts=float(body["lab_arrival_ts"]),
        mold_cfu_g=float(body.get("mold_cfu_g", 0.0)),
        aflatoxin_ppb=float(body.get("aflatoxin_ppb", 0.0)),
        spoilage_confirmed=bool(body["spoilage_confirmed"]),
        stratum_propensity=float(body.get("stratum_propensity", 0.25)),
        reason=str(body.get("reason", "lab_report")),
    )


class GranaryHttpServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        coordinator: GranarySpoilCoordinator,
    ) -> None:
        self.coordinator = coordinator
        super().__init__(server_address, GranaryRequestHandler)


class GranaryRequestHandler(BaseHTTPRequestHandler):
    server: GranaryHttpServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    def _handle_error(self, exc: Exception) -> None:
        if isinstance(exc, (VersionConflictError, IdempotencyMismatchError)):
            self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": str(exc)})
        elif isinstance(exc, (VersionNotFoundError, AssayNotFoundError)):
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
        elif isinstance(exc, (ValueError, KeyError, TypeError, json.JSONDecodeError)):
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        else:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        coord = self.server.coordinator
        try:
            if path == "/healthz":
                token = coord.wal.current_epoch_token()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "service": "granary_spoil_stat",
                        "policy_version": token.policy_version,
                        "state_epoch": token.state_epoch,
                        "journal_mode": coord.wal.journal_mode(),
                    },
                )
                return
            if path == "/routes":
                self._send_json(HTTPStatus.OK, {"ok": True, "routes": ROUTE_TABLE})
                return
            if path == "/api/v1/policy":
                self._send_json(HTTPStatus.OK, {"ok": True, **coord.policy_summary()})
                return
            if path == "/api/v1/drift":
                as_of_raw = qs.get("as_of_ts", [str(time.time())])[0]
                grain = qs.get("grain_type", [None])[0]
                summary = coord.drift_summary(as_of_ts=float(as_of_raw), grain_type=grain)
                self._send_json(HTTPStatus.OK, {"ok": True, **summary})
                return
            if path == "/api/v1/interventions":
                bin_id = qs.get("bin_id", [None])[0]
                limit = int(qs.get("limit", ["50"])[0])
                items = coord.list_interventions(bin_id=bin_id, limit=limit)
                self._send_json(HTTPStatus.OK, {"ok": True, "count": len(items), "interventions": items})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown route: {path}"})
        except Exception as exc:
            self._handle_error(exc)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        coord = self.server.coordinator
        try:
            body = self._read_json_body()
            if path == "/api/v1/telemetry":
                as_ref = bool(body.get("as_drift_reference", False))
                if "items" in body and isinstance(body["items"], list):
                    raw_items = [_parse_telemetry_payload(item) for item in body["items"]]
                    results = coord.ingest_telemetry_batch(raw_items, as_drift_reference=as_ref)
                    self._send_json(
                        HTTPStatus.OK,
                        {"ok": True, "ingested": len(results), "results": results},
                    )
                else:
                    label = body.get("spoilage_label")
                    res = coord.ingest_telemetry(
                        _parse_telemetry_payload(body),
                        as_drift_reference=as_ref,
                        spoilage_label=None if label is None else bool(label),
                    )
                    self._send_json(HTTPStatus.OK, {"ok": True, **res})
                return
            if path == "/api/v1/assays":
                res = coord.submit_assay(_parse_assay_payload(body))
                self._send_json(HTTPStatus.OK, {"ok": True, **res})
                return
            if path == "/api/v1/assays/retract":
                res = coord.retract_assay(
                    assay_id=str(body["assay_id"]),
                    as_of_ts=float(body.get("as_of_ts", time.time())),
                    reason=str(body.get("reason", "reagent_contamination")),
                )
                self._send_json(HTTPStatus.OK, {"ok": True, **res})
                return
            if path == "/api/v1/evaluate":
                res = coord.evaluate_bin(
                    bin_id=str(body["bin_id"]),
                    as_of_ts=float(body["as_of_ts"]),
                    grain_tons=None if body.get("grain_tons") is None else float(body["grain_tons"]),
                    supersedes_ticket_id=body.get("supersedes_ticket_id"),
                    persist=bool(body.get("persist", True)),
                )
                self._send_json(HTTPStatus.OK, {"ok": True, **res})
                return
            if path == "/api/v1/triage":
                bin_ids_raw = body.get("bin_ids")
                if not isinstance(bin_ids_raw, list) or not bin_ids_raw:
                    raise ValueError("bin_ids must be a non-empty list")
                res = coord.triage_issuance(
                    bin_ids=[str(b) for b in bin_ids_raw],
                    as_of_ts=float(body["as_of_ts"]),
                    grain_tons=None if body.get("grain_tons") is None else float(body["grain_tons"]),
                    persist_signed=bool(body.get("persist_signed", True)),
                )
                self._send_json(HTTPStatus.OK, {"ok": True, **res})
                return
            if path == "/api/v1/policy":
                res = coord.publish_policy(
                    params=dict(body["params"]),
                    version_tag=str(body.get("version_tag", "custom-policy")),
                    expected_version=int(body["expected_version"]),
                    note=str(body.get("note", "")),
                )
                self._send_json(HTTPStatus.OK, {"ok": True, **res})
                return
            if path == "/api/v1/policy/rollback":
                res = coord.rollback_policy(
                    target_version=int(body["target_version"]),
                    expected_version=int(body["expected_version"]),
                    note=str(body.get("note", "api_rollback")),
                )
                self._send_json(HTTPStatus.OK, {"ok": True, **res})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown route: {path}"})
        except Exception as exc:
            self._handle_error(exc)


def create_http_server(
    coordinator: GranarySpoilCoordinator,
    host: str = "0.0.0.0",
    port: int = 8000,
) -> GranaryHttpServer:
    return GranaryHttpServer((host, int(port)), coordinator)
