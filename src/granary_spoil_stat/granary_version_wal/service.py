from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from granary_spoil_stat.granary_version_wal.contracts import (
    AssayNotFoundError,
    AssayRevisionEntry,
    AssayRevisionStatus,
    IdempotencyMismatchError,
    InterventionSnapshot,
    PolicyVersionRecord,
    StateEpochToken,
    VersionConflictError,
    VersionNotFoundError,
    VersionWalError,
)


def _canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _payload_digest(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:24]


class GranaryVersionWal:
    """SQLite WAL backing store for policy versions, assay revisions, and idempotent orders."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self._db_path),
            timeout=15.0,
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._initialize_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _initialize_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.execute("PRAGMA busy_timeout=5000;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS policy_versions (
                    version INTEGER PRIMARY KEY,
                    version_tag TEXT NOT NULL,
                    parent_version INTEGER,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    is_rolled_back INTEGER NOT NULL DEFAULT 0,
                    params_json TEXT NOT NULL,
                    checksum TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    note TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS state_meta (
                    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                    active_version INTEGER NOT NULL,
                    state_epoch INTEGER NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS assay_revisions (
                    assay_id TEXT NOT NULL,
                    revision_no INTEGER NOT NULL,
                    bin_id TEXT NOT NULL,
                    grain_type TEXT NOT NULL,
                    sample_event_ts REAL NOT NULL,
                    lab_arrival_ts REAL NOT NULL,
                    mold_cfu_g REAL NOT NULL,
                    aflatoxin_ppb REAL NOT NULL,
                    spoilage_confirmed INTEGER NOT NULL,
                    stratum_propensity REAL NOT NULL,
                    status TEXT NOT NULL,
                    policy_version INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    voided_at_ts REAL,
                    PRIMARY KEY (assay_id, revision_no)
                );
                CREATE INDEX IF NOT EXISTS idx_assay_bin_causal
                    ON assay_revisions (bin_id, status, sample_event_ts, lab_arrival_ts);
                CREATE TABLE IF NOT EXISTS causal_watermarks (
                    bin_id TEXT PRIMARY KEY,
                    confirmed_event_watermark REAL NOT NULL,
                    latest_arrival_ts REAL NOT NULL,
                    active_assay_count INTEGER NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS intervention_ledger (
                    ticket_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    bin_id TEXT NOT NULL,
                    event_ts REAL NOT NULL,
                    policy_version INTEGER NOT NULL,
                    state_epoch INTEGER NOT NULL,
                    action_code TEXT NOT NULL,
                    risk_prob REAL NOT NULL,
                    expected_loss_cny REAL NOT NULL,
                    energy_cost_cny REAL NOT NULL,
                    ood_flagged INTEGER NOT NULL,
                    drift_level TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    payload_digest TEXT NOT NULL,
                    superseded_by TEXT,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_ledger_bin_ts
                    ON intervention_ledger (bin_id, event_ts DESC);
                """
            )
            self._migrate_schema_locked(cur)

    def _migrate_schema_locked(self, cur: sqlite3.Cursor) -> None:
        assay_cols = {
            str(row["name"]) for row in cur.execute("PRAGMA table_info(assay_revisions)").fetchall()
        }
        if "voided_at_ts" not in assay_cols:
            cur.execute("ALTER TABLE assay_revisions ADD COLUMN voided_at_ts REAL")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def bootstrap_policy(
        self,
        params: dict[str, Any],
        version_tag: str = "grain-policy-2026.1",
        note: str = "initial baseline",
    ) -> PolicyVersionRecord:
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM policy_versions WHERE is_active = 1 LIMIT 1"
                ).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT")
                    return self._row_to_policy(existing)
                payload_json = _canonical_json(params)
                digest = _payload_digest(params)
                self._conn.execute(
                    """
                    INSERT INTO policy_versions (
                        version, version_tag, parent_version, is_active, is_rolled_back,
                        params_json, checksum, created_at, note
                    ) VALUES (1, ?, NULL, 1, 0, ?, ?, ?, ?)
                    """,
                    (version_tag, payload_json, digest, now, note),
                )
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO state_meta (singleton_id, active_version, state_epoch, updated_at)
                    VALUES (1, 1, 1, ?)
                    """,
                    (now,),
                )
                self._conn.execute("COMMIT")
                return self.get_policy(1)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _row_to_policy(self, row: sqlite3.Row) -> PolicyVersionRecord:
        return PolicyVersionRecord(
            version=int(row["version"]),
            version_tag=str(row["version_tag"]),
            parent_version=None if row["parent_version"] is None else int(row["parent_version"]),
            is_active=bool(row["is_active"]),
            is_rolled_back=bool(row["is_rolled_back"]),
            params=json.loads(str(row["params_json"])),
            checksum=str(row["checksum"]),
            created_at=float(row["created_at"]),
            note=str(row["note"]),
        )

    def _row_to_assay(self, row: sqlite3.Row) -> AssayRevisionEntry:
        voided = row["voided_at_ts"] if "voided_at_ts" in row.keys() else None
        return AssayRevisionEntry(
            assay_id=str(row["assay_id"]),
            revision_no=int(row["revision_no"]),
            bin_id=str(row["bin_id"]),
            grain_type=str(row["grain_type"]),
            sample_event_ts=float(row["sample_event_ts"]),
            lab_arrival_ts=float(row["lab_arrival_ts"]),
            mold_cfu_g=float(row["mold_cfu_g"]),
            aflatoxin_ppb=float(row["aflatoxin_ppb"]),
            spoilage_confirmed=bool(row["spoilage_confirmed"]),
            stratum_propensity=float(row["stratum_propensity"]),
            status=AssayRevisionStatus(str(row["status"])),
            policy_version=int(row["policy_version"]),
            created_at=float(row["created_at"]),
            reason=str(row["reason"]),
            voided_at_ts=None if voided is None else float(voided),
        )

    def _row_to_intervention(self, row: sqlite3.Row, replayed: bool = False) -> InterventionSnapshot:
        return InterventionSnapshot(
            ticket_id=str(row["ticket_id"]),
            idempotency_key=str(row["idempotency_key"]),
            bin_id=str(row["bin_id"]),
            event_ts=float(row["event_ts"]),
            policy_version=int(row["policy_version"]),
            state_epoch=int(row["state_epoch"]),
            action_code=str(row["action_code"]),
            risk_prob=float(row["risk_prob"]),
            expected_loss_cny=float(row["expected_loss_cny"]),
            energy_cost_cny=float(row["energy_cost_cny"]),
            ood_flagged=bool(row["ood_flagged"]),
            drift_level=str(row["drift_level"]),
            payload=json.loads(str(row["payload_json"])),
            superseded_by=None if row["superseded_by"] is None else str(row["superseded_by"]),
            created_at=float(row["created_at"]),
            replayed=replayed,
        )

    def get_active_policy(self) -> PolicyVersionRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM policy_versions WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            if row is None:
                raise VersionNotFoundError("No active policy version bootstrapped")
            return self._row_to_policy(row)

    def get_policy(self, version: int) -> PolicyVersionRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM policy_versions WHERE version = ?",
                (version,),
            ).fetchone()
            if row is None:
                raise VersionNotFoundError(f"Policy version {version} not found")
            return self._row_to_policy(row)

    def list_policies(self) -> list[PolicyVersionRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM policy_versions ORDER BY version ASC"
            ).fetchall()
            return [self._row_to_policy(r) for r in rows]

    def current_epoch_token(self) -> StateEpochToken:
        with self._lock:
            meta = self._conn.execute(
                "SELECT active_version, state_epoch, updated_at FROM state_meta WHERE singleton_id = 1"
            ).fetchone()
            if meta is None:
                raise VersionNotFoundError("State metadata is not initialized")
            policy = self._conn.execute(
                "SELECT checksum FROM policy_versions WHERE version = ?",
                (int(meta["active_version"]),),
            ).fetchone()
            if policy is None:
                raise VersionNotFoundError("Active policy checksum missing")
            return StateEpochToken(
                policy_version=int(meta["active_version"]),
                state_epoch=int(meta["state_epoch"]),
                checksum=str(policy["checksum"]),
                updated_at=float(meta["updated_at"]),
            )

    def _bump_epoch_locked(self, active_version: int, now: float) -> int:
        meta = self._conn.execute(
            "SELECT state_epoch FROM state_meta WHERE singleton_id = 1"
        ).fetchone()
        next_epoch = (int(meta["state_epoch"]) + 1) if meta else 1
        self._conn.execute(
            """
            INSERT OR REPLACE INTO state_meta (singleton_id, active_version, state_epoch, updated_at)
            VALUES (1, ?, ?, ?)
            """,
            (active_version, next_epoch, now),
        )
        return next_epoch

    def publish_policy(
        self,
        params: dict[str, Any],
        version_tag: str,
        expected_version: int,
        note: str = "",
    ) -> tuple[PolicyVersionRecord, StateEpochToken]:
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active = self._conn.execute(
                    "SELECT version FROM policy_versions WHERE is_active = 1 LIMIT 1"
                ).fetchone()
                if active is None:
                    raise VersionNotFoundError("No active policy version exists")
                active_ver = int(active["version"])
                if active_ver != expected_version:
                    raise VersionConflictError(expected_version, active_ver)
                max_row = self._conn.execute("SELECT MAX(version) AS mv FROM policy_versions").fetchone()
                next_ver = int(max_row["mv"]) + 1
                payload_json = _canonical_json(params)
                digest = _payload_digest(params)
                self._conn.execute("UPDATE policy_versions SET is_active = 0 WHERE is_active = 1")
                self._conn.execute(
                    """
                    INSERT INTO policy_versions (
                        version, version_tag, parent_version, is_active, is_rolled_back,
                        params_json, checksum, created_at, note
                    ) VALUES (?, ?, ?, 1, 0, ?, ?, ?, ?)
                    """,
                    (next_ver, version_tag, active_ver, payload_json, digest, now, note),
                )
                next_epoch = self._bump_epoch_locked(next_ver, now)
                self._conn.execute("COMMIT")
                rec = self.get_policy(next_ver)
                token = StateEpochToken(next_ver, next_epoch, digest, now)
                return rec, token
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        note: str = "rollback",
    ) -> tuple[PolicyVersionRecord, StateEpochToken]:
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active = self._conn.execute(
                    "SELECT version FROM policy_versions WHERE is_active = 1 LIMIT 1"
                ).fetchone()
                if active is None:
                    raise VersionNotFoundError("No active policy version exists")
                active_ver = int(active["version"])
                if active_ver != expected_version:
                    raise VersionConflictError(expected_version, active_ver)
                target = self._conn.execute(
                    "SELECT * FROM policy_versions WHERE version = ?",
                    (target_version,),
                ).fetchone()
                if target is None:
                    raise VersionNotFoundError(f"Target rollback version {target_version} does not exist")
                self._conn.execute(
                    "UPDATE policy_versions SET is_active = 0, is_rolled_back = 1 WHERE version = ?",
                    (active_ver,),
                )
                self._conn.execute(
                    "UPDATE policy_versions SET is_active = 1, note = ? WHERE version = ?",
                    (note or str(target["note"]), target_version),
                )
                next_epoch = self._bump_epoch_locked(target_version, now)
                self._conn.execute("COMMIT")
                rec = self.get_policy(target_version)
                token = StateEpochToken(target_version, next_epoch, rec.checksum, now)
                return rec, token
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _recompute_watermark_locked(self, bin_id: str, now: float) -> None:
        row = self._conn.execute(
            """
            SELECT MAX(sample_event_ts) AS max_ev, MAX(lab_arrival_ts) AS max_arr, COUNT(*) AS cnt
            FROM assay_revisions
            WHERE bin_id = ? AND status = ?
            """,
            (bin_id, AssayRevisionStatus.ACTIVE.value),
        ).fetchone()
        cnt = int(row["cnt"]) if row else 0
        if cnt == 0:
            self._conn.execute("DELETE FROM causal_watermarks WHERE bin_id = ?", (bin_id,))
            return
        self._conn.execute(
            """
            INSERT OR REPLACE INTO causal_watermarks (
                bin_id, confirmed_event_watermark, latest_arrival_ts, active_assay_count, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (bin_id, float(row["max_ev"]), float(row["max_arr"]), cnt, now),
        )

    def _rerank_assay_revisions_locked(self, assay_id: str) -> None:
        """Recompute per-assay revision statuses from business time.

        The revision with the greatest ``(lab_arrival_ts, revision_no)`` among
        non-retracted rows becomes ACTIVE; every other non-retracted row becomes
        SUPERSEDED. Ranking by business time keeps the ledger consistent even
        when correction slips are replayed out of arrival order.
        """
        rows = self._conn.execute(
            """
            SELECT revision_no, lab_arrival_ts FROM assay_revisions
            WHERE assay_id = ? AND status != ?
            """,
            (assay_id, AssayRevisionStatus.RETRACTED.value),
        ).fetchall()
        if not rows:
            return
        top_rev = max(
            ((float(r["lab_arrival_ts"]), int(r["revision_no"])) for r in rows),
        )[1]
        self._conn.execute(
            """
            UPDATE assay_revisions SET status = ?
            WHERE assay_id = ? AND status != ? AND revision_no != ?
            """,
            (
                AssayRevisionStatus.SUPERSEDED.value,
                assay_id,
                AssayRevisionStatus.RETRACTED.value,
                top_rev,
            ),
        )
        self._conn.execute(
            """
            UPDATE assay_revisions SET status = ?
            WHERE assay_id = ? AND revision_no = ?
            """,
            (AssayRevisionStatus.ACTIVE.value, assay_id, top_rev),
        )

    def record_assay_revision(
        self,
        assay_id: str,
        bin_id: str,
        grain_type: str,
        sample_event_ts: float,
        lab_arrival_ts: float,
        mold_cfu_g: float,
        aflatoxin_ppb: float,
        spoilage_confirmed: bool,
        stratum_propensity: float,
        reason: str = "lab_report",
    ) -> tuple[AssayRevisionEntry, StateEpochToken]:
        if lab_arrival_ts < sample_event_ts:
            raise VersionWalError("lab_arrival_ts cannot precede sample_event_ts")
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active = self.get_active_policy()
                prev = self._conn.execute(
                    "SELECT MAX(revision_no) AS mr FROM assay_revisions WHERE assay_id = ?",
                    (assay_id,),
                ).fetchone()
                next_rev = 1 if (prev is None or prev["mr"] is None) else int(prev["mr"]) + 1
                self._conn.execute(
                    """
                    INSERT INTO assay_revisions (
                        assay_id, revision_no, bin_id, grain_type, sample_event_ts, lab_arrival_ts,
                        mold_cfu_g, aflatoxin_ppb, spoilage_confirmed, stratum_propensity,
                        status, policy_version, created_at, reason, voided_at_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                    """,
                    (
                        assay_id,
                        next_rev,
                        bin_id,
                        grain_type,
                        float(sample_event_ts),
                        float(lab_arrival_ts),
                        float(mold_cfu_g),
                        float(aflatoxin_ppb),
                        1 if spoilage_confirmed else 0,
                        float(stratum_propensity),
                        AssayRevisionStatus.ACTIVE.value,
                        active.version,
                        now,
                        reason,
                    ),
                )
                self._rerank_assay_revisions_locked(assay_id)
                self._recompute_watermark_locked(bin_id, now)
                next_epoch = self._bump_epoch_locked(active.version, now)
                self._conn.execute("COMMIT")
                row = self._conn.execute(
                    "SELECT * FROM assay_revisions WHERE assay_id = ? AND revision_no = ?",
                    (assay_id, next_rev),
                ).fetchone()
                return self._row_to_assay(row), StateEpochToken(active.version, next_epoch, active.checksum, now)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_assay(
        self,
        assay_id: str,
        reason: str = "reagent_contamination",
        voided_at_ts: float | None = None,
    ) -> tuple[AssayRevisionEntry, StateEpochToken]:
        now = time.time()
        voided_ts = now if voided_at_ts is None else float(voided_at_ts)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active_policy = self.get_active_policy()
                row = self._conn.execute(
                    """
                    SELECT * FROM assay_revisions
                    WHERE assay_id = ? AND status = ?
                    ORDER BY revision_no DESC LIMIT 1
                    """,
                    (assay_id, AssayRevisionStatus.ACTIVE.value),
                ).fetchone()
                if row is None:
                    raise AssayNotFoundError(f"Active assay {assay_id} not found")
                rev_no = int(row["revision_no"])
                bin_id = str(row["bin_id"])
                # Void every revision of the assay at the same business instant so
                # that as-of queries before voided_at_ts still see the assay exactly
                # as it was, while queries at or after it see the assay as voided.
                self._conn.execute(
                    """
                    UPDATE assay_revisions SET status = ?, reason = ?, voided_at_ts = ?
                    WHERE assay_id = ? AND status != ?
                    """,
                    (
                        AssayRevisionStatus.RETRACTED.value,
                        reason,
                        voided_ts,
                        assay_id,
                        AssayRevisionStatus.RETRACTED.value,
                    ),
                )
                self._recompute_watermark_locked(bin_id, now)
                next_epoch = self._bump_epoch_locked(active_policy.version, now)
                self._conn.execute("COMMIT")
                updated = self._conn.execute(
                    "SELECT * FROM assay_revisions WHERE assay_id = ? AND revision_no = ?",
                    (assay_id, rev_no),
                ).fetchone()
                return (
                    self._row_to_assay(updated),
                    StateEpochToken(active_policy.version, next_epoch, active_policy.checksum, now),
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_assay_revisions(
        self,
        bin_id: str | None = None,
        grain_type: str | None = None,
        as_of_ts: float | None = None,
        active_only: bool = True,
    ) -> list[AssayRevisionEntry]:
        if as_of_ts is not None:
            return self._list_assay_revisions_as_of(
                float(as_of_ts), bin_id=bin_id, grain_type=grain_type
            )
        clauses: list[str] = []
        args: list[Any] = []
        if active_only:
            clauses.append("status = ?")
            args.append(AssayRevisionStatus.ACTIVE.value)
        if bin_id is not None:
            clauses.append("bin_id = ?")
            args.append(bin_id)
        if grain_type is not None:
            clauses.append("grain_type = ?")
            args.append(grain_type)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM assay_revisions {where_sql} ORDER BY sample_event_ts ASC, revision_no ASC"
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
            return [self._row_to_assay(r) for r in rows]

    def _list_assay_revisions_as_of(
        self,
        as_of_ts: float,
        bin_id: str | None = None,
        grain_type: str | None = None,
    ) -> list[AssayRevisionEntry]:
        """Bitemporal visibility: the revision of each assay in effect at ``as_of_ts``.

        For every assay, the visible revision is the one with the greatest
        ``(lab_arrival_ts, revision_no)`` among revisions already sampled and
        arrived by ``as_of_ts`` — regardless of its current ledger status, so a
        later correction slip never rewrites the past. The assay is hidden only
        when that revision was voided at or before ``as_of_ts`` (retractions
        carry the business time at which they became known).
        """
        clauses = ["sample_event_ts <= ?", "lab_arrival_ts <= ?"]
        args: list[Any] = [as_of_ts, as_of_ts]
        if bin_id is not None:
            clauses.append("bin_id = ?")
            args.append(bin_id)
        if grain_type is not None:
            clauses.append("grain_type = ?")
            args.append(grain_type)
        sql = f"SELECT * FROM assay_revisions WHERE {' AND '.join(clauses)}"
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        latest: dict[str, AssayRevisionEntry] = {}
        for row in rows:
            entry = self._row_to_assay(row)
            prev = latest.get(entry.assay_id)
            if prev is None or (entry.lab_arrival_ts, entry.revision_no) >= (
                prev.lab_arrival_ts,
                prev.revision_no,
            ):
                latest[entry.assay_id] = entry
        visible = [
            entry
            for entry in latest.values()
            if not self._is_voided_at(entry, as_of_ts)
        ]
        visible.sort(key=lambda e: (e.sample_event_ts, e.revision_no, e.assay_id))
        return visible

    @staticmethod
    def _is_voided_at(entry: AssayRevisionEntry, as_of_ts: float) -> bool:
        if entry.status != AssayRevisionStatus.RETRACTED:
            return False
        # Legacy rows voided before voided_at_ts existed count as always voided.
        return entry.voided_at_ts is None or entry.voided_at_ts <= as_of_ts

    def list_pending_assays(
        self,
        as_of_ts: float,
        bin_id: str | None = None,
        grain_type: str | None = None,
    ) -> list[AssayRevisionEntry]:
        """Active assays already sampled but whose lab receipt is still pending at ``as_of_ts``."""
        clauses = ["status = ?", "sample_event_ts <= ?", "lab_arrival_ts > ?"]
        args: list[Any] = [AssayRevisionStatus.ACTIVE.value, float(as_of_ts), float(as_of_ts)]
        if bin_id is not None:
            clauses.append("bin_id = ?")
            args.append(bin_id)
        if grain_type is not None:
            clauses.append("grain_type = ?")
            args.append(grain_type)
        sql = (
            f"SELECT * FROM assay_revisions WHERE {' AND '.join(clauses)} "
            "ORDER BY lab_arrival_ts ASC, assay_id ASC"
        )
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
            return [self._row_to_assay(r) for r in rows]

    def get_causal_watermark(self, bin_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM causal_watermarks WHERE bin_id = ?",
                (bin_id,),
            ).fetchone()
            if row is None:
                return None
            return {
                "bin_id": str(row["bin_id"]),
                "confirmed_event_watermark": float(row["confirmed_event_watermark"]),
                "latest_arrival_ts": float(row["latest_arrival_ts"]),
                "active_assay_count": int(row["active_assay_count"]),
                "updated_at": float(row["updated_at"]),
            }

    def record_intervention(
        self,
        ticket_id: str,
        idempotency_key: str,
        bin_id: str,
        event_ts: float,
        policy_version: int,
        state_epoch: int,
        action_code: str,
        risk_prob: float,
        expected_loss_cny: float,
        energy_cost_cny: float,
        ood_flagged: bool,
        drift_level: str,
        payload: dict[str, Any],
        supersedes_ticket_id: str | None = None,
    ) -> InterventionSnapshot:
        now = time.time()
        canonical_body = {
            "bin_id": bin_id,
            "event_ts": round(float(event_ts), 6),
            "policy_version": int(policy_version),
            "state_epoch": int(state_epoch),
            "action_code": action_code,
            "risk_prob": round(float(risk_prob), 8),
            "ood_flagged": bool(ood_flagged),
            "drift_level": drift_level,
        }
        digest = _payload_digest(canonical_body)
        payload_json = _canonical_json(payload)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM intervention_ledger WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    if str(existing["payload_digest"]) != digest:
                        raise IdempotencyMismatchError(
                            f"Idempotency key {idempotency_key} already bound to different decision"
                        )
                    self._conn.execute("COMMIT")
                    return self._row_to_intervention(existing, replayed=True)
                self._conn.execute(
                    """
                    INSERT INTO intervention_ledger (
                        ticket_id, idempotency_key, bin_id, event_ts, policy_version, state_epoch,
                        action_code, risk_prob, expected_loss_cny, energy_cost_cny, ood_flagged,
                        drift_level, payload_json, payload_digest, superseded_by, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                    """,
                    (
                        ticket_id,
                        idempotency_key,
                        bin_id,
                        float(event_ts),
                        int(policy_version),
                        int(state_epoch),
                        action_code,
                        float(risk_prob),
                        float(expected_loss_cny),
                        float(energy_cost_cny),
                        1 if ood_flagged else 0,
                        drift_level,
                        payload_json,
                        digest,
                        now,
                    ),
                )
                if supersedes_ticket_id:
                    self._conn.execute(
                        "UPDATE intervention_ledger SET superseded_by = ? WHERE ticket_id = ?",
                        (ticket_id, supersedes_ticket_id),
                    )
                self._conn.execute("COMMIT")
                created = self._conn.execute(
                    "SELECT * FROM intervention_ledger WHERE ticket_id = ?",
                    (ticket_id,),
                ).fetchone()
                return self._row_to_intervention(created, replayed=False)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_interventions(
        self,
        bin_id: str | None = None,
        limit: int = 100,
    ) -> list[InterventionSnapshot]:
        with self._lock:
            if bin_id is not None:
                rows = self._conn.execute(
                    """
                    SELECT * FROM intervention_ledger
                    WHERE bin_id = ?
                    ORDER BY created_at DESC, event_ts DESC LIMIT ?
                    """,
                    (bin_id, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM intervention_ledger
                    ORDER BY created_at DESC, event_ts DESC LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
            return [self._row_to_intervention(r, replayed=False) for r in rows]
