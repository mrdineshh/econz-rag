"""
src/storage/ingestion_store.py

Every ingestion run started from the admin panel: who started it, what it was, how it ended, its report, and whether the
administrator has seen that it finished (that is the notification: a finished run the admin has not looked at yet).

One table, created on first use (PostgreSQL or SQLite), like the other stores.
"""
from __future__ import annotations

import json
import threading
from typing import Any, Dict, List, Optional

from src.storage.request_store import _is_sqlite, _ph, _rows, _text
from src.utils.db import get_db_connection

_INIT_LOCK = threading.Lock()
_INITIALISED: set = set()

MODES = ("check", "apply")
STATUSES = ("running", "succeeded", "failed")
_COLUMNS = ("id, run_id, mode, status, result, requested_by, started_at, finished_at, exit_code, summary, report, error, "
            "candidate_key, candidate_points, promoted_at, promoted_by, seen")


def _ensure_tables(conn: Any) -> None:
    from src.storage.chat_store import _db_key
    key = _db_key()
    if key in _INITIALISED:
        return
    with _INIT_LOCK:
        cur = conn.cursor()
        if _is_sqlite(conn):
            pk, ts, nts = "INTEGER PRIMARY KEY AUTOINCREMENT", "TEXT NOT NULL DEFAULT (datetime('now'))", "TEXT"
        else:
            pk, ts, nts = "BIGSERIAL PRIMARY KEY", "TIMESTAMPTZ NOT NULL DEFAULT NOW()", "TIMESTAMPTZ"
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS ingestion_runs (
                id               {pk},
                run_id           TEXT NOT NULL DEFAULT '',
                mode             TEXT NOT NULL,
                status           TEXT NOT NULL DEFAULT 'running',
                result           TEXT NOT NULL DEFAULT '',
                requested_by     TEXT NOT NULL DEFAULT '',
                started_at       {ts},
                finished_at      {nts},
                exit_code        INTEGER,
                summary          TEXT NOT NULL DEFAULT '',
                report           TEXT NOT NULL DEFAULT '',
                error            TEXT NOT NULL DEFAULT '',
                candidate_key    TEXT NOT NULL DEFAULT '',
                candidate_points INTEGER,
                promoted_at      {nts},
                promoted_by      TEXT NOT NULL DEFAULT '',
                seen             INTEGER NOT NULL DEFAULT 0
            )""")
        conn.commit()
        _INITIALISED.add(key)


def _now(conn: Any) -> str:
    return "datetime('now')" if _is_sqlite(conn) else "NOW()"


def _first_int(row: Any) -> int:
    return int(list(row.values())[0] if hasattr(row, "values") else row[0])


def _public(r: Dict[str, Any], with_report: bool = True) -> Dict[str, Any]:
    try:
        summary = json.loads(r["summary"]) if r.get("summary") else {}
    except ValueError:
        summary = {}
    out = {
        "id": int(r["id"]), "run_id": r["run_id"], "mode": r["mode"], "status": r["status"], "result": r["result"],
        "requested_by": r["requested_by"], "started_at": _text(r["started_at"]), "finished_at": _text(r["finished_at"]),
        "exit_code": r["exit_code"], "summary": summary, "error": r["error"], "candidate_ready": bool(r["candidate_key"]) and not r["promoted_at"],
        "candidate_points": r["candidate_points"], "promoted_at": _text(r["promoted_at"]), "promoted_by": r["promoted_by"],
        "seen": bool(r["seen"]),
    }
    if with_report:
        out["report"] = r["report"]
    return out


def create_run(mode: str, requested_by: str) -> int:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        p = _ph(conn)
        cur = conn.cursor()
        if _is_sqlite(conn):
            cur.execute(f"INSERT INTO ingestion_runs (mode, requested_by) VALUES ({p},{p})", (mode, requested_by))
            new_id = cur.lastrowid
        else:
            cur.execute(f"INSERT INTO ingestion_runs (mode, requested_by) VALUES ({p},{p}) RETURNING id", (mode, requested_by))
            new_id = _first_int(cur.fetchone())
        conn.commit()
        return int(new_id)
    finally:
        conn.close()


def _update(run_pk: int, **fields: Any) -> None:
    if not fields:
        return
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        p = _ph(conn)
        sets = ", ".join(f"{k} = {p}" for k in fields)
        conn.cursor().execute(f"UPDATE ingestion_runs SET {sets} WHERE id = {p}", (*fields.values(), run_pk))
        conn.commit()
    finally:
        conn.close()


def set_run_id(run_pk: int, run_id: str) -> None:
    _update(run_pk, run_id=run_id)


def finish_run(run_pk: int, *, status: str, result: str, exit_code: Optional[int], summary: Optional[Dict[str, Any]] = None,
               report: str = "", error: str = "", candidate_key: str = "", candidate_points: Optional[int] = None) -> None:
    """Record how a run ended. This is the moment the notification exists (seen = 0)."""
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        p = _ph(conn)
        conn.cursor().execute(
            f"UPDATE ingestion_runs SET status = {p}, result = {p}, exit_code = {p}, summary = {p}, report = {p}, error = {p}, "
            f"candidate_key = {p}, candidate_points = {p}, finished_at = {_now(conn)}, seen = 0 WHERE id = {p}",
            (status, result, exit_code, json.dumps(summary or {}), report, error[:2000], candidate_key, candidate_points, run_pk))
        conn.commit()
    finally:
        conn.close()


def get_run(run_pk: int) -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        cur = conn.cursor()
        cur.execute(f"SELECT {_COLUMNS} FROM ingestion_runs WHERE id = {_ph(conn)}", (run_pk,))
        rows = _rows(cur)
        return _public(rows[0]) if rows else None
    finally:
        conn.close()


def list_runs(limit: int = 15) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        cur = conn.cursor()
        cur.execute(f"SELECT {_COLUMNS} FROM ingestion_runs ORDER BY id DESC LIMIT {max(1, min(int(limit), 100))}")
        return [_public(r, with_report=False) for r in _rows(cur)]
    finally:
        conn.close()


def running_run() -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        cur = conn.cursor()
        cur.execute(f"SELECT {_COLUMNS} FROM ingestion_runs WHERE status = 'running' ORDER BY id DESC LIMIT 1")
        rows = _rows(cur)
        return _public(rows[0], with_report=False) if rows else None
    finally:
        conn.close()


def ready_candidate() -> Optional[Dict[str, Any]]:
    """The newest finished apply whose index has not been made live yet."""
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        cur = conn.cursor()
        cur.execute(f"SELECT {_COLUMNS} FROM ingestion_runs WHERE status = 'succeeded' AND mode = 'apply' AND candidate_key <> '' "
                    f"AND promoted_at IS NULL ORDER BY id DESC LIMIT 1")
        rows = _rows(cur)
        return _public(rows[0], with_report=False) if rows else None
    finally:
        conn.close()


def mark_seen(run_pk: int) -> bool:
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        cur = conn.cursor()
        cur.execute(f"UPDATE ingestion_runs SET seen = 1 WHERE id = {_ph(conn)}", (run_pk,))
        conn.commit()
        return bool(cur.rowcount)
    finally:
        conn.close()


def unseen_count() -> int:
    """Finished runs the administrator has not looked at: the badge. 0 when the table cannot be read (it feeds a badge)."""
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) AS n FROM ingestion_runs WHERE status <> 'running' AND seen = 0")
            return _first_int(cur.fetchone())
        finally:
            conn.close()
    except Exception:
        return 0


def mark_promoted(run_pk: int, who: str) -> None:
    _update(run_pk, promoted_by=who)
    conn = get_db_connection()
    try:
        conn.cursor().execute(f"UPDATE ingestion_runs SET promoted_at = {_now(conn)}, seen = 1 WHERE id = {_ph(conn)}", (run_pk,))
        conn.commit()
    finally:
        conn.close()


def clear_promotion(run_pk: int) -> None:
    """After a rollback the run's index is a candidate again (it can be made live once more)."""
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        conn.cursor().execute(f"UPDATE ingestion_runs SET promoted_at = NULL, promoted_by = '' WHERE id = {_ph(conn)}", (run_pk,))
        conn.commit()
    finally:
        conn.close()


def fail_interrupted() -> int:
    """At start-up, a run still marked 'running' was killed with the previous process: say so instead of showing it as running forever."""
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            cur = conn.cursor()
            cur.execute(
                f"UPDATE ingestion_runs SET status = 'failed', result = 'INTERRUPTED', "
                f"error = 'The service restarted while this run was in progress. Nothing was made live; run it again.', "
                f"finished_at = {_now(conn)}, seen = 0 WHERE status = 'running'")
            conn.commit()
            return int(cur.rowcount or 0)
        finally:
            conn.close()
    except Exception:
        return 0
