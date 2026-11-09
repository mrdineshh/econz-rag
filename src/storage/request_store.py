"""
src/storage/request_store.py

Use cases that people asked for and the library does not have, for the administrator to act on: who asked, what
they asked for, whether they were declined or given ideas, and whether it has been handled.

One table, created on first use (PostgreSQL or SQLite), like the other stores. The same person asking for the
same thing again is one open request that counts up (not a new row each time), and the list shows when other
people asked for the same thing, so the most wanted gaps stand out. Recording never blocks or breaks an answer.
"""
from __future__ import annotations

import re
import threading
from typing import Any, Dict, List

from src.utils.db import get_db_connection

_INIT_LOCK = threading.Lock()
_INITIALISED: set = set()

STATUSES = ("open", "handled")
# what the person was told: no use case / ideas from existing capabilities / "what do you want to achieve?"
OUTCOMES = ("declined", "ideas", "needs_goal")
MAX_REQUEST_CHARS = 1000
MAX_NOTE_CHARS = 1000


class RequestError(ValueError):
    """The change cannot be made; the message is safe to show."""


def _is_sqlite(conn: Any) -> bool:
    return type(conn).__module__.startswith("sqlite3")


def _ph(conn: Any) -> str:
    return "?" if _is_sqlite(conn) else "%s"


def request_key(text: str) -> str:
    """The same request in different case, spacing or punctuation counts as the same request."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (text or "").lower())).strip()[:300]


def _ensure_tables(conn: Any) -> None:
    from src.storage.chat_store import _db_key
    key = _db_key()
    if key in _INITIALISED:
        return
    with _INIT_LOCK:
        cur = conn.cursor()
        if _is_sqlite(conn):
            pk, ts, nullable_ts = "INTEGER PRIMARY KEY AUTOINCREMENT", "TEXT NOT NULL DEFAULT (datetime('now'))", "TEXT"
        else:
            pk, ts, nullable_ts = "BIGSERIAL PRIMARY KEY", "TIMESTAMPTZ NOT NULL DEFAULT NOW()", "TIMESTAMPTZ"
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS use_case_requests (
                id            {pk},
                user_id       TEXT NOT NULL,
                user_email    TEXT NOT NULL DEFAULT '',
                user_name     TEXT NOT NULL DEFAULT '',
                request       TEXT NOT NULL,
                request_key   TEXT NOT NULL,
                outcome       TEXT NOT NULL DEFAULT 'declined',
                asked_count   INTEGER NOT NULL DEFAULT 1,
                status        TEXT NOT NULL DEFAULT 'open',
                admin_note    TEXT NOT NULL DEFAULT '',
                handled_by    TEXT NOT NULL DEFAULT '',
                created_at    {ts},
                last_asked_at {ts},
                handled_at    {nullable_ts}
            )""")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_requests_key ON use_case_requests (request_key)")
        conn.commit()
        _INITIALISED.add(key)


def record_request(user_id: str, user_email: str, user_name: str, request: str, outcome: str) -> None:
    """
    Note that `user_id` asked for a use case the library does not have. Never raises: telling the
    administrator must not break answering the user.
    """
    text = " ".join((request or "").split())[:MAX_REQUEST_CHARS]
    key = request_key(text)
    if not text or not key or outcome not in OUTCOMES:
        return
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            p = _ph(conn)
            cur = conn.cursor()
            now = "datetime('now')" if _is_sqlite(conn) else "NOW()"
            cur.execute(
                f"SELECT id FROM use_case_requests WHERE user_id = {p} AND request_key = {p} AND status = 'open' "
                f"ORDER BY id DESC LIMIT 1", (user_id, key))
            rows = cur.fetchall()
            if rows:
                row = rows[0]
                request_id = int(list(row.values())[0] if hasattr(row, "values") else row[0])
                cur.execute(
                    f"UPDATE use_case_requests SET asked_count = asked_count + 1, outcome = {p}, last_asked_at = {now} "
                    f"WHERE id = {p}", (outcome, request_id))
            else:
                cur.execute(
                    f"INSERT INTO use_case_requests (user_id, user_email, user_name, request, request_key, outcome) "
                    f"VALUES ({p},{p},{p},{p},{p},{p})",
                    (user_id, user_email or "", user_name or "", text, key, outcome))
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:
        print(f"[request_store] request not recorded ({type(exc).__name__}: {exc})")


def _text(value: Any) -> str:
    if value is None:
        return ""
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _rows(cur: Any) -> List[Dict[str, Any]]:
    return [dict(r) if hasattr(r, "keys") else r for r in cur.fetchall()]


def list_requests(status: str = "open", limit: int = 100) -> Dict[str, Any]:
    """Most recently asked first, with open / handled counts. `also_asked_by` counts the OTHER people who asked."""
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        p = _ph(conn)
        cur = conn.cursor()
        limit = max(1, min(int(limit), 500))
        columns = ("id, user_id, user_email, user_name, request, request_key, outcome, asked_count, status, "
                   "admin_note, handled_by, created_at, last_asked_at, handled_at")
        if status in STATUSES:
            cur.execute(f"SELECT {columns} FROM use_case_requests WHERE status = {p} ORDER BY last_asked_at DESC, id DESC LIMIT {limit}", (status,))
        else:
            cur.execute(f"SELECT {columns} FROM use_case_requests ORDER BY last_asked_at DESC, id DESC LIMIT {limit}")
        rows = _rows(cur)

        askers: Dict[str, set] = {}
        if rows:
            cur.execute("SELECT request_key, user_id FROM use_case_requests WHERE status = 'open'")
            for r in _rows(cur):
                askers.setdefault(r["request_key"], set()).add(r["user_id"])

        cur.execute("SELECT status, COUNT(*) AS n FROM use_case_requests GROUP BY status")
        counts = {s: 0 for s in STATUSES}
        for r in _rows(cur):
            counts[r["status"]] = int(r["n"])

        out = []
        for r in rows:
            others = len(askers.get(r["request_key"], set()) - {r["user_id"]})
            out.append({
                "id": int(r["id"]), "user_email": r["user_email"], "user_name": r["user_name"], "request": r["request"],
                "outcome": r["outcome"], "asked_count": int(r["asked_count"]), "also_asked_by": others,
                "status": r["status"], "admin_note": r["admin_note"], "handled_by": r["handled_by"],
                "created_at": _text(r["created_at"]), "last_asked_at": _text(r["last_asked_at"]),
                "handled_at": _text(r["handled_at"]),
            })
        return {"requests": out, "counts": counts}
    finally:
        conn.close()


def open_count() -> int:
    """How many requests are waiting. 0 when the table cannot be read (this feeds a badge, so it must not fail)."""
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) AS n FROM use_case_requests WHERE status = 'open'")
            row = cur.fetchone()
            return int(list(row.values())[0] if hasattr(row, "values") else row[0])
        finally:
            conn.close()
    except Exception:
        return 0


def set_status(request_id: int, status: str, note: str, admin_email: str) -> bool:
    """Mark a request handled or open again. Returns False when there is no such request."""
    if status not in STATUSES:
        raise RequestError("Status must be 'open' or 'handled'.")
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        p = _ph(conn)
        cur = conn.cursor()
        now = "datetime('now')" if _is_sqlite(conn) else "NOW()"
        if status == "handled":
            cur.execute(
                f"UPDATE use_case_requests SET status = {p}, admin_note = {p}, handled_by = {p}, handled_at = {now} WHERE id = {p}",
                (status, (note or "")[:MAX_NOTE_CHARS], admin_email or "", int(request_id)))
        else:
            cur.execute(
                f"UPDATE use_case_requests SET status = {p}, admin_note = {p}, handled_by = '', handled_at = NULL WHERE id = {p}",
                (status, (note or "")[:MAX_NOTE_CHARS], int(request_id)))
        changed = cur.rowcount
        conn.commit()
        return bool(changed)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
