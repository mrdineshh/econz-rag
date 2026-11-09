"""
src/storage/feedback_store.py

What users thought of an answer, and how each question went, so quality can be measured instead of
guessed: thumbs up/down with an optional reason, and one event row per answered question (intent,
how much evidence was found, whether it was a "nothing found" answer, how long it took).

Both tables are created on first use (PostgreSQL or SQLite), never block an answer (all writes are
best-effort for events), and hold no answer text.
"""
from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional

from src.utils.db import get_db_connection

_INIT_LOCK = threading.Lock()
_INITIALISED: set = set()

RATINGS = ("up", "down")
MAX_REASON_CHARS = 500
MAX_QUERY_CHARS = 500


def _is_sqlite(conn: Any) -> bool:
    return type(conn).__module__.startswith("sqlite3")


def _ph(conn: Any) -> str:
    return "?" if _is_sqlite(conn) else "%s"


def _ensure_tables(conn: Any) -> None:
    from src.storage.chat_store import _db_key
    key = _db_key()          # one DDL run per database per process (tests use a new database each time)
    if key in _INITIALISED:
        return
    with _INIT_LOCK:
        cur = conn.cursor()
        if _is_sqlite(conn):
            pk, ts = "INTEGER PRIMARY KEY AUTOINCREMENT", "TEXT NOT NULL DEFAULT (datetime('now'))"
            boolean = "INTEGER NOT NULL DEFAULT 0"
        else:
            pk, ts = "BIGSERIAL PRIMARY KEY", "TIMESTAMPTZ NOT NULL DEFAULT NOW()"
            boolean = "BOOLEAN NOT NULL DEFAULT FALSE"
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS answer_feedback (
                id          {pk},
                user_id     TEXT NOT NULL,
                session_id  TEXT NOT NULL,
                turn_index  INTEGER NOT NULL,
                rating      TEXT NOT NULL,
                reason      TEXT NOT NULL DEFAULT '',
                query       TEXT NOT NULL DEFAULT '',
                created_at  {ts},
                UNIQUE (user_id, session_id, turn_index)
            )""")
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS answer_events (
                id             {pk},
                user_id        TEXT NOT NULL,
                session_id     TEXT NOT NULL,
                query          TEXT NOT NULL DEFAULT '',
                intent         TEXT NOT NULL DEFAULT '',
                output_type    TEXT NOT NULL DEFAULT '',
                evidence_count INTEGER NOT NULL DEFAULT 0,
                cited_count    INTEGER NOT NULL DEFAULT 0,
                no_answer      {boolean},
                latency_ms     INTEGER NOT NULL DEFAULT 0,
                created_at     {ts}
            )""")
        conn.commit()
        _INITIALISED.add(key)


def record_feedback(user_id: str, session_id: str, turn_index: int, rating: str, reason: str = "", query: str = "") -> None:
    """Save (or change) one user's rating of one answer. Raises ValueError for a bad rating."""
    if rating not in RATINGS:
        raise ValueError("rating must be 'up' or 'down'")
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        p = _ph(conn)
        cur = conn.cursor()
        cur.execute(
            f"DELETE FROM answer_feedback WHERE user_id = {p} AND session_id = {p} AND turn_index = {p}",
            (user_id, session_id, int(turn_index)),
        )
        cur.execute(
            f"INSERT INTO answer_feedback (user_id, session_id, turn_index, rating, reason, query) VALUES ({p},{p},{p},{p},{p},{p})",
            (user_id, session_id, int(turn_index), rating, (reason or "")[:MAX_REASON_CHARS], (query or "")[:MAX_QUERY_CHARS]),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def record_event(
    user_id: str, session_id: str, query: str, intent: str, output_type: str,
    evidence_count: int, cited_count: int, no_answer: bool, latency_ms: float,
) -> None:
    """One row per answered question. Never raises: measuring must not break answering."""
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            p = _ph(conn)
            conn.cursor().execute(
                f"INSERT INTO answer_events (user_id, session_id, query, intent, output_type, evidence_count, cited_count, no_answer, latency_ms) "
                f"VALUES ({p},{p},{p},{p},{p},{p},{p},{p},{p})",
                (user_id, session_id, (query or "")[:MAX_QUERY_CHARS], intent or "", output_type or "",
                 int(evidence_count), int(cited_count), bool(no_answer) if not _is_sqlite(conn) else int(bool(no_answer)), int(latency_ms)),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:
        print(f"[feedback_store] event not recorded ({type(exc).__name__}: {exc})")


def summary(days: int = 30, limit: int = 15) -> Dict[str, Any]:
    """Numbers for a quality review: volume, no-answer rate, thumbs, slowest and unanswered questions."""
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        cur = conn.cursor()
        if _is_sqlite(conn):
            since = f"datetime('now', '-{int(days)} days')"
        else:
            since = f"NOW() - INTERVAL '{int(days)} days'"

        def one(sql: str):
            cur.execute(sql)
            r = cur.fetchone()
            return list(r.values())[0] if hasattr(r, "values") else r[0]

        def rows(sql: str) -> List[Any]:
            cur.execute(sql)
            return [dict(r) if hasattr(r, "keys") else list(r) for r in cur.fetchall()]

        total = one(f"SELECT COUNT(*) FROM answer_events WHERE created_at >= {since}")
        no_answer = one(f"SELECT COUNT(*) FROM answer_events WHERE no_answer {'= 1' if _is_sqlite(conn) else 'IS TRUE'} AND created_at >= {since}")
        up = one(f"SELECT COUNT(*) FROM answer_feedback WHERE rating = 'up' AND created_at >= {since}")
        down = one(f"SELECT COUNT(*) FROM answer_feedback WHERE rating = 'down' AND created_at >= {since}")
        return {
            "days": days, "answers": int(total or 0), "no_answer": int(no_answer or 0),
            "thumbs_up": int(up or 0), "thumbs_down": int(down or 0),
            "unanswered_questions": rows(
                f"SELECT query, COUNT(*) AS n FROM answer_events WHERE no_answer {'= 1' if _is_sqlite(conn) else 'IS TRUE'} "
                f"AND created_at >= {since} GROUP BY query ORDER BY n DESC LIMIT {int(limit)}"),
            "disliked_questions": rows(
                f"SELECT query, reason FROM answer_feedback WHERE rating = 'down' AND created_at >= {since} "
                f"ORDER BY created_at DESC LIMIT {int(limit)}"),
            "slowest_questions": rows(
                f"SELECT query, latency_ms FROM answer_events WHERE created_at >= {since} ORDER BY latency_ms DESC LIMIT {int(limit)}"),
        }
    finally:
        conn.close()
