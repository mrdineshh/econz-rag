"""
src/storage/review_store.py

Answers that users rated (helpful or not), with the answer itself, so the administrator can say whether the answer
was right. Two judgements about one answer:

  user_rating   the user's own: "up" (helpful) or "down" (not helpful), with an optional reason
  status        the administrator's: "pending" (not reviewed yet), "correct" or "wrong", with a note

One table, created on first use (PostgreSQL or SQLite), like the other stores. A user changing their rating updates
the same row and never undoes the administrator's verdict. Recording never blocks or breaks the user's rating.
"""
from __future__ import annotations

import json
import re
import threading
from typing import Any, Dict, List

from src.utils.db import get_db_connection

_INIT_LOCK = threading.Lock()
_INITIALISED: set = set()

STATUSES = ("pending", "correct", "wrong")
RATINGS = ("up", "down")
MAX_ANSWER_CHARS = 12000
MAX_QUERY_CHARS = 1000
MAX_REASON_CHARS = 500
MAX_NOTE_CHARS = 1000
MAX_SOURCES = 20


class ReviewError(ValueError):
    """The change cannot be made; the message is safe to show."""


def _is_sqlite(conn: Any) -> bool:
    return type(conn).__module__.startswith("sqlite3")


def _ph(conn: Any) -> str:
    return "?" if _is_sqlite(conn) else "%s"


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
            CREATE TABLE IF NOT EXISTS answer_reviews (
                id           {pk},
                user_id      TEXT NOT NULL,
                user_email   TEXT NOT NULL DEFAULT '',
                session_id   TEXT NOT NULL,
                turn_index   INTEGER NOT NULL,
                query        TEXT NOT NULL DEFAULT '',
                answer       TEXT NOT NULL DEFAULT '',
                badge        TEXT NOT NULL DEFAULT '',
                sources      TEXT NOT NULL DEFAULT '[]',
                user_rating  TEXT NOT NULL,
                user_reason  TEXT NOT NULL DEFAULT '',
                status       TEXT NOT NULL DEFAULT 'pending',
                admin_note   TEXT NOT NULL DEFAULT '',
                reviewed_by  TEXT NOT NULL DEFAULT '',
                created_at   {ts},
                updated_at   {ts},
                reviewed_at  {nullable_ts},
                UNIQUE (user_id, session_id, turn_index)
            )""")
        conn.commit()
        _INITIALISED.add(key)


def record_rating(
    user_id: str, user_email: str, session_id: str, turn_index: int, query: str, answer: str, badge: str,
    sources: List[str], rating: str, reason: str = "",
) -> None:
    """
    Keep a copy of the answer a user rated, for the administrator to review. Never raises: a problem here must not
    stop the user's rating from being saved.
    """
    if rating not in RATINGS:
        return
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            p = _ph(conn)
            cur = conn.cursor()
            now = "datetime('now')" if _is_sqlite(conn) else "NOW()"
            cur.execute(
                f"SELECT id FROM answer_reviews WHERE user_id = {p} AND session_id = {p} AND turn_index = {p}",
                (user_id, session_id, int(turn_index)))
            if cur.fetchall():
                # the user changed their mind or added a reason: the administrator's verdict is left alone
                cur.execute(
                    f"UPDATE answer_reviews SET user_rating = {p}, user_reason = {p}, updated_at = {now} "
                    f"WHERE user_id = {p} AND session_id = {p} AND turn_index = {p}",
                    (rating, (reason or "")[:MAX_REASON_CHARS], user_id, session_id, int(turn_index)))
            else:
                cur.execute(
                    f"INSERT INTO answer_reviews (user_id, user_email, session_id, turn_index, query, answer, badge, "
                    f"sources, user_rating, user_reason) VALUES ({p},{p},{p},{p},{p},{p},{p},{p},{p},{p})",
                    (user_id, user_email or "", session_id, int(turn_index), (query or "")[:MAX_QUERY_CHARS],
                     (answer or "")[:MAX_ANSWER_CHARS], (badge or "")[:100],
                     json.dumps([str(s)[:200] for s in (sources or [])][:MAX_SOURCES]),
                     rating, (reason or "")[:MAX_REASON_CHARS]))
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:
        print(f"[review_store] rating not kept for review ({type(exc).__name__}: {exc})")


def _text(value: Any) -> str:
    if value is None:
        return ""
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _rows(cur: Any) -> List[Dict[str, Any]]:
    return [dict(r) if hasattr(r, "keys") else r for r in cur.fetchall()]


def list_reviews(status: str = "pending", rating: str = "any", limit: int = 100) -> Dict[str, Any]:
    """
    Rated answers, "not helpful" first and then newest first, with how many are pending / correct / wrong.
    `status`: pending | correct | wrong | all.  `rating`: up | down | any.
    """
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        p = _ph(conn)
        cur = conn.cursor()
        limit = max(1, min(int(limit), 500))
        where, args = [], []
        if status in STATUSES:
            where.append(f"status = {p}")
            args.append(status)
        if rating in RATINGS:
            where.append(f"user_rating = {p}")
            args.append(rating)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        cur.execute(
            "SELECT id, user_id, user_email, session_id, turn_index, query, answer, badge, sources, user_rating, "
            "user_reason, status, admin_note, reviewed_by, created_at, updated_at, reviewed_at "
            f"FROM answer_reviews {clause} "
            f"ORDER BY CASE WHEN user_rating = 'down' THEN 0 ELSE 1 END, updated_at DESC, id DESC LIMIT {limit}",
            tuple(args))
        rows = _rows(cur)

        cur.execute("SELECT status, COUNT(*) AS n FROM answer_reviews GROUP BY status")
        counts = {s: 0 for s in STATUSES}
        for r in _rows(cur):
            counts[r["status"]] = int(r["n"])

        out = []
        for r in rows:
            try:
                sources = json.loads(r["sources"] or "[]")
            except ValueError:
                sources = []
            out.append({
                "id": int(r["id"]), "user_email": r["user_email"], "query": r["query"], "answer": r["answer"],
                "badge": r["badge"], "sources": sources, "user_rating": r["user_rating"],
                "user_reason": r["user_reason"], "status": r["status"], "admin_note": r["admin_note"],
                "reviewed_by": r["reviewed_by"], "created_at": _text(r["created_at"]),
                "updated_at": _text(r["updated_at"]), "reviewed_at": _text(r["reviewed_at"]),
            })
        return {"reviews": out, "counts": counts}
    finally:
        conn.close()


_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "about", "give", "show", "tell", "please", "more",
    "what", "which", "how", "can", "could", "would", "should", "have", "has", "are", "was", "were", "any", "some",
    "your", "their", "them", "they", "you", "use", "case", "cases", "need", "needs", "want", "wants", "like",
}


def _words(text: str) -> set:
    """The words of a question that say what it is about."""
    return {w for w in re.findall(r"[a-z][a-z0-9&/+-]{3,}", (text or "").lower()) if w not in _STOPWORDS}


def lessons_for(query: str, limit: int = 3, min_shared: int = 2, min_score: float = 0.5) -> List[Dict[str, Any]]:
    """
    Reviewed answers to questions like `query`, to guide the next answer.

      "wrong"   only when the administrator wrote what it should have said (without that there is nothing to learn)
      "correct" an answer the administrator confirmed

    A question matches when it shares at least `min_shared` words and at least `min_score` of the shorter question's
    words. Best match first, then newest; one lesson per distinct question, and a correction beats a confirmation.
    Returns [] when nothing matches or the table cannot be read: guidance is a bonus, never a requirement.
    """
    wanted = _words(query)
    if len(wanted) < 2:
        return []
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            cur = conn.cursor()
            cur.execute(
                "SELECT id, query, answer, status, admin_note FROM answer_reviews "
                "WHERE status IN ('correct', 'wrong') ORDER BY reviewed_at DESC, id DESC LIMIT 500")
            rows = _rows(cur)
        finally:
            conn.close()
    except Exception as exc:
        print(f"[review_store] lessons unavailable ({type(exc).__name__}: {exc})")
        return []

    best: Dict[str, Dict[str, Any]] = {}
    for rank, r in enumerate(rows):                                   # rows are newest first
        note = (r["admin_note"] or "").strip()
        if r["status"] == "wrong" and not note:
            continue
        theirs = _words(r["query"])
        shared = wanted & theirs
        if len(shared) < min_shared:
            continue
        score = len(shared) / max(1, min(len(wanted), len(theirs)))
        if score < min_score:
            continue
        key = " ".join(sorted(theirs))
        lesson = {"verdict": r["status"], "question": r["query"], "answer": r["answer"], "note": note,
                  "score": round(score, 3), "_rank": rank}
        held = best.get(key)
        if held is None or (lesson["verdict"] == "wrong" and held["verdict"] != "wrong"):
            best[key] = lesson
    ordered = sorted(best.values(), key=lambda l: (-l["score"], l["_rank"]))
    for lesson in ordered:
        lesson.pop("_rank", None)
    return ordered[:limit]


def pending_count() -> int:
    """How many rated answers are waiting for the administrator. 0 when the table cannot be read (it feeds a badge)."""
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) AS n FROM answer_reviews WHERE status = 'pending'")
            row = cur.fetchone()
            return int(list(row.values())[0] if hasattr(row, "values") else row[0])
        finally:
            conn.close()
    except Exception:
        return 0


def set_verdict(review_id: int, verdict: str, note: str, admin_email: str) -> bool:
    """
    The administrator's verdict on an answer: "correct", "wrong", or "pending" to take it back.
    Returns False when there is no such review.
    """
    if verdict not in STATUSES:
        raise ReviewError("The verdict must be 'correct', 'wrong' or 'pending'.")
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        p = _ph(conn)
        cur = conn.cursor()
        now = "datetime('now')" if _is_sqlite(conn) else "NOW()"
        if verdict == "pending":
            cur.execute(
                f"UPDATE answer_reviews SET status = 'pending', admin_note = {p}, reviewed_by = '', reviewed_at = NULL WHERE id = {p}",
                ((note or "")[:MAX_NOTE_CHARS], int(review_id)))
        else:
            cur.execute(
                f"UPDATE answer_reviews SET status = {p}, admin_note = {p}, reviewed_by = {p}, reviewed_at = {now} WHERE id = {p}",
                (verdict, (note or "")[:MAX_NOTE_CHARS], admin_email or "", int(review_id)))
        changed = cur.rowcount
        conn.commit()
        return bool(changed)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
