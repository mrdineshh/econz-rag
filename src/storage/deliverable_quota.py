"""
src/storage/deliverable_quota.py

A daily allowance of new presentations and documents per user. Building one costs many model calls, so each user gets a fixed number a
day (default 5 presentations and 3 documents), counted by calendar day in India time and reset at midnight.

  * A NEW presentation or document uses one slot. The slot is taken BEFORE any model call, so a user over the limit costs nothing.
  * Asking for the SAME request again (the Regenerate button, the same words in the same conversation) is free: the request already
    holds its slot. So is editing the deliverable just made ("change slide 3") and revising it from the deliverable's own buttons,
    up to DELIVERABLE_REVISIONS_PER_ITEM revisions of that item a day (so one deck cannot be regenerated without end).
  * A build that fails gives its slot back.

The count lives in the database (not in memory), so it survives a restart or a new revision. One table, created on first use
(PostgreSQL or SQLite), like the other stores. A limit of 0 switches that limit off. It never lets a storage problem block a user:
if the count cannot be read, the request goes ahead (the per-minute rate limiter is still in force).
"""
from __future__ import annotations

import os
import re
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional, Tuple

from src.utils.db import get_db_connection

_INIT_LOCK = threading.Lock()
_INITIALISED: set = set()

_IST = timezone(timedelta(hours=5, minutes=30))
KINDS = ("presentation", "document")
_KIND_BY_TYPE = {"PRESENTATION": "presentation", "DOCUMENT": "document", "ONE_PAGER": "document", "ONE_SLIDE": "document"}
_DEFAULTS = {"presentation": 5, "document": 3}
_PLURAL = {"presentation": "presentations", "document": "documents"}


class DeliverableQuotaExceeded(Exception):
    """The user has used today's allowance. The message is written for the user."""

    def __init__(self, message: str, kind: str = ""):
        super().__init__(message)
        self.message = message
        self.kind = kind


def _env_int(name: str, default: int) -> int:
    try:
        return max(0, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


def limit_for(kind: str) -> int:
    name = "DELIVERABLE_PPT_PER_DAY" if kind == "presentation" else "DELIVERABLE_DOC_PER_DAY"
    return _env_int(name, _DEFAULTS[kind])


def revisions_per_item() -> int:
    return _env_int("DELIVERABLE_REVISIONS_PER_ITEM", 10)


def kind_of(deliverable_type: str) -> Optional[str]:
    """'presentation' or 'document' for the types that are limited; None for everything else (emails, answers, ...)."""
    return _KIND_BY_TYPE.get((deliverable_type or "").upper())


def today() -> str:
    """The calendar day in India time (the allowance resets at midnight there)."""
    return datetime.now(_IST).strftime("%Y-%m-%d")


def item_key(session_id: str, request: str) -> str:
    """One request in one conversation, ignoring case, spacing and punctuation: asking it again is the same item."""
    text = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (request or "").lower())).strip()[:300]
    return f"{session_id}|{text}"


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
        pk, ts = (("INTEGER PRIMARY KEY AUTOINCREMENT", "TEXT NOT NULL DEFAULT (datetime('now'))") if _is_sqlite(conn)
                  else ("BIGSERIAL PRIMARY KEY", "TIMESTAMPTZ NOT NULL DEFAULT NOW()"))
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS deliverable_usage (
                id          {pk},
                user_id     TEXT NOT NULL,
                day         TEXT NOT NULL,
                kind        TEXT NOT NULL,
                item_key    TEXT NOT NULL,
                revisions   INTEGER NOT NULL DEFAULT 0,
                created_at  {ts},
                UNIQUE (user_id, day, kind, item_key)
            )""")
        conn.commit()
        _INITIALISED.add(key)


def _count(cur: Any, p: str, user_id: str, day: str, kind: str) -> int:
    cur.execute(f"SELECT COUNT(*) AS n FROM deliverable_usage WHERE user_id = {p} AND day = {p} AND kind = {p}", (user_id, day, kind))
    row = cur.fetchone()
    return int(list(row.values())[0] if hasattr(row, "values") else row[0])


def usage(user_id: str) -> Dict[str, Any]:
    """What the user has used today: {'presentation': {'used', 'limit', 'left'}, 'document': {...}, 'resets': 'midnight (India time)'}."""
    out: Dict[str, Any] = {"day": today(), "resets": "midnight, India time"}
    used = {k: 0 for k in KINDS}
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            cur = conn.cursor()
            for kind in KINDS:
                used[kind] = _count(cur, _ph(conn), user_id, today(), kind)
        finally:
            conn.close()
    except Exception as exc:
        print(f"[deliverable_quota] usage unavailable ({type(exc).__name__}: {exc})")
    for kind in KINDS:
        limit = limit_for(kind)
        out[kind] = {"used": used[kind], "limit": limit, "left": max(0, limit - used[kind]) if limit else None}
    return out


def _over_message(kind: str, limit: int) -> str:
    return (f"You've used today's {limit} {_PLURAL[kind]}. The allowance resets at midnight (India time). "
            f"You can still change or regenerate a {kind} you already made today.")


def claim(user_id: str, kind: str, key: str) -> Tuple[bool, bool]:
    """
    Take a slot for this request. Returns (allowed, created): `created` is True when a NEW slot was used (so a failed build can
    give it back); False when the request already held its slot today. Raises DeliverableQuotaExceeded when the day's allowance is
    used up. A storage problem lets the request through.
    """
    limit = limit_for(kind)
    if not limit:
        return True, False
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            p, cur, day = _ph(conn), conn.cursor(), today()
            cur.execute(f"SELECT id FROM deliverable_usage WHERE user_id = {p} AND day = {p} AND kind = {p} AND item_key = {p}",
                        (user_id, day, kind, key))
            if cur.fetchall():
                return True, False                                    # the same request again: free
            if _count(cur, p, user_id, day, kind) >= limit:
                raise DeliverableQuotaExceeded(_over_message(kind, limit), kind)
            try:
                cur.execute(f"INSERT INTO deliverable_usage (user_id, day, kind, item_key) VALUES ({p},{p},{p},{p})",
                            (user_id, day, kind, key))
                conn.commit()
            except Exception:                                          # two requests at once for the same item: it holds its slot
                conn.rollback()
                return True, False
            return True, True
        finally:
            conn.close()
    except DeliverableQuotaExceeded:
        raise
    except Exception as exc:
        print(f"[deliverable_quota] not counted ({type(exc).__name__}: {exc})")
        return True, False


def release(user_id: str, kind: str, key: str) -> None:
    """Give a slot back (the build failed). Never raises."""
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            p = _ph(conn)
            cur = conn.cursor()
            cur.execute(f"DELETE FROM deliverable_usage WHERE user_id = {p} AND day = {p} AND kind = {p} AND item_key = {p}",
                        (user_id, today(), kind, key))
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:
        print(f"[deliverable_quota] slot not released ({type(exc).__name__}: {exc})")


def use_revision(user_id: str, kind: str, key: str) -> None:
    """
    Count one revision or regeneration of an item. Free as far as the day's allowance goes, but at most
    DELIVERABLE_REVISIONS_PER_ITEM a day per item. An item with no slot today (made on an earlier day) takes one, like a new request.
    Raises DeliverableQuotaExceeded. A storage problem lets the request through.
    """
    cap = revisions_per_item()
    try:
        _allowed, created = claim(user_id, kind, key)
    except DeliverableQuotaExceeded:
        raise
    if not cap:
        return
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            p, cur = _ph(conn), conn.cursor()
            cur.execute(f"SELECT revisions FROM deliverable_usage WHERE user_id = {p} AND day = {p} AND kind = {p} AND item_key = {p}",
                        (user_id, today(), kind, key))
            rows = cur.fetchall()
            done = int((list(rows[0].values())[0] if hasattr(rows[0], "values") else rows[0][0]) if rows else 0)
            if done >= cap:
                if created:
                    release(user_id, kind, key)
                raise DeliverableQuotaExceeded(
                    f"This {kind} has been revised {cap} times today. Please try again after midnight (India time) "
                    f"or ask for a new one.", kind)
            cur.execute(f"UPDATE deliverable_usage SET revisions = revisions + 1 WHERE user_id = {p} AND day = {p} AND kind = {p} AND item_key = {p}",
                        (user_id, today(), kind, key))
            conn.commit()
        finally:
            conn.close()
    except DeliverableQuotaExceeded:
        raise
    except Exception as exc:
        print(f"[deliverable_quota] revision not counted ({type(exc).__name__}: {exc})")


class UserQuota:
    """The allowance of one user in one conversation: what the pipeline is given, so it can stop before spending tokens."""

    def __init__(self, user_id: str, session_id: str):
        self.user_id, self.session_id = user_id, session_id

    def claim(self, deliverable_type: str, request: str) -> Optional[Tuple[str, str]]:
        """Take a slot for a new deliverable. Returns what to give back if the build fails, or None (not limited, or already held)."""
        kind = kind_of(deliverable_type)
        if kind is None:
            return None
        key = item_key(self.session_id, request)
        _allowed, created = claim(self.user_id, kind, key)
        return (kind, key) if created else None

    def release(self, taken: Optional[Tuple[str, str]]) -> None:
        if taken:
            release(self.user_id, taken[0], taken[1])
