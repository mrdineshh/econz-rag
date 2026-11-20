"""
src/storage/library_updates.py

When new use cases go live in the library, the people using the assistant are told: the use case name and its industry. One row per use case,
written when the administrator makes an ingested index live (never for a change that is only a check or a candidate). Each person sees what
is new to them once (a notice when they open the app), and the list of the last RETENTION_DAYS days stays available as "What's new".

Two small tables, created on first use (PostgreSQL or SQLite), like the other stores. A person who has never opened the app before is not
shown the whole history as "new". Reading and writing never raise: a notice must not break the app.
"""
from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional

from src.utils.db import get_db_connection

RETENTION_DAYS = 15
MAX_ITEMS_PER_RUN = 50

_INIT_LOCK = threading.Lock()
_INITIALISED: set = set()


def _is_sqlite(conn: Any) -> bool:
    return type(conn).__module__.startswith("sqlite3")


def _ph(conn: Any) -> str:
    return "?" if _is_sqlite(conn) else "%s"


def _cutoff(days: int = RETENTION_DAYS) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


def _text(value: Any) -> str:
    if value is None:
        return ""
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _rows(cur: Any) -> List[Dict[str, Any]]:
    return [dict(r) if hasattr(r, "keys") else r for r in cur.fetchall()]


def _ensure_tables(conn: Any) -> None:
    from src.storage.chat_store import _db_key
    key = _db_key()
    if key in _INITIALISED:
        return
    with _INIT_LOCK:
        cur = conn.cursor()
        pk, ts = (("INTEGER PRIMARY KEY AUTOINCREMENT", "TEXT NOT NULL") if _is_sqlite(conn)
                  else ("BIGSERIAL PRIMARY KEY", "TIMESTAMPTZ NOT NULL"))
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS library_updates (
                id          {pk},
                created_at  {ts},
                title       TEXT NOT NULL,
                industry    TEXT NOT NULL DEFAULT '',
                run_id      TEXT NOT NULL DEFAULT ''
            )""")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS library_notice_seen (
                user_id         TEXT PRIMARY KEY,
                last_update_id  BIGINT NOT NULL DEFAULT 0
            )""")
        conn.commit()
        _INITIALISED.add(key)


def record_added(items: Iterable[Dict[str, str]], run_id: str = "") -> int:
    """Note that these use cases ({"title", "industry"}) went live. The same use case in the same run is noted once. Returns how many were added."""
    added = 0
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            p, cur = _ph(conn), conn.cursor()
            now = datetime.now(timezone.utc).isoformat()
            for item in list(items or [])[:MAX_ITEMS_PER_RUN]:
                title = " ".join(str(item.get("title") or "").split())[:200]
                industry = " ".join(str(item.get("industry") or "").split())[:100]
                if not title:
                    continue
                cur.execute(f"SELECT id FROM library_updates WHERE title = {p} AND industry = {p} AND run_id = {p}", (title, industry, run_id))
                if cur.fetchall():
                    continue
                cur.execute(f"INSERT INTO library_updates (created_at, title, industry, run_id) VALUES ({p},{p},{p},{p})", (now, title, industry, run_id))
                added += 1
            cur.execute(f"DELETE FROM library_updates WHERE created_at < {p}", (_cutoff(),))      # older than RETENTION_DAYS
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:
        print(f"[library_updates] not recorded ({type(exc).__name__}: {exc})")
    return added


def remove_run(run_id: str) -> int:
    """The run was rolled back: its use cases are no longer live, so their notices go too. Never raises."""
    if not run_id:
        return 0
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            cur = conn.cursor()
            cur.execute(f"DELETE FROM library_updates WHERE run_id = {_ph(conn)}", (run_id,))
            removed = cur.rowcount or 0
            conn.commit()
            return int(removed)
        finally:
            conn.close()
    except Exception as exc:
        print(f"[library_updates] not removed ({type(exc).__name__}: {exc})")
        return 0


def _max_id(cur: Any) -> int:
    cur.execute("SELECT MAX(id) AS m FROM library_updates")
    row = cur.fetchone()
    value = list(row.values())[0] if hasattr(row, "values") else row[0]
    return int(value or 0)


def notices_for(user_id: str, asked_for: Optional[List[str]] = None, same_topic=None) -> Dict[str, Any]:
    """
    {"new": [...], "recent": [...]}: the use cases added since this person last looked, and everything added in the last RETENTION_DAYS days.
    Each is {"id", "title", "industry", "added_at", "asked_by_you"}; `asked_by_you` is True when it matches something this person asked for
    (`asked_for` holds their requests, `same_topic(request, title)` decides). Never raises.
    """
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            p, cur = _ph(conn), conn.cursor()
            cur.execute(f"SELECT id, created_at, title, industry FROM library_updates WHERE created_at >= {p} ORDER BY id DESC LIMIT 100", (_cutoff(),))
            rows = _rows(cur)
            cur.execute(f"SELECT last_update_id FROM library_notice_seen WHERE user_id = {p}", (user_id,))
            seen = _rows(cur)
            if seen:
                last_seen = int(seen[0]["last_update_id"] if isinstance(seen[0], dict) else seen[0][0])
            else:
                last_seen = _max_id(cur)                               # a first visit is not shown the whole history as new
                cur.execute(f"INSERT INTO library_notice_seen (user_id, last_update_id) VALUES ({p},{p})", (user_id, last_seen))
                conn.commit()
        finally:
            conn.close()
    except Exception as exc:
        print(f"[library_updates] notices unavailable ({type(exc).__name__}: {exc})")
        return {"new": [], "recent": []}

    def entry(r: Dict[str, Any]) -> Dict[str, Any]:
        return {"id": int(r["id"]), "title": r["title"], "industry": r["industry"], "added_at": _text(r["created_at"]),
                "asked_by_you": bool(same_topic and any(same_topic(a, r["title"]) for a in (asked_for or [])))}

    recent = [entry(r) for r in rows]
    return {"new": [e for e in recent if e["id"] > last_seen], "recent": recent}


def mark_seen(user_id: str) -> None:
    """This person has seen everything added so far. Never raises."""
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            p, cur = _ph(conn), conn.cursor()
            latest = _max_id(cur)
            cur.execute(f"UPDATE library_notice_seen SET last_update_id = {p} WHERE user_id = {p}", (latest, user_id))
            if not cur.rowcount:
                cur.execute(f"INSERT INTO library_notice_seen (user_id, last_update_id) VALUES ({p},{p})", (user_id, latest))
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:
        print(f"[library_updates] not marked seen ({type(exc).__name__}: {exc})")
