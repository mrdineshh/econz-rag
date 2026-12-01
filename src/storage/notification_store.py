"""
src/storage/notification_store.py

In-app notifications, one row per recipient (by email). Every read and change is limited to the recipient's own rows.

  read     the person has seen it
  cleared  taken out of the recent list; still listed under all notifications
  deleted  gone for good

Writing a notification never raises: telling someone must not break the thing they are being told about.
"""
from __future__ import annotations

import threading
from typing import Any, Dict, Iterable, List, Optional

from src.storage.request_store import _is_sqlite, _ph, _rows, _text
from src.utils.db import get_db_connection

MAX_TITLE = 160
MAX_BODY = 600
KEEP_PER_PERSON = 500
_INIT_LOCK = threading.Lock()
_INITIALISED: set = set()


def _ensure_table(conn: Any) -> None:
    from src.storage.chat_store import _db_key
    key = _db_key()
    if key in _INITIALISED:
        return
    with _INIT_LOCK:
        if _is_sqlite(conn):
            pk, ts, nullable_ts = "INTEGER PRIMARY KEY AUTOINCREMENT", "TEXT NOT NULL DEFAULT (datetime('now'))", "TEXT"
        else:
            pk, ts, nullable_ts = "BIGSERIAL PRIMARY KEY", "TIMESTAMPTZ NOT NULL DEFAULT NOW()", "TIMESTAMPTZ"
        cur = conn.cursor()
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS notifications (
                id          {pk},
                recipient   TEXT NOT NULL,
                kind        TEXT NOT NULL,
                title       TEXT NOT NULL,
                body        TEXT NOT NULL DEFAULT '',
                link        TEXT NOT NULL DEFAULT '',
                ref         TEXT NOT NULL DEFAULT '',
                created_at  {ts},
                read_at     {nullable_ts},
                cleared_at  {nullable_ts}
            )""")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_notifications_recipient ON notifications (recipient, id)")
        conn.commit()
        _INITIALISED.add(key)


def _run(work):
    conn = get_db_connection()
    try:
        _ensure_table(conn)
        result = work(conn, conn.cursor(), _ph(conn))
        conn.commit()
        return result
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def create(recipients: Iterable[str], kind: str, title: str, body: str = "", link: str = "", ref: str = "") -> int:
    """Tell each recipient. With `ref`, an unread notification about the same thing is updated instead of repeated. Returns how many."""
    people = sorted({(r or "").strip().lower() for r in recipients if r and "@" in r})
    if not people:
        return 0
    title, body = " ".join((title or "").split())[:MAX_TITLE], (body or "").strip()[:MAX_BODY]

    def work(conn, cur, p):
        now = "datetime('now')" if _is_sqlite(conn) else "NOW()"
        for person in people:
            if ref:
                cur.execute(f"SELECT id FROM notifications WHERE recipient = {p} AND ref = {p} AND read_at IS NULL ORDER BY id DESC LIMIT 1", (person, ref))
                found = _rows(cur)
                if found:
                    cur.execute(f"UPDATE notifications SET title = {p}, body = {p}, created_at = {now}, cleared_at = NULL WHERE id = {p}",
                                (title, body, found[0]["id"]))
                    continue
            cur.execute(f"INSERT INTO notifications (recipient, kind, title, body, link, ref) VALUES ({p},{p},{p},{p},{p},{p})",
                        (person, kind, title, body, link, ref))
            cur.execute(f"DELETE FROM notifications WHERE recipient = {p} AND id NOT IN "
                        f"(SELECT id FROM notifications WHERE recipient = {p} ORDER BY id DESC LIMIT {KEEP_PER_PERSON})", (person, person))
        return len(people)

    try:
        return _run(work)
    except Exception as exc:
        print(f"[notification_store] not sent ({type(exc).__name__}: {exc})")
        return 0


def list_for(recipient: str, include_cleared: bool = False, limit: int = 200) -> Dict[str, Any]:
    """{items, unread}: newest first. The unread count covers the recent list (cleared ones count as read)."""
    person = (recipient or "").lower()
    if not person:
        return {"items": [], "unread": 0}

    def work(conn, cur, p):
        where = "" if include_cleared else " AND cleared_at IS NULL"
        cur.execute(f"SELECT id, kind, title, body, link, created_at, read_at, cleared_at FROM notifications WHERE recipient = {p}{where} "
                    f"ORDER BY created_at DESC, id DESC LIMIT {max(1, min(int(limit), KEEP_PER_PERSON))}", (person,))
        items: List[Dict[str, Any]] = [{
            "id": int(r["id"]), "kind": r["kind"], "title": r["title"], "body": r["body"], "link": r["link"],
            "created_at": _text(r["created_at"]), "read": r["read_at"] is not None, "cleared": r["cleared_at"] is not None,
        } for r in _rows(cur)]
        cur.execute(f"SELECT COUNT(*) AS n FROM notifications WHERE recipient = {p} AND read_at IS NULL AND cleared_at IS NULL", (person,))
        return {"items": items, "unread": int(_rows(cur)[0]["n"])}
    return _run(work)


def _change(recipient: str, sql: str, notification_id: Optional[int]) -> int:
    person = (recipient or "").lower()
    if not person:
        return 0

    def work(conn, cur, p):
        now = "datetime('now')" if _is_sqlite(conn) else "NOW()"
        one = f" AND id = {p}" if notification_id is not None else ""
        args = (person,) if notification_id is None else (person, int(notification_id))
        cur.execute(sql.format(p=p, now=now) + one, args)
        return int(cur.rowcount or 0)
    return _run(work)


def mark_read(recipient: str, notification_id: Optional[int] = None) -> int:
    return _change(recipient, "UPDATE notifications SET read_at = COALESCE(read_at, {now}) WHERE recipient = {p}", notification_id)


def clear(recipient: str, notification_id: Optional[int] = None) -> int:
    return _change(recipient, "UPDATE notifications SET cleared_at = {now}, read_at = COALESCE(read_at, {now}) WHERE recipient = {p}", notification_id)


def delete(recipient: str, notification_id: Optional[int] = None) -> int:
    return _change(recipient, "DELETE FROM notifications WHERE recipient = {p}", notification_id)
