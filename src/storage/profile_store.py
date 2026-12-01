"""
src/storage/profile_store.py

What a person adds to their own profile: their job role ("Account Executive"). It is a label only. Who is an administrator is decided
by the users table (src/storage/user_store.py), never by anything the person writes here.

One table, created on first use (PostgreSQL or SQLite), like the other stores.
"""
from __future__ import annotations

import threading
from typing import Any

from src.storage.request_store import _is_sqlite, _ph, _rows
from src.utils.db import get_db_connection

MAX_ROLE_CHARS = 80
_INIT_LOCK = threading.Lock()
_INITIALISED: set = set()


def _ensure_table(conn: Any) -> None:
    from src.storage.chat_store import _db_key
    key = _db_key()
    if key in _INITIALISED:
        return
    with _INIT_LOCK:
        conn.cursor().execute("CREATE TABLE IF NOT EXISTS user_profiles (user_id TEXT PRIMARY KEY, job_role TEXT NOT NULL DEFAULT '')")
        conn.commit()
        _INITIALISED.add(key)


def clean_role(role: str) -> str:
    return " ".join((role or "").split())[:MAX_ROLE_CHARS]


def get_role(user_id: str) -> str:
    """The person's role, or '' when none is saved or it cannot be read (a profile must always open)."""
    try:
        conn = get_db_connection()
        try:
            _ensure_table(conn)
            cur = conn.cursor()
            cur.execute(f"SELECT job_role FROM user_profiles WHERE user_id = {_ph(conn)}", (user_id,))
            rows = _rows(cur)
            return str(rows[0]["job_role"]) if rows else ""
        finally:
            conn.close()
    except Exception as exc:
        print(f"[profile_store] role not read ({type(exc).__name__}: {exc})")
        return ""


def set_role(user_id: str, role: str) -> str:
    """Save the role and return it as stored."""
    value = clean_role(role)
    conn = get_db_connection()
    try:
        _ensure_table(conn)
        p = _ph(conn)
        now_sql = (f"INSERT INTO user_profiles (user_id, job_role) VALUES ({p}, {p}) "
                   f"ON CONFLICT (user_id) DO UPDATE SET job_role = EXCLUDED.job_role")
        conn.cursor().execute(now_sql, (user_id, value))
        conn.commit()
        return value
    finally:
        conn.close()
