"""
src/storage/user_store.py

Who uses the app and what they may do. One row per verified email address: a role (admin or user, never both) and a status (active, or
deleted: they can no longer sign in, their data is kept and an admin can restore them).

The first time someone is recorded their role comes from ADMIN_EMAILS; after that the row decides, so an admin can promote or demote anyone.
At least one admin who has actually signed in must always remain.

One table, created on first use (PostgreSQL or SQLite), like the other stores.
"""
from __future__ import annotations

import threading
from typing import Any, Dict, Iterable, List, Optional

from src.storage.request_store import _is_sqlite, _ph, _rows, _text
from src.utils.db import get_db_connection

ROLES = ("admin", "user")
_INIT_LOCK = threading.Lock()
_INITIALISED: set = set()


class UserError(ValueError):
    """A change the rules do not allow; the message is safe to show."""


def clean_email(email: str) -> str:
    value = (email or "").strip().lower()
    local, _, domain = value.partition("@")
    if not local or "." not in domain or any(c.isspace() for c in value) or value.count("@") != 1 or len(value) > 254:
        raise UserError("Enter a full email address.")
    return value


def _ensure_table(conn: Any) -> None:
    from src.storage.chat_store import _db_key
    key = _db_key()
    if key in _INITIALISED:
        return
    with _INIT_LOCK:
        nullable_ts = "TEXT" if _is_sqlite(conn) else "TIMESTAMPTZ"
        conn.cursor().execute(f"""
            CREATE TABLE IF NOT EXISTS app_users (
                email       TEXT PRIMARY KEY,
                uid         TEXT NOT NULL DEFAULT '',
                name        TEXT NOT NULL DEFAULT '',
                role        TEXT NOT NULL DEFAULT 'user',
                status      TEXT NOT NULL DEFAULT 'active',
                changed_by  TEXT NOT NULL DEFAULT '',
                first_seen  {nullable_ts},
                last_seen   {nullable_ts}
            )""")
        conn.commit()
        _INITIALISED.add(key)


def _now(conn: Any) -> str:
    return "datetime('now')" if _is_sqlite(conn) else "NOW()"


def _record(row: Dict[str, Any]) -> Dict[str, Any]:
    return {"email": row["email"], "uid": row["uid"], "name": row["name"], "role": row["role"], "status": row["status"],
            "changed_by": row["changed_by"], "first_seen": _text(row["first_seen"]), "last_seen": _text(row["last_seen"])}


def _select(cur: Any, p: str, email: str) -> Optional[Dict[str, Any]]:
    cur.execute(f"SELECT email, uid, name, role, status, changed_by, first_seen, last_seen FROM app_users WHERE email = {p}", (email,))
    rows = _rows(cur)
    return _record(rows[0]) if rows else None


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


def get(email: str) -> Optional[Dict[str, Any]]:
    return _run(lambda conn, cur, p: _select(cur, p, (email or "").lower()))


def list_all() -> List[Dict[str, Any]]:
    def work(conn, cur, p):
        cur.execute("SELECT email, uid, name, role, status, changed_by, first_seen, last_seen FROM app_users ORDER BY email")
        return [_record(r) for r in _rows(cur)]
    return _run(work)


def seen(email: str, uid: str, name: str, seed_admins: Iterable[str]) -> Dict[str, Any]:
    """Note that this person signed in (creating their row the first time) and return it."""
    email = (email or "").strip().lower()

    def work(conn, cur, p):
        row = _select(cur, p, email)
        now = _now(conn)
        if row is None:
            role = "admin" if email in set(seed_admins) else "user"
            cur.execute(f"INSERT INTO app_users (email, uid, name, role, first_seen, last_seen) VALUES ({p},{p},{p},{p},{now},{now}) "
                        f"ON CONFLICT (email) DO NOTHING", (email, uid or "", (name or "")[:120], role))
        else:
            cur.execute(f"UPDATE app_users SET uid = {p}, name = CASE WHEN {p} <> '' THEN {p} ELSE name END, last_seen = {now}, "
                        f"first_seen = COALESCE(first_seen, {now}) WHERE email = {p}", (uid or "", (name or "")[:120], (name or "")[:120], email))
        return _select(cur, p, email)
    return _run(work)


def is_admin(email: str, seed_admins: Iterable[str]) -> bool:
    """The row decides; someone with no row yet is an admin only if ADMIN_EMAILS names them. If the table cannot be read, ADMIN_EMAILS decides."""
    email = (email or "").lower()
    if not email:
        return False
    try:
        row = get(email)
    except Exception as exc:
        print(f"[user_store] role not read ({type(exc).__name__}: {exc})")
        row = None
    if row is None:
        return email in set(seed_admins)
    return row["role"] == "admin" and row["status"] == "active"


def admin_emails(seed_admins: Iterable[str]) -> List[str]:
    """Everyone who is an admin now: active admin rows, plus seeded admins who have no row yet."""
    try:
        rows = list_all()
    except Exception:
        return sorted(set(seed_admins))
    have = {r["email"] for r in rows}
    return sorted({r["email"] for r in rows if r["role"] == "admin" and r["status"] == "active"} | (set(seed_admins) - have))


def _guard_last_admin(cur: Any, p: str, email: str) -> None:
    """Refuse to take admin away from `email` when no other admin who has signed in would remain."""
    cur.execute(f"SELECT COUNT(*) AS n FROM app_users WHERE role = 'admin' AND status = 'active' AND uid <> '' AND email <> {p}", (email,))
    if int(_rows(cur)[0]["n"]) < 1:
        raise UserError("At least one admin who has signed in must remain. Make someone else an admin first.")


def _ensure_row(conn: Any, cur: Any, p: str, email: str, seed_admins: Iterable[str]) -> Dict[str, Any]:
    row = _select(cur, p, email)
    if row is None:
        role = "admin" if email in set(seed_admins) else "user"
        cur.execute(f"INSERT INTO app_users (email, role) VALUES ({p},{p})", (email, role))
        row = _select(cur, p, email)
    return row


def set_role(email: str, role: str, by: str, seed_admins: Iterable[str]) -> Dict[str, Any]:
    email = clean_email(email)
    if role not in ROLES:
        raise UserError("The role must be admin or user.")

    def work(conn, cur, p):
        row = _ensure_row(conn, cur, p, email, seed_admins)
        if row["status"] != "active":
            raise UserError("Restore this person before changing their role.")
        if row["role"] == "admin" and role != "admin":
            _guard_last_admin(cur, p, email)
        cur.execute(f"UPDATE app_users SET role = {p}, changed_by = {p} WHERE email = {p}", (role, (by or "").lower(), email))
        return _select(cur, p, email)
    return _run(work)


def add(email: str, role: str, by: str, seed_admins: Iterable[str]) -> Dict[str, Any]:
    """Give someone a role before (or after) they first sign in. A deleted person is restored with that role."""
    email = clean_email(email)
    if role not in ROLES:
        raise UserError("The role must be admin or user.")

    def work(conn, cur, p):
        row = _ensure_row(conn, cur, p, email, seed_admins)
        if row["role"] == "admin" and role != "admin" and row["status"] == "active":
            _guard_last_admin(cur, p, email)
        cur.execute(f"UPDATE app_users SET role = {p}, status = 'active', changed_by = {p} WHERE email = {p}", (role, (by or "").lower(), email))
        return _select(cur, p, email)
    return _run(work)


def delete(email: str, by: str, seed_admins: Iterable[str]) -> Dict[str, Any]:
    """The person can no longer sign in. Their conversations, requests and reports are kept."""
    email = clean_email(email)
    if email == (by or "").lower():
        raise UserError("You cannot delete yourself.")

    def work(conn, cur, p):
        row = _ensure_row(conn, cur, p, email, seed_admins)
        if row["role"] == "admin" and row["status"] == "active":
            _guard_last_admin(cur, p, email)
        cur.execute(f"UPDATE app_users SET status = 'deleted', role = 'user', changed_by = {p} WHERE email = {p}", ((by or "").lower(), email))
        return _select(cur, p, email)
    return _run(work)


def restore(email: str, by: str) -> Dict[str, Any]:
    email = clean_email(email)

    def work(conn, cur, p):
        if _select(cur, p, email) is None:
            raise UserError("There is no such person.")
        cur.execute(f"UPDATE app_users SET status = 'active', changed_by = {p} WHERE email = {p}", ((by or "").lower(), email))
        return _select(cur, p, email)
    return _run(work)
