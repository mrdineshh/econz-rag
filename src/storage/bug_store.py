"""
src/storage/bug_store.py

Bug reports from users, with the screenshots they attach, for the administrator to review.

Two tables, created on first use (PostgreSQL or SQLite), like the other stores:
  bug_reports        who, what happened, the page context, and whether it is open or resolved
  bug_report_images  the attached screenshots (the bytes live in the database: a few MB at most each)

Images are validated by their content (magic bytes), never by the file name or declared type the browser
sent, and only raster formats are accepted (no SVG, which can carry script).
"""
from __future__ import annotations

import json
import threading
from typing import Any, Dict, List, Optional, Tuple

from src.utils.db import get_db_connection

_INIT_LOCK = threading.Lock()
_INITIALISED: set = set()

MAX_DESCRIPTION_CHARS = 4000
MAX_IMAGES = 3
MAX_IMAGE_BYTES = 4 * 1024 * 1024
STATUSES = ("open", "resolved")
_CONTEXT_KEYS = ("session_id", "last_query", "badge", "page", "user_agent", "app_version")
_CONTEXT_VALUE_CHARS = 500
MAX_NOTE_CHARS = 1000


class BugReportError(ValueError):
    """The report cannot be accepted; the message is safe to show to the user."""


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
            pk, ts, blob = "INTEGER PRIMARY KEY AUTOINCREMENT", "TEXT NOT NULL DEFAULT (datetime('now'))", "BLOB"
            nullable_ts = "TEXT"
        else:
            pk, ts, blob = "BIGSERIAL PRIMARY KEY", "TIMESTAMPTZ NOT NULL DEFAULT NOW()", "BYTEA"
            nullable_ts = "TIMESTAMPTZ"
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS bug_reports (
                id            {pk},
                user_id       TEXT NOT NULL,
                user_email    TEXT NOT NULL DEFAULT '',
                description   TEXT NOT NULL,
                context       TEXT NOT NULL DEFAULT '{{}}',
                status        TEXT NOT NULL DEFAULT 'open',
                admin_note    TEXT NOT NULL DEFAULT '',
                resolved_by   TEXT NOT NULL DEFAULT '',
                created_at    {ts},
                resolved_at   {nullable_ts}
            )""")
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS bug_report_images (
                id            {pk},
                bug_id        INTEGER NOT NULL,
                filename      TEXT NOT NULL DEFAULT '',
                content_type  TEXT NOT NULL,
                size          INTEGER NOT NULL,
                data          {blob} NOT NULL,
                created_at    {ts}
            )""")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_bug_images_bug ON bug_report_images (bug_id)")
        conn.commit()
        _INITIALISED.add(key)


# ── Images ────────────────────────────────────────────────────────────────────

def detect_image_type(data: bytes) -> str:
    """The real type of an image from its first bytes, or '' when it is not an accepted image."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return ""


def validate_images(images: List[Tuple[str, bytes]]) -> List[Tuple[str, str, bytes]]:
    """[(name, bytes)] -> [(name, content_type, bytes)]. Raises BugReportError with a readable reason."""
    if len(images) > MAX_IMAGES:
        raise BugReportError(f"You can attach up to {MAX_IMAGES} images.")
    out = []
    for name, data in images:
        label = (name or "image")[:100]
        if not data:
            raise BugReportError(f"{label} is empty.")
        if len(data) > MAX_IMAGE_BYTES:
            raise BugReportError(f"{label} is larger than {MAX_IMAGE_BYTES // (1024 * 1024)} MB.")
        content_type = detect_image_type(data)
        if not content_type:
            raise BugReportError(f"{label} is not a PNG, JPEG, GIF or WebP image.")
        out.append((label, content_type, data))
    return out


def clean_context(context: Optional[dict]) -> Dict[str, str]:
    """Only the known keys, as short strings: the context is shown to the administrator as plain text."""
    clean: Dict[str, str] = {}
    for key in _CONTEXT_KEYS:
        value = (context or {}).get(key)
        if isinstance(value, (str, int, float)) and str(value).strip():
            clean[key] = str(value).strip()[:_CONTEXT_VALUE_CHARS]
    return clean


# ── Writes ────────────────────────────────────────────────────────────────────

def create_report(
    user_id: str, user_email: str, description: str, context: Optional[dict] = None,
    images: Optional[List[Tuple[str, bytes]]] = None,
) -> int:
    """Save a report and its screenshots. Returns the new report id. Raises BugReportError for bad input."""
    description = (description or "").strip()
    if len(description) < 5:
        raise BugReportError("Please describe what went wrong (at least a few words).")
    if len(description) > MAX_DESCRIPTION_CHARS:
        raise BugReportError(f"The description is longer than {MAX_DESCRIPTION_CHARS} characters.")
    checked = validate_images(images or [])

    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        p = _ph(conn)
        cur = conn.cursor()
        if _is_sqlite(conn):
            cur.execute(
                f"INSERT INTO bug_reports (user_id, user_email, description, context) VALUES ({p},{p},{p},{p})",
                (user_id, user_email or "", description, json.dumps(clean_context(context))),
            )
            bug_id = int(cur.lastrowid)
        else:
            cur.execute(
                f"INSERT INTO bug_reports (user_id, user_email, description, context) VALUES ({p},{p},{p},{p}) RETURNING id",
                (user_id, user_email or "", description, json.dumps(clean_context(context))),
            )
            row = cur.fetchone()
            bug_id = int(list(row.values())[0] if hasattr(row, "values") else row[0])
        for name, content_type, data in checked:
            cur.execute(
                f"INSERT INTO bug_report_images (bug_id, filename, content_type, size, data) VALUES ({p},{p},{p},{p},{p})",
                (bug_id, name, content_type, len(data), data),
            )
        conn.commit()
        return bug_id
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def set_status(bug_id: int, status: str, note: str, admin_email: str) -> bool:
    """Mark a report resolved or open again. Returns False when there is no such report."""
    if status not in STATUSES:
        raise BugReportError("Status must be 'open' or 'resolved'.")
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        p = _ph(conn)
        cur = conn.cursor()
        now = "datetime('now')" if _is_sqlite(conn) else "NOW()"
        if status == "resolved":
            cur.execute(
                f"UPDATE bug_reports SET status = {p}, admin_note = {p}, resolved_by = {p}, resolved_at = {now} WHERE id = {p}",
                (status, (note or "")[:MAX_NOTE_CHARS], admin_email or "", int(bug_id)),
            )
        else:
            cur.execute(
                f"UPDATE bug_reports SET status = {p}, admin_note = {p}, resolved_by = '', resolved_at = NULL WHERE id = {p}",
                (status, (note or "")[:MAX_NOTE_CHARS], int(bug_id)),
            )
        changed = cur.rowcount
        conn.commit()
        return bool(changed)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ── Reads ─────────────────────────────────────────────────────────────────────

def _text(value: Any) -> str:
    if value is None:
        return ""
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _rows(cur: Any) -> List[Dict[str, Any]]:
    return [dict(r) if hasattr(r, "keys") else r for r in cur.fetchall()]


def list_reports(status: str = "open", limit: int = 100) -> Dict[str, Any]:
    """Newest first, without image bytes (each image lists its id, name, type and size)."""
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        p = _ph(conn)
        cur = conn.cursor()
        limit = max(1, min(int(limit), 500))
        if status in STATUSES:
            cur.execute(
                f"SELECT id, user_id, user_email, description, context, status, admin_note, resolved_by, created_at, resolved_at "
                f"FROM bug_reports WHERE status = {p} ORDER BY id DESC LIMIT {limit}", (status,))
        else:
            cur.execute(
                f"SELECT id, user_id, user_email, description, context, status, admin_note, resolved_by, created_at, resolved_at "
                f"FROM bug_reports ORDER BY id DESC LIMIT {limit}")
        reports = _rows(cur)

        images_by_bug: Dict[int, List[Dict[str, Any]]] = {}
        if reports:
            ids = ", ".join(str(int(r["id"])) for r in reports)
            cur.execute(f"SELECT id, bug_id, filename, content_type, size FROM bug_report_images WHERE bug_id IN ({ids}) ORDER BY id")
            for img in _rows(cur):
                images_by_bug.setdefault(int(img["bug_id"]), []).append({
                    "id": int(img["id"]), "filename": img["filename"],
                    "content_type": img["content_type"], "size": int(img["size"]),
                })

        cur.execute("SELECT status, COUNT(*) AS n FROM bug_reports GROUP BY status")
        counts = {s: 0 for s in STATUSES}
        for row in _rows(cur):
            counts[row["status"]] = int(row["n"])

        out = []
        for r in reports:
            try:
                context = json.loads(r["context"] or "{}")
            except ValueError:
                context = {}
            out.append({
                "id": int(r["id"]), "user_email": r["user_email"], "description": r["description"],
                "context": context, "status": r["status"], "admin_note": r["admin_note"],
                "resolved_by": r["resolved_by"], "created_at": _text(r["created_at"]),
                "resolved_at": _text(r["resolved_at"]), "images": images_by_bug.get(int(r["id"]), []),
            })
        return {"reports": out, "counts": counts}
    finally:
        conn.close()


def get_reporter(bug_id: int) -> str:
    """The email of who reported a bug ('' when unknown)."""
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        cur = conn.cursor()
        cur.execute(f"SELECT user_email FROM bug_reports WHERE id = {_ph(conn)}", (int(bug_id),))
        rows = _rows(cur)
        return str(rows[0]["user_email"]) if rows else ""
    finally:
        conn.close()


def get_image(bug_id: int, image_id: int) -> Optional[Tuple[str, str, bytes]]:
    """(content_type, filename, bytes) of one screenshot, or None."""
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        p = _ph(conn)
        cur = conn.cursor()
        cur.execute(
            f"SELECT content_type, filename, data FROM bug_report_images WHERE id = {p} AND bug_id = {p}",
            (int(image_id), int(bug_id)),
        )
        rows = _rows(cur)
        if not rows:
            return None
        row = rows[0]
        return row["content_type"], row["filename"], bytes(row["data"])
    finally:
        conn.close()
