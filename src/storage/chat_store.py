"""
src/storage/chat_store.py

Manages PostgreSQL (Cloud SQL) storage for conversation sessions, message turns,
and template registry metadata.

Tables:
  - conversations (session_id, user_id, title, created_at, updated_at)
  - messages (id, session_id, turn_index, user_query, output_type, response_json,
              sources_json, related_files_json, include_email, include_deck,
              source_quality_note, company_context_json, pptx_filename,
              eml_filename, created_at)
  - template_registry (template_id, template_type, gcs_bucket, gcs_object_path, ...)
  - presentation_layouts (layout_id, template_id, layout_key, source_slide_index, slot_metadata, ...)
  - document_fields (field_id, template_id, field_key, field_label, element_type, locator, ...)

Notes:
  - Uses %s placeholders (psycopg2 / pg8000 style, not SQLite ? style).
  - JSON columns are native JSONB in Postgres — no json.loads() needed on read.
  - INSERT ... RETURNING id replaces sqlite3's cur.lastrowid.
  - All context managers use explicit conn.commit() / conn.rollback().
  - user_id is the Firebase uid — NEVER accepted from the frontend.
  - Every read/write operation is scoped to the authenticated user_id.
"""

import json
import threading
from pathlib import Path
from typing import Any

from src.utils.db import get_db_connection

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _is_sqlite() -> bool:
    """Return True if we are connected to a local SQLite database."""
    import os
    db_url = os.environ.get("DATABASE_URL", "")
    return db_url.lower().startswith("sqlite")


_INITIALISED: set = set()
_INIT_LOCK = threading.Lock()


def _db_key() -> tuple:
    import os
    return (os.environ.get("DATABASE_URL", ""), os.environ.get("CLOUD_SQL_CONNECTION_NAME", ""))


def init_chat_tables():
    """Ensure conversation and message tables exist.

    Idempotent, and the DDL runs once per database per process (callers invoke this on almost
    every operation; re-running ~20 statements each time was pure overhead).
    Supports both PostgreSQL (Cloud SQL) and SQLite (local dev) schemas.
    """
    key = _db_key()
    if key in _INITIALISED:
        return
    with _INIT_LOCK:
        if key in _INITIALISED:
            return
        _create_chat_tables()
        _INITIALISED.add(key)


def _create_chat_tables():
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        if _is_sqlite():
            # ── SQLite schema (local dev) ─────────────────────────────────────
            cur.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                session_id TEXT PRIMARY KEY,
                user_id    TEXT NOT NULL DEFAULT '',
                title      TEXT NOT NULL DEFAULT 'New Pitch Brief',
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """)
            # Backfill: add user_id column if table pre-dates this migration
            try:
                cur.execute("ALTER TABLE conversations ADD COLUMN user_id TEXT NOT NULL DEFAULT '';")
            except Exception:
                pass  # column already exists
            cur.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id                   INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id           TEXT NOT NULL,
                turn_index           INTEGER NOT NULL,
                user_query           TEXT NOT NULL,
                output_type          TEXT NOT NULL,
                response_json        TEXT NOT NULL,
                sources_json         TEXT,
                related_files_json   TEXT,
                include_email        INTEGER NOT NULL DEFAULT 0,
                include_deck         INTEGER NOT NULL DEFAULT 0,
                source_quality_note  TEXT,
                company_context_json TEXT,
                pptx_filename        TEXT,
                eml_filename         TEXT,
                created_at           TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """)
            cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
            """)
            cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversations_updated ON conversations(updated_at);
            """)
            cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations(user_id);
            """)
            # ── Template registry tables (SQLite) ─────────────────────────────
            cur.execute("""
            CREATE TABLE IF NOT EXISTS template_registry (
                template_id      TEXT PRIMARY KEY,
                template_type    TEXT NOT NULL,
                template_name    TEXT NOT NULL,
                version          TEXT NOT NULL DEFAULT 'v1',
                gcs_bucket       TEXT NOT NULL,
                gcs_object_path  TEXT NOT NULL,
                mime_type        TEXT NOT NULL,
                is_active        INTEGER NOT NULL DEFAULT 0,
                is_default       INTEGER NOT NULL DEFAULT 0,
                checksum         TEXT,
                metadata_json    TEXT NOT NULL DEFAULT '{}',
                created_at       TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at       TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """)
            cur.execute("""
            CREATE TABLE IF NOT EXISTS presentation_layouts (
                layout_id          TEXT PRIMARY KEY,
                template_id        TEXT NOT NULL REFERENCES template_registry(template_id) ON DELETE CASCADE,
                layout_key         TEXT NOT NULL,
                layout_name        TEXT NOT NULL,
                source_slide_index INTEGER NOT NULL,
                layout_type        TEXT NOT NULL DEFAULT 'content',
                slot_metadata_json TEXT NOT NULL DEFAULT '{}',
                ordering           INTEGER NOT NULL DEFAULT 0,
                is_required        INTEGER NOT NULL DEFAULT 0,
                allowed_repeats    INTEGER NOT NULL DEFAULT 1,
                metadata_json      TEXT NOT NULL DEFAULT '{}',
                created_at         TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """)
            cur.execute("""
            CREATE TABLE IF NOT EXISTS document_fields (
                field_id       TEXT PRIMARY KEY,
                template_id    TEXT NOT NULL REFERENCES template_registry(template_id) ON DELETE CASCADE,
                field_key      TEXT NOT NULL,
                field_label    TEXT NOT NULL,
                element_type   TEXT NOT NULL DEFAULT 'paragraph',
                locator_json   TEXT NOT NULL DEFAULT '{}',
                ordering       INTEGER NOT NULL DEFAULT 0,
                is_required    INTEGER NOT NULL DEFAULT 0,
                max_words      INTEGER,
                metadata_json  TEXT NOT NULL DEFAULT '{}',
                created_at     TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """)
            # ── Google Drive integration tables (SQLite) ──────────────────────
            cur.execute("""
            CREATE TABLE IF NOT EXISTS user_drive_connections (
                id                      TEXT PRIMARY KEY,
                application_user_id     TEXT NOT NULL UNIQUE,
                google_account_email    TEXT NOT NULL,
                encrypted_refresh_token TEXT NOT NULL,
                scopes                  TEXT NOT NULL,
                connected_at            TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at              TEXT NOT NULL DEFAULT (datetime('now')),
                status                  TEXT NOT NULL DEFAULT 'connected'
            );
            """)
            cur.execute("""
            CREATE TABLE IF NOT EXISTS user_drive_folders (
                id                  TEXT PRIMARY KEY,
                application_user_id TEXT NOT NULL,
                folder_type         TEXT NOT NULL,
                drive_folder_id     TEXT NOT NULL,
                folder_name         TEXT NOT NULL,
                created_at          TEXT NOT NULL DEFAULT (datetime('now')),
                UNIQUE(application_user_id, folder_type)
            );
            """)
            cur.execute("""
            CREATE TABLE IF NOT EXISTS generated_artifacts (
                filename   TEXT PRIMARY KEY,
                user_id    TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """)
        else:
            # ── PostgreSQL schema (Cloud SQL) ─────────────────────────────────
            cur.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                session_id TEXT PRIMARY KEY,
                user_id    TEXT NOT NULL DEFAULT '',
                title      TEXT NOT NULL DEFAULT 'New Pitch Brief',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """)
            # Backfill: add user_id column if table pre-dates this migration
            try:
                cur.execute("""
                ALTER TABLE conversations ADD COLUMN IF NOT EXISTS user_id TEXT NOT NULL DEFAULT '';
                """)
            except Exception:
                pass  # column already exists
            cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations(user_id);
            """)
            cur.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id                   BIGSERIAL PRIMARY KEY,
                session_id           TEXT NOT NULL REFERENCES conversations(session_id) ON DELETE CASCADE,
                turn_index           INTEGER NOT NULL CHECK (turn_index > 0),
                user_query           TEXT NOT NULL,
                output_type          TEXT NOT NULL,
                response_json        JSONB NOT NULL,
                sources_json         JSONB,
                related_files_json   JSONB,
                include_email        BOOLEAN NOT NULL DEFAULT FALSE,
                include_deck         BOOLEAN NOT NULL DEFAULT FALSE,
                source_quality_note  TEXT,
                company_context_json JSONB,
                pptx_filename        TEXT,
                eml_filename         TEXT,
                created_at           TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """)
            cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
            """)
            cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversations_updated ON conversations(updated_at DESC);
            """)
            # ── Template registry tables (PostgreSQL) ─────────────────────────
            cur.execute("""
            CREATE TABLE IF NOT EXISTS template_registry (
                template_id      TEXT PRIMARY KEY,
                template_type    TEXT NOT NULL,
                template_name    TEXT NOT NULL,
                version          TEXT NOT NULL DEFAULT 'v1',
                gcs_bucket       TEXT NOT NULL,
                gcs_object_path  TEXT NOT NULL,
                mime_type        TEXT NOT NULL,
                is_active        BOOLEAN NOT NULL DEFAULT FALSE,
                is_default       BOOLEAN NOT NULL DEFAULT FALSE,
                checksum         TEXT,
                metadata         JSONB NOT NULL DEFAULT '{}',
                created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """)
            cur.execute("""
            CREATE TABLE IF NOT EXISTS presentation_layouts (
                layout_id          TEXT PRIMARY KEY,
                template_id        TEXT NOT NULL REFERENCES template_registry(template_id) ON DELETE CASCADE,
                layout_key         TEXT NOT NULL,
                layout_name        TEXT NOT NULL,
                source_slide_index INTEGER NOT NULL,
                layout_type        TEXT NOT NULL DEFAULT 'content',
                slot_metadata      JSONB NOT NULL DEFAULT '{}',
                ordering           INTEGER NOT NULL DEFAULT 0,
                is_required        BOOLEAN NOT NULL DEFAULT FALSE,
                allowed_repeats    INTEGER NOT NULL DEFAULT 1,
                metadata           JSONB NOT NULL DEFAULT '{}',
                created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """)
            cur.execute("""
            CREATE TABLE IF NOT EXISTS document_fields (
                field_id       TEXT PRIMARY KEY,
                template_id    TEXT NOT NULL REFERENCES template_registry(template_id) ON DELETE CASCADE,
                field_key      TEXT NOT NULL,
                field_label    TEXT NOT NULL,
                element_type   TEXT NOT NULL DEFAULT 'paragraph',
                locator        JSONB NOT NULL DEFAULT '{}',
                ordering       INTEGER NOT NULL DEFAULT 0,
                is_required    BOOLEAN NOT NULL DEFAULT FALSE,
                max_words      INTEGER,
                metadata       JSONB NOT NULL DEFAULT '{}',
                created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """)
            # ── Google Drive integration tables (PostgreSQL) ──────────────────
            cur.execute("""
            CREATE TABLE IF NOT EXISTS user_drive_connections (
                id                      TEXT PRIMARY KEY,
                application_user_id     TEXT NOT NULL UNIQUE,
                google_account_email    TEXT NOT NULL,
                encrypted_refresh_token TEXT NOT NULL,
                scopes                  TEXT NOT NULL,
                connected_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                status                  TEXT NOT NULL DEFAULT 'connected'
            );
            """)
            cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_drive_conn_user ON user_drive_connections(application_user_id);
            """)
            cur.execute("""
            CREATE TABLE IF NOT EXISTS user_drive_folders (
                id                  TEXT PRIMARY KEY,
                application_user_id TEXT NOT NULL,
                folder_type         TEXT NOT NULL,
                drive_folder_id     TEXT NOT NULL,
                folder_name         TEXT NOT NULL,
                created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                UNIQUE(application_user_id, folder_type)
            );
            """)
            cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_drive_folders_user ON user_drive_folders(application_user_id);
            """)
            cur.execute("""
            CREATE TABLE IF NOT EXISTS generated_artifacts (
                filename   TEXT PRIMARY KEY,
                user_id    TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """)

        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    _ensure_turn_unique_index()


def _ensure_turn_unique_index() -> None:
    """
    Enforce one row per (session_id, turn_index) so concurrent saves cannot silently collide.
    Kept in its own transaction: if legacy data already contains duplicates the index cannot be
    built, which must not break start-up (save_message_turn still retries safely).
    """
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_messages_session_turn "
            "ON messages(session_id, turn_index)"
        )
        conn.commit()
    except Exception as exc:
        conn.rollback()
        print(f"[chat_store] Could not create uq_messages_session_turn (duplicate turns exist?): {exc}")
    finally:
        conn.close()


def record_artifact(user_id: str, filename: str) -> None:
    """
    Remember that `filename` (a generated .pptx / .docx) belongs to `user_id`. A revised or
    regenerated file is not part of any saved turn, so this is how its download link is authorised.
    """
    if not user_id or not filename:
        return
    init_chat_tables()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        ph = "?" if _is_sqlite() else "%s"
        cur.execute(
            f"INSERT INTO generated_artifacts (filename, user_id) VALUES ({ph}, {ph}) "
            f"ON CONFLICT (filename) DO NOTHING",
            (filename, user_id),
        )
        conn.commit()
    finally:
        conn.close()


def user_owns_artifact(user_id: str, filename: str) -> bool:
    """True if a generated file (pptx/docx) was produced for this user: in one of their saved
    conversations, or recorded when it was built (revisions and regenerations)."""
    init_chat_tables()
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        ph = "?" if _is_sqlite() else "%s"
        cur.execute(
            f"""
            SELECT 1 FROM messages m
            JOIN conversations c ON c.session_id = m.session_id
            WHERE c.user_id = {ph} AND (m.pptx_filename = {ph} OR m.eml_filename = {ph})
            LIMIT 1
            """,
            (user_id, filename, filename),
        )
        if cur.fetchone() is not None:
            return True
        cur.execute(
            f"SELECT 1 FROM generated_artifacts WHERE user_id = {ph} AND filename = {ph} LIMIT 1",
            (user_id, filename),
        )
        return cur.fetchone() is not None
    finally:
        conn.close()


def get_turn_chunk_ids(session_id: str, user_id: str) -> set:
    """
    Every chunk id that was retrieved for any turn of this (owned) conversation. Used to make
    sure a revision request can only reference evidence that conversation actually used.
    """
    chunk_ids: set = set()
    for turn in get_conversation_history(session_id, user_id):
        resp = turn.get("response") or {}
        if not isinstance(resp, dict):
            continue
        for doc in resp.get("source_documents") or []:
            if isinstance(doc, dict) and doc.get("chunk_id"):
                chunk_ids.add(doc["chunk_id"])
        for cid in (resp.get("provenance") or {}).get("chunk_ids_used") or []:
            chunk_ids.add(cid)
    return chunk_ids


# ── Template Registry CRUD ────────────────────────────────────────────────────

def get_active_template(template_type: str) -> dict | None:
    """
    Return the single active template row for a given type, or None.

    Args:
        template_type: "presentation" | "document"

    Returns:
        dict with keys: template_id, template_type, template_name, version,
        gcs_bucket, gcs_object_path, mime_type, checksum, metadata
    """
    conn = get_db_connection()
    cur  = conn.cursor()
    try:
        is_sqlite = _is_sqlite()
        ph = "?" if is_sqlite else "%s"
        if is_sqlite:
            cur.execute(
                f"SELECT * FROM template_registry WHERE template_type = {ph} AND is_active = 1 LIMIT 1",
                (template_type,)
            )
        else:
            cur.execute(
                f"SELECT * FROM template_registry WHERE template_type = {ph} AND is_active = TRUE LIMIT 1",
                (template_type,)
            )
        row = cur.fetchone()
        if not row:
            return None
        result = dict(row)
        # Normalise metadata field (SQLite stores as JSON text)
        if is_sqlite:
            result["metadata"] = _parse_json(result.pop("metadata_json", "{}"))
        return result
    finally:
        cur.close()
        conn.close()


def get_presentation_layouts(template_id: str) -> list[dict]:
    """
    Return all presentation_layouts rows for a template, ordered by ordering asc.

    Each dict has: layout_id, template_id, layout_key, layout_name,
    source_slide_index, layout_type, slot_metadata, ordering, is_required, allowed_repeats
    """
    conn = get_db_connection()
    cur  = conn.cursor()
    try:
        is_sqlite = _is_sqlite()
        ph = "?" if is_sqlite else "%s"
        cur.execute(
            f"SELECT * FROM presentation_layouts WHERE template_id = {ph} ORDER BY ordering ASC",
            (template_id,)
        )
        rows = cur.fetchall()
        results = []
        for row in rows:
            r = dict(row)
            if is_sqlite:
                r["slot_metadata"] = _parse_json(r.pop("slot_metadata_json", "{}"))
                r["metadata"]      = _parse_json(r.pop("metadata_json", "{}"))
            results.append(r)
        return results
    finally:
        cur.close()
        conn.close()


def get_document_fields(template_id: str) -> list[dict]:
    """
    Return all document_fields rows for a template, ordered by ordering asc.

    Each dict has: field_id, template_id, field_key, field_label,
    element_type, locator, ordering, is_required, max_words
    """
    conn = get_db_connection()
    cur  = conn.cursor()
    try:
        is_sqlite = _is_sqlite()
        ph = "?" if is_sqlite else "%s"
        cur.execute(
            f"SELECT * FROM document_fields WHERE template_id = {ph} ORDER BY ordering ASC",
            (template_id,)
        )
        rows = cur.fetchall()
        results = []
        for row in rows:
            r = dict(row)
            if is_sqlite:
                r["locator"]  = _parse_json(r.pop("locator_json", "{}"))
                r["metadata"] = _parse_json(r.pop("metadata_json", "{}"))
            results.append(r)
        return results
    finally:
        cur.close()
        conn.close()


def register_template(
    template_id: str,
    template_type: str,
    template_name: str,
    version: str,
    gcs_bucket: str,
    gcs_object_path: str,
    mime_type: str,
    checksum: str | None = None,
    metadata: dict | None = None,
) -> None:
    """
    Upsert a template_registry row.
    Does NOT set is_active — call set_active_template() separately.
    """
    conn = get_db_connection()
    cur  = conn.cursor()
    try:
        is_sqlite = _is_sqlite()
        meta_str  = json.dumps(metadata or {})
        if is_sqlite:
            cur.execute("""
            INSERT INTO template_registry
                (template_id, template_type, template_name, version,
                 gcs_bucket, gcs_object_path, mime_type, checksum, metadata_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(template_id) DO UPDATE SET
                template_name   = excluded.template_name,
                version         = excluded.version,
                gcs_bucket      = excluded.gcs_bucket,
                gcs_object_path = excluded.gcs_object_path,
                mime_type       = excluded.mime_type,
                checksum        = excluded.checksum,
                metadata_json   = excluded.metadata_json,
                updated_at      = datetime('now')
            """, (template_id, template_type, template_name, version,
                  gcs_bucket, gcs_object_path, mime_type, checksum, meta_str))
        else:
            cur.execute("""
            INSERT INTO template_registry
                (template_id, template_type, template_name, version,
                 gcs_bucket, gcs_object_path, mime_type, checksum, metadata, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, NOW())
            ON CONFLICT(template_id) DO UPDATE SET
                template_name   = EXCLUDED.template_name,
                version         = EXCLUDED.version,
                gcs_bucket      = EXCLUDED.gcs_bucket,
                gcs_object_path = EXCLUDED.gcs_object_path,
                mime_type       = EXCLUDED.mime_type,
                checksum        = EXCLUDED.checksum,
                metadata        = EXCLUDED.metadata,
                updated_at      = NOW()
            """, (template_id, template_type, template_name, version,
                  gcs_bucket, gcs_object_path, mime_type, checksum, meta_str))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


def register_presentation_layout(
    layout_id: str,
    template_id: str,
    layout_key: str,
    layout_name: str,
    source_slide_index: int,
    layout_type: str = "content",
    slot_metadata: dict | None = None,
    ordering: int = 0,
    is_required: bool = False,
    allowed_repeats: int = 1,
    metadata: dict | None = None,
) -> None:
    """Upsert a presentation_layouts row."""
    conn = get_db_connection()
    cur  = conn.cursor()
    try:
        is_sqlite = _is_sqlite()
        slot_str  = json.dumps(slot_metadata or {})
        meta_str  = json.dumps(metadata or {})
        req_val   = 1 if is_required else 0
        if is_sqlite:
            cur.execute("""
            INSERT INTO presentation_layouts
                (layout_id, template_id, layout_key, layout_name,
                 source_slide_index, layout_type, slot_metadata_json,
                 ordering, is_required, allowed_repeats, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(layout_id) DO UPDATE SET
                layout_key         = excluded.layout_key,
                layout_name        = excluded.layout_name,
                source_slide_index = excluded.source_slide_index,
                layout_type        = excluded.layout_type,
                slot_metadata_json = excluded.slot_metadata_json,
                ordering           = excluded.ordering,
                is_required        = excluded.is_required,
                allowed_repeats    = excluded.allowed_repeats,
                metadata_json      = excluded.metadata_json
            """, (layout_id, template_id, layout_key, layout_name,
                  source_slide_index, layout_type, slot_str,
                  ordering, req_val, allowed_repeats, meta_str))
        else:
            cur.execute("""
            INSERT INTO presentation_layouts
                (layout_id, template_id, layout_key, layout_name,
                 source_slide_index, layout_type, slot_metadata,
                 ordering, is_required, allowed_repeats, metadata)
            VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s::jsonb)
            ON CONFLICT(layout_id) DO UPDATE SET
                layout_key         = EXCLUDED.layout_key,
                layout_name        = EXCLUDED.layout_name,
                source_slide_index = EXCLUDED.source_slide_index,
                layout_type        = EXCLUDED.layout_type,
                slot_metadata      = EXCLUDED.slot_metadata,
                ordering           = EXCLUDED.ordering,
                is_required        = EXCLUDED.is_required,
                allowed_repeats    = EXCLUDED.allowed_repeats,
                metadata           = EXCLUDED.metadata
            """, (layout_id, template_id, layout_key, layout_name,
                  source_slide_index, layout_type, slot_str,
                  ordering, is_required, allowed_repeats, meta_str))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


def register_document_field(
    field_id: str,
    template_id: str,
    field_key: str,
    field_label: str,
    element_type: str = "paragraph",
    locator: dict | None = None,
    ordering: int = 0,
    is_required: bool = False,
    max_words: int | None = None,
    metadata: dict | None = None,
) -> None:
    """Upsert a document_fields row."""
    conn = get_db_connection()
    cur  = conn.cursor()
    try:
        is_sqlite = _is_sqlite()
        loc_str   = json.dumps(locator or {})
        meta_str  = json.dumps(metadata or {})
        req_val   = 1 if is_required else 0
        if is_sqlite:
            cur.execute("""
            INSERT INTO document_fields
                (field_id, template_id, field_key, field_label,
                 element_type, locator_json, ordering, is_required, max_words, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(field_id) DO UPDATE SET
                field_key     = excluded.field_key,
                field_label   = excluded.field_label,
                element_type  = excluded.element_type,
                locator_json  = excluded.locator_json,
                ordering      = excluded.ordering,
                is_required   = excluded.is_required,
                max_words     = excluded.max_words,
                metadata_json = excluded.metadata_json
            """, (field_id, template_id, field_key, field_label,
                  element_type, loc_str, ordering, req_val, max_words, meta_str))
        else:
            cur.execute("""
            INSERT INTO document_fields
                (field_id, template_id, field_key, field_label,
                 element_type, locator, ordering, is_required, max_words, metadata)
            VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s::jsonb)
            ON CONFLICT(field_id) DO UPDATE SET
                field_key    = EXCLUDED.field_key,
                field_label  = EXCLUDED.field_label,
                element_type = EXCLUDED.element_type,
                locator      = EXCLUDED.locator,
                ordering     = EXCLUDED.ordering,
                is_required  = EXCLUDED.is_required,
                max_words    = EXCLUDED.max_words,
                metadata     = EXCLUDED.metadata
            """, (field_id, template_id, field_key, field_label,
                  element_type, loc_str, ordering, is_required, max_words, meta_str))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


def set_active_template(template_id: str, template_type: str) -> None:
    """
    Set the specified template as active and deactivate all others of the same type.
    This is the only way to change the active template — never done implicitly.
    """
    conn = get_db_connection()
    cur  = conn.cursor()
    try:
        is_sqlite = _is_sqlite()
        ph = "?" if is_sqlite else "%s"
        # Deactivate all templates of this type
        if is_sqlite:
            cur.execute(
                f"UPDATE template_registry SET is_active = 0 WHERE template_type = {ph}",
                (template_type,)
            )
            cur.execute(
                f"UPDATE template_registry SET is_active = 1 WHERE template_id = {ph}",
                (template_id,)
            )
        else:
            cur.execute(
                f"UPDATE template_registry SET is_active = FALSE WHERE template_type = {ph}",
                (template_type,)
            )
            cur.execute(
                f"UPDATE template_registry SET is_active = TRUE, updated_at = NOW() WHERE template_id = {ph}",
                (template_id,)
            )
        conn.commit()
        print(f"[template_registry] set_active_template: {template_id} is now active for type '{template_type}'")
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


def _parse_json(val: Any) -> Any:
    """Safely parse JSON field from DB (handles text in SQLite vs native JSONB in Postgres)."""
    if val is None:
        return None
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return val
    return val


def create_or_get_conversation(
    session_id: str,
    user_id: str,
    title: str = "New Pitch Brief",
) -> dict[str, Any]:
    """Create a new conversation owned by user_id if it doesn't exist, or return existing.

    Raises PermissionError if the conversation exists but is owned by a different user.
    """
    init_chat_tables()
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        is_sqlite = _is_sqlite()
        ph = "?" if is_sqlite else "%s"

        cur.execute(
            f"SELECT session_id, user_id, title, created_at, updated_at FROM conversations WHERE session_id = {ph}",
            (session_id,)
        )
        row = cur.fetchone()
        if row:
            existing = dict(row)
            # A row with no owner (pre-auth legacy data) is NOT claimable: session ids are
            # guessable, so "first caller wins" would let anyone adopt another person's history.
            if existing.get("user_id") != user_id:
                raise PermissionError(
                    f"Conversation {session_id} belongs to another user."
                )
            return existing

        cur.execute(
            f"INSERT INTO conversations (session_id, user_id, title) VALUES ({ph}, {ph}, {ph})",
            (session_id, user_id, title)
        )
        conn.commit()

        cur.execute(
            f"SELECT session_id, user_id, title, created_at, updated_at FROM conversations WHERE session_id = {ph}",
            (session_id,)
        )
        new_row = cur.fetchone()
        return dict(new_row)
    except PermissionError:
        raise
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def update_conversation_title(session_id: str, user_id: str, title: str):
    """Update title and updated_at of a conversation (ownership-verified)."""
    init_chat_tables()
    _assert_owns_conversation(session_id, user_id)
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        is_sqlite = _is_sqlite()
        ph = "?" if is_sqlite else "%s"
        now_fn = "datetime('now')" if is_sqlite else "NOW()"

        cur.execute(
            f"UPDATE conversations SET title = {ph}, updated_at = {now_fn} WHERE session_id = {ph} AND user_id = {ph}",
            (title, session_id, user_id)
        )
        conn.commit()
    except PermissionError:
        raise
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _assert_owns_conversation(session_id: str, user_id: str) -> None:
    """Raise PermissionError if session_id does not belong to user_id."""
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        ph = "?" if _is_sqlite() else "%s"
        cur.execute(
            f"SELECT user_id FROM conversations WHERE session_id = {ph}",
            (session_id,)
        )
        row = cur.fetchone()
        if not row:
            raise PermissionError(f"Conversation {session_id} not found.")
        owner = dict(row).get("user_id", "")
        if owner != user_id:   # includes legacy rows with an empty owner
            raise PermissionError(
                f"Conversation {session_id} belongs to another user."
            )
    finally:
        conn.close()


def get_turn_at(session_id: str, user_id: str, number: int) -> tuple[int, str] | None:
    """(turn_index, user_query) of the number-th turn (1-based, in order) of the user's own conversation."""
    _assert_owns_conversation(session_id, user_id)
    conn = get_db_connection()
    try:
        ph = "?" if _is_sqlite() else "%s"
        cur = conn.cursor()
        cur.execute(
            f"SELECT turn_index, user_query FROM messages WHERE session_id = {ph} ORDER BY turn_index ASC LIMIT 1 OFFSET {int(number) - 1}",
            (session_id,),
        )
        row = cur.fetchone()
        if not row:
            return None
        r = dict(row) if hasattr(row, "keys") else {"turn_index": row[0], "user_query": row[1]}
        return int(r["turn_index"]), str(r["user_query"])
    finally:
        conn.close()


def get_turn_snapshot(session_id: str, user_id: str, number: int) -> dict[str, Any] | None:
    """
    What the user saw on the number-th turn (1-based) of their own conversation: the question, the answer text, the
    answer's badge and the titles of its sources. Used to show a reviewer exactly what a rating was about.
    """
    turns = get_conversation_history(session_id, user_id)          # also checks that the user owns the conversation
    if number < 1 or number > len(turns):
        return None
    turn = turns[number - 1]
    response = turn.get("response") or {}
    facing = response.get("user_facing") or {}
    sources = [str(s) for s in (turn.get("sources") or []) if isinstance(s, (str, int))]
    # The evidence the answer cited (references only, never chunk text), so a reviewer can see what it was built from.
    drawer = ((response.get("provenance") or {}).get("evidence_drawer")) or []
    evidence_refs = [
        {"chunk_id": d.get("chunk_id"), "document_id": d.get("document_id") or d.get("doc_id"), "section": d.get("section")}
        for d in drawer if isinstance(d, dict)
    ]
    return {
        "query": str(turn.get("user_query") or ""),
        "answer": str(facing.get("formatted_markdown") or response.get("chat_response") or ""),
        "badge": str(facing.get("status_badge") or response.get("status_badge") or ""),
        "sources": sources,
        "evidence_refs": evidence_refs,
    }


def _old_auto_title(first_query: str) -> str:
    """What conversations were named before short names existed: the first 28 characters of the first question, then an ellipsis."""
    return (first_query[:28] + "…") if len(first_query) > 28 else first_query


def retitle_auto_titles(user_id: str, limit: int = 200) -> int:
    """
    Give the user's older conversations the short name new ones get. Only a conversation whose name is EXACTLY what the old rule made from its
    first question is renamed, so a name the person typed is never touched. The time of the last message is left alone, so the list order
    does not change. Returns how many were renamed; never raises (a name is not worth failing the list for).
    """
    try:
        from src.storage.chat_title import short_title
        conn = get_db_connection()
        cur = conn.cursor()
        try:
            ph = "?" if _is_sqlite() else "%s"
            cur.execute(f"""
            SELECT c.session_id, c.title, m.user_query
            FROM conversations c JOIN messages m ON m.session_id = c.session_id AND m.turn_index = 1
            WHERE c.user_id = {ph}
            ORDER BY c.updated_at DESC
            LIMIT {int(limit)}
            """, (user_id,))
            renamed = 0
            for row in [dict(r) for r in cur.fetchall()]:
                query = row.get("user_query") or ""
                new = short_title(query)
                if row["title"] == _old_auto_title(query) and new and new != row["title"]:
                    cur.execute(f"UPDATE conversations SET title = {ph} WHERE session_id = {ph} AND user_id = {ph}", (new, row["session_id"], user_id))
                    renamed += 1
            if renamed:
                conn.commit()
            return renamed
        finally:
            conn.close()
    except Exception as exc:
        print(f"[chat_store] older conversation names not refreshed ({type(exc).__name__}: {exc})")
        return 0


_TITLE_TRIED: set[str] = set()      # conversations the model was already asked about in this process (a failure is not retried on every list)


def upgrade_title(session_id: str, user_id: str, query: str, answer: str = "") -> bool:
    """
    Replace a conversation's trimmed-question name with a model-written topic title. Only a conversation still carrying the rule's name
    (what short_title makes from its first question) is changed, so a name the person typed is never overwritten. Never raises.
    """
    try:
        from src.storage.chat_title import ai_title, short_title
        _TITLE_TRIED.add(session_id)
        new = ai_title(query, answer)
        if not new:
            return False
        rule = short_title(query)
        conn = get_db_connection()
        cur = conn.cursor()
        try:
            ph = "?" if _is_sqlite() else "%s"
            cur.execute(
                f"UPDATE conversations SET title = {ph} WHERE session_id = {ph} AND user_id = {ph} AND title = {ph}",
                (new, session_id, user_id, rule),
            )
            changed = (cur.rowcount or 0) > 0
            conn.commit()
            return changed
        finally:
            conn.close()
    except Exception as exc:
        print(f"[chat_store] title not upgraded ({type(exc).__name__}: {exc})")
        return False


def upgrade_titles_in_background(user_id: str, limit: int = 6) -> None:
    """Name the user's most recent conversations that still carry the rule's name, one background thread, never blocking the list."""
    import os
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return

    def _work() -> None:
        try:
            from src.storage.chat_title import short_title
            conn = get_db_connection()
            cur = conn.cursor()
            try:
                ph = "?" if _is_sqlite() else "%s"
                cur.execute(f"""
                SELECT c.session_id, c.title, m.user_query, m.response_json
                FROM conversations c JOIN messages m ON m.session_id = c.session_id AND m.turn_index = 1
                WHERE c.user_id = {ph}
                ORDER BY c.updated_at DESC
                LIMIT 40
                """, (user_id,))
                rows = [dict(r) for r in cur.fetchall()]
            finally:
                conn.close()
            done = 0
            for row in rows:
                if done >= limit:
                    break
                sid, query = row["session_id"], row.get("user_query") or ""
                if sid in _TITLE_TRIED or not query or row["title"] != short_title(query):
                    continue
                answer = ""
                try:
                    data = row.get("response_json")
                    data = json.loads(data) if isinstance(data, str) else (data or {})
                    answer = str((data.get("user_facing") or {}).get("formatted_markdown") or "")
                except Exception:
                    pass
                upgrade_title(sid, user_id, query, answer)
                done += 1
        except Exception as exc:
            print(f"[chat_store] titles not refreshed ({type(exc).__name__}: {exc})")

    threading.Thread(target=_work, name="chat-titles", daemon=True).start()


def list_conversations(user_id: str) -> list[dict[str, Any]]:
    """List conversations belonging to user_id, ordered by updated_at DESC."""
    init_chat_tables()
    retitle_auto_titles(user_id)
    upgrade_titles_in_background(user_id)
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        ph = "?" if _is_sqlite() else "%s"
        cur.execute(f"""
        SELECT c.session_id, c.title, c.created_at, c.updated_at,
               COUNT(m.id) AS turn_count
        FROM conversations c
        LEFT JOIN messages m ON c.session_id = m.session_id
        WHERE c.user_id = {ph}
        GROUP BY c.session_id, c.title, c.created_at, c.updated_at
        ORDER BY c.updated_at DESC
        """, (user_id,))
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def get_conversation_history(session_id: str, user_id: str) -> list[dict[str, Any]]:
    """
    Get all turns for a conversation formatted for the frontend and pipeline context.
    Enforces user_id ownership before returning any data.
    JSON columns are parsed safely for both SQLite (TEXT) and Postgres (JSONB).
    """
    init_chat_tables()
    _assert_owns_conversation(session_id, user_id)
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        is_sqlite = _is_sqlite()
        ph = "?" if is_sqlite else "%s"

        cur.execute(f"""
        SELECT id, session_id, turn_index, user_query, output_type, response_json,
               sources_json, related_files_json, include_email, include_deck,
               source_quality_note, company_context_json, pptx_filename,
               eml_filename, created_at
        FROM messages
        WHERE session_id = {ph}
        ORDER BY turn_index ASC, id ASC
        """, (session_id,))

        rows = cur.fetchall()
        turns = []
        for r in rows:
            response    = _parse_json(r["response_json"]) or {}
            sources     = _parse_json(r["sources_json"]) or []
            rel_files   = _parse_json(r["related_files_json"]) or []
            company_ctx = _parse_json(r["company_context_json"])

            turns.append({
                "id":                 r["id"],
                "user_query":         r["user_query"],
                "output_type":        r["output_type"],
                "response":           response,
                "sources":            sources,
                "related_files":      rel_files,
                "include_email":      bool(r["include_email"]),
                "include_deck":       bool(r["include_deck"]),
                "source_quality_note": r["source_quality_note"] or "case_study",
                "company_context":    company_ctx,
                "pptx_filename":      r["pptx_filename"],
                "eml_filename":       r["eml_filename"],
                "created_at":         str(r["created_at"]),
                "loading":            False,
            })
        return turns
    finally:
        conn.close()


def get_conversation_context_for_prompt(
    session_id: str,
    user_id: str,
    max_turns: int = 6,
) -> list[dict[str, Any]]:
    """
    Returns recent history as [{role, content}] for prompt injection.
    Ownership is enforced via get_conversation_history.
    """
    turns = get_conversation_history(session_id, user_id)
    history_items = []
    for t in turns[-max_turns:]:
        history_items.append({"role": "user", "content": t["user_query"]})
        resp = t["response"]
        content = ""
        if isinstance(resp, dict):
            if "chat_response" in resp:
                content = resp["chat_response"]
            elif "one_slide_summary" in resp and isinstance(resp["one_slide_summary"], dict):
                title = resp["one_slide_summary"].get("title", "")
                body  = resp["one_slide_summary"].get("body", "")
                content = f"Pitch Summary: {title}. {body}"
        if content:
            history_items.append({"role": "assistant", "content": content})
    return history_items


def _insert_message_turn(
    session_id: str,
    user_id: str,
    user_query: str,
    output_type: str,
    response: dict,
    sources: list[str] | None = None,
    related_files: list[dict] | None = None,
    include_email: bool = False,
    include_deck: bool = False,
    source_quality_note: str = "case_study",
    company_context: dict | None = None,
    pptx_filename: str | None = None,
    eml_filename: str | None = None,
) -> int:
    """Save a completed conversation turn (ownership-verified). Returns the new message id."""
    init_chat_tables()
    create_or_get_conversation(session_id, user_id)

    conn = get_db_connection()
    cur = conn.cursor()
    try:
        is_sqlite = _is_sqlite()
        ph = "?" if is_sqlite else "%s"
        now_fn = "datetime('now')" if is_sqlite else "NOW()"

        # Next turn index. MAX (not COUNT) so a gap can never cause a collision; the
        # unique index + retry in save_message_turn covers concurrent writers.
        cur.execute(
            f"SELECT COALESCE(MAX(turn_index), 0) AS last_turn FROM messages WHERE session_id = {ph}",
            (session_id,),
        )
        turn_index = cur.fetchone()["last_turn"] + 1

        if is_sqlite:
            cur.execute("""
            INSERT INTO messages (
                session_id, turn_index, user_query, output_type, response_json,
                sources_json, related_files_json, include_email, include_deck,
                source_quality_note, company_context_json, pptx_filename, eml_filename
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session_id,
                turn_index,
                user_query,
                output_type,
                json.dumps(response),
                json.dumps(sources or []),
                json.dumps(related_files or []),
                1 if include_email else 0,
                1 if include_deck else 0,
                source_quality_note,
                json.dumps(company_context) if company_context else None,
                pptx_filename,
                eml_filename,
            ))
            message_id = cur.lastrowid
        else:
            cur.execute("""
            INSERT INTO messages (
                session_id, turn_index, user_query, output_type, response_json,
                sources_json, related_files_json, include_email, include_deck,
                source_quality_note, company_context_json, pptx_filename, eml_filename
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """, (
                session_id,
                turn_index,
                user_query,
                output_type,
                json.dumps(response),
                json.dumps(sources or []),
                json.dumps(related_files or []),
                include_email,
                include_deck,
                source_quality_note,
                json.dumps(company_context) if company_context else None,
                pptx_filename,
                eml_filename,
            ))
            message_id = cur.fetchone()["id"]

        # Auto-generate title from first turn if still default
        cur.execute(f"SELECT title FROM conversations WHERE session_id = {ph}", (session_id,))
        row = cur.fetchone()
        current_title = row["title"] if row else ""

        if turn_index == 1 and (not current_title or current_title in ("New Pitch Brief", "Fintech Fraud Pitch")):
            try:
                from src.storage.chat_title import short_title
                clean_title = short_title(user_query)
            except Exception as exc:                     # a name is never worth losing the saved answer for
                print(f"[chat_store] short name not made ({type(exc).__name__}: {exc})")
                clean_title = _old_auto_title(user_query)
            cur.execute(
                f"UPDATE conversations SET title = {ph}, updated_at = {now_fn} WHERE session_id = {ph}",
                (clean_title, session_id)
            )
        else:
            cur.execute(
                f"UPDATE conversations SET updated_at = {now_fn} WHERE session_id = {ph}",
                (session_id,)
            )

        conn.commit()
        if turn_index == 1:
            _schedule_title_upgrade(session_id, user_id, user_query, response)
        return message_id
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _schedule_title_upgrade(session_id: str, user_id: str, query: str, response: dict) -> None:
    """After the first answer is saved, name the conversation with the model in the background (the rule's name is already in place)."""
    import os
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    try:
        answer = str(((response or {}).get("user_facing") or {}).get("formatted_markdown") or "")
    except Exception:
        answer = ""
    threading.Thread(target=upgrade_title, args=(session_id, user_id, query, answer), name="chat-title", daemon=True).start()


def save_message_turn(*args, **kwargs) -> int:
    """
    Save a completed conversation turn (ownership-verified). Returns the new message id.

    Two requests finishing at the same moment can pick the same turn_index; the unique index
    rejects the second insert, which is simply retried with a fresh index.
    """
    last_exc: Exception | None = None
    for _ in range(4):
        try:
            return _insert_message_turn(*args, **kwargs)
        except PermissionError:
            raise
        except Exception as exc:
            msg = str(exc).lower()
            if "unique" not in msg and "duplicate" not in msg and "integrity" not in type(exc).__name__.lower():
                raise
            last_exc = exc
    raise last_exc  # type: ignore[misc]


def delete_conversation(session_id: str, user_id: str):
    """Delete a conversation and all its messages (ownership-verified, CASCADE on FK)."""
    init_chat_tables()
    _assert_owns_conversation(session_id, user_id)
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        ph = "?" if _is_sqlite() else "%s"
        cur.execute(f"DELETE FROM messages WHERE session_id = {ph}", (session_id,))
        cur.execute(f"DELETE FROM conversations WHERE session_id = {ph} AND user_id = {ph}", (session_id, user_id))
        conn.commit()
    except PermissionError:
        raise
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ── Google Drive Connection & Folder CRUD ─────────────────────────────────────

def upsert_user_drive_connection(
    application_user_id: str,
    google_account_email: str,
    encrypted_refresh_token: str,
    scopes: str,
    status: str = "connected",
) -> None:
    """Insert or update a Google Drive OAuth connection for an authenticated application user."""
    import uuid
    init_chat_tables()
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        is_sqlite = _is_sqlite()
        ph = "?" if is_sqlite else "%s"
        now_fn = "datetime('now')" if is_sqlite else "NOW()"
        conn_id = f"gdrive_{uuid.uuid4().hex[:12]}"

        cur.execute(
            f"""
            INSERT INTO user_drive_connections (
                id, application_user_id, google_account_email, encrypted_refresh_token, scopes, status, connected_at, updated_at
            ) VALUES (
                {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {now_fn}, {now_fn}
            )
            ON CONFLICT (application_user_id) DO UPDATE SET
                google_account_email = EXCLUDED.google_account_email,
                encrypted_refresh_token = EXCLUDED.encrypted_refresh_token,
                scopes = EXCLUDED.scopes,
                status = EXCLUDED.status,
                updated_at = {now_fn}
            """,
            (conn_id, application_user_id, google_account_email, encrypted_refresh_token, scopes, status),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_user_drive_connection(application_user_id: str) -> dict | None:
    """Return the active Drive connection for an application user, or None."""
    init_chat_tables()
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        is_sqlite = _is_sqlite()
        ph = "?" if is_sqlite else "%s"
        cur.execute(
            f"""
            SELECT id, application_user_id, google_account_email, encrypted_refresh_token, scopes, connected_at, updated_at, status
            FROM user_drive_connections
            WHERE application_user_id = {ph} AND status = 'connected'
            LIMIT 1
            """,
            (application_user_id,),
        )
        row = cur.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def delete_user_drive_connection(application_user_id: str) -> bool:
    """Disconnect/remove a user's Drive OAuth connection."""
    init_chat_tables()
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        is_sqlite = _is_sqlite()
        ph = "?" if is_sqlite else "%s"
        cur.execute(
            f"DELETE FROM user_drive_connections WHERE application_user_id = {ph}",
            (application_user_id,),
        )
        conn.commit()
        return cur.rowcount > 0 if hasattr(cur, "rowcount") else True
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def upsert_user_drive_folder(
    application_user_id: str,
    folder_type: str,
    drive_folder_id: str,
    folder_name: str,
) -> None:
    """Record or update a resolved Google Drive folder ID for a user and folder type."""
    import uuid
    init_chat_tables()
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        is_sqlite = _is_sqlite()
        ph = "?" if is_sqlite else "%s"
        now_fn = "datetime('now')" if is_sqlite else "NOW()"
        folder_record_id = f"fld_{uuid.uuid4().hex[:12]}"

        cur.execute(
            f"""
            INSERT INTO user_drive_folders (
                id, application_user_id, folder_type, drive_folder_id, folder_name, created_at
            ) VALUES (
                {ph}, {ph}, {ph}, {ph}, {ph}, {now_fn}
            )
            ON CONFLICT (application_user_id, folder_type) DO UPDATE SET
                drive_folder_id = EXCLUDED.drive_folder_id,
                folder_name = EXCLUDED.folder_name,
                created_at = {now_fn}
            """,
            (folder_record_id, application_user_id, folder_type, drive_folder_id, folder_name),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_user_drive_folders(application_user_id: str) -> dict[str, dict]:
    """Return all cached folder metadata records for an application user, keyed by folder_type."""
    init_chat_tables()
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        is_sqlite = _is_sqlite()
        ph = "?" if is_sqlite else "%s"
        cur.execute(
            f"""
            SELECT id, application_user_id, folder_type, drive_folder_id, folder_name, created_at
            FROM user_drive_folders
            WHERE application_user_id = {ph}
            """,
            (application_user_id,),
        )
        rows = cur.fetchall()
        return {r["folder_type"]: dict(r) for r in rows}
    finally:
        conn.close()


def get_user_drive_folder(application_user_id: str, folder_type: str) -> dict | None:
    """Return specific cached folder metadata for an application user and folder_type."""
    init_chat_tables()
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        is_sqlite = _is_sqlite()
        ph = "?" if is_sqlite else "%s"
        cur.execute(
            f"""
            SELECT id, application_user_id, folder_type, drive_folder_id, folder_name, created_at
            FROM user_drive_folders
            WHERE application_user_id = {ph} AND folder_type = {ph}
            LIMIT 1
            """,
            (application_user_id, folder_type),
        )
        row = cur.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()

