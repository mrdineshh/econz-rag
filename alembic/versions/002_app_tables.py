"""Application tables created at runtime by init_chat_tables(), now under migration control

Brings an Alembic-managed database in line with src/storage/chat_store.py:
  - conversations.user_id (+ index)            ownership of every conversation
  - template_registry / presentation_layouts / document_fields
  - user_drive_connections / user_drive_folders (+ indexes)

Every statement is idempotent (IF NOT EXISTS), so it is safe to run on a database that
init_chat_tables() has already populated.

Revision ID: 002_app_tables
Revises: 001_initial_schema
Create Date: 2026-10-15 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = '002_app_tables'
down_revision: Union[str, None] = '001_initial_schema'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("ALTER TABLE conversations ADD COLUMN IF NOT EXISTS user_id TEXT NOT NULL DEFAULT ''")
    op.execute("CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations(user_id)")

    op.execute("""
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
        )
    """)
    op.execute("""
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
        )
    """)
    op.execute("""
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
        )
    """)

    op.execute("""
        CREATE TABLE IF NOT EXISTS user_drive_connections (
            id                      TEXT PRIMARY KEY,
            application_user_id     TEXT NOT NULL UNIQUE,
            google_account_email    TEXT NOT NULL,
            encrypted_refresh_token TEXT NOT NULL,
            scopes                  TEXT NOT NULL,
            connected_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            status                  TEXT NOT NULL DEFAULT 'connected'
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS idx_drive_conn_user ON user_drive_connections(application_user_id)")
    op.execute("""
        CREATE TABLE IF NOT EXISTS user_drive_folders (
            id                  TEXT PRIMARY KEY,
            application_user_id TEXT NOT NULL,
            folder_type         TEXT NOT NULL,
            drive_folder_id     TEXT NOT NULL,
            folder_name         TEXT NOT NULL,
            created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE(application_user_id, folder_type)
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS idx_drive_folders_user ON user_drive_folders(application_user_id)")

    # One row per (session, turn). Databases created by 001 already have uq_session_turn; ones
    # created by init_chat_tables() did not. This only adds the guard where it is missing.
    op.execute("""
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_constraint WHERE conname = 'uq_session_turn'
            ) THEN
                CREATE UNIQUE INDEX IF NOT EXISTS uq_messages_session_turn
                    ON messages(session_id, turn_index);
            END IF;
        END $$;
    """)


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS uq_messages_session_turn")
    op.execute("DROP TABLE IF EXISTS user_drive_folders")
    op.execute("DROP TABLE IF EXISTS user_drive_connections")
    op.execute("DROP TABLE IF EXISTS document_fields")
    op.execute("DROP TABLE IF EXISTS presentation_layouts")
    op.execute("DROP TABLE IF EXISTS template_registry")
    op.execute("DROP INDEX IF EXISTS idx_conversations_user")
    op.execute("ALTER TABLE conversations DROP COLUMN IF EXISTS user_id")
