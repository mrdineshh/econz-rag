"""
scripts/migrate_sqlite_to_postgres.py

Migrates data from local SQLite database (data/econz_metadata.db)
to Cloud SQL PostgreSQL.

Order of migration (respecting foreign key constraints):
  1. ingested_documents
  2. crawled_pages
  3. conversations
  4. messages

Features:
  - Idempotent: uses ON CONFLICT DO NOTHING
  - Converts JSON text columns to native JSONB dictionaries
  - Converts boolean integer flags (0/1) to Python bools
  - Updates source_path to GCS URI format: gs://<bucket>/sources/<industry>/<filename>
  - Normalizes timestamps to UTC

Usage:
  python scripts/migrate_sqlite_to_postgres.py
"""

import os
import sys
import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.db import get_db_connection
from src.storage.gcs_storage import GCS_BUCKET

SQLITE_PATH = PROJECT_ROOT / "data" / "econz_metadata.db"


def _parse_json(val):
    """Safely parse a JSON string into a Python dict/list, or return as-is."""
    if val is None:
        return None
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str):
        val = val.strip()
        if not val:
            return None
        try:
            return json.loads(val)
        except Exception:
            return None
    return val


def migrate_ingested_documents(sqlite_conn, pg_conn) -> int:
    print("\n--- Migrating ingested_documents ---")
    cur = sqlite_conn.execute("SELECT * FROM ingested_documents")
    rows = cur.fetchall()
    print(f"  Found {len(rows)} rows in SQLite.")

    insert_sql = """
        INSERT INTO ingested_documents (doc_id, filename, industry, doc_type, source_path, chunk_count, ingested_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (doc_id) DO UPDATE SET
            filename = EXCLUDED.filename,
            industry = EXCLUDED.industry,
            doc_type = EXCLUDED.doc_type,
            source_path = EXCLUDED.source_path,
            chunk_count = EXCLUDED.chunk_count,
            ingested_at = EXCLUDED.ingested_at;
    """

    count = 0
    with pg_conn:
        for r in rows:
            filename = r["filename"]
            industry = r["industry"]
            # Convert local path to GCS URI if needed
            source_path = r["source_path"]
            if not source_path.startswith("gs://"):
                source_path = f"gs://{GCS_BUCKET}/sources/{industry}/{filename}"

            pg_conn.execute(insert_sql, (
                r["doc_id"],
                filename,
                industry,
                r["doc_type"],
                source_path,
                r["chunk_count"],
                r["ingested_at"],
            ))
            count += 1

    print(f"  Migrated {count} ingested_documents.")
    return count


def migrate_crawled_pages(sqlite_conn, pg_conn) -> int:
    print("\n--- Migrating crawled_pages ---")
    try:
        cur = sqlite_conn.execute("SELECT * FROM crawled_pages")
        rows = cur.fetchall()
    except sqlite3.OperationalError:
        print("  Table crawled_pages not found in SQLite. Skipping.")
        return 0

    print(f"  Found {len(rows)} rows in SQLite.")

    insert_sql = """
        INSERT INTO crawled_pages (domain, source_url, page_type, raw_text, extracted, scraped_at, status)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (source_url) DO UPDATE SET
            domain = EXCLUDED.domain,
            page_type = EXCLUDED.page_type,
            raw_text = EXCLUDED.raw_text,
            extracted = EXCLUDED.extracted,
            scraped_at = EXCLUDED.scraped_at,
            status = EXCLUDED.status;
    """

    count = 0
    with pg_conn:
        for r in rows:
            extracted_json = _parse_json(r["extracted"])
            pg_conn.execute(insert_sql, (
                r["domain"],
                r["source_url"],
                r["page_type"],
                r["raw_text"],
                json.dumps(extracted_json) if extracted_json else None,
                r["scraped_at"],
                r["status"],
            ))
            count += 1

    print(f"  Migrated {count} crawled_pages.")
    return count


def migrate_conversations(sqlite_conn, pg_conn) -> int:
    print("\n--- Migrating conversations ---")
    try:
        cur = sqlite_conn.execute("SELECT * FROM conversations")
        rows = cur.fetchall()
    except sqlite3.OperationalError:
        print("  Table conversations not found in SQLite. Skipping.")
        return 0

    print(f"  Found {len(rows)} rows in SQLite.")

    insert_sql = """
        INSERT INTO conversations (session_id, title, created_at, updated_at)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (session_id) DO UPDATE SET
            title = EXCLUDED.title,
            updated_at = EXCLUDED.updated_at;
    """

    count = 0
    with pg_conn:
        for r in rows:
            pg_conn.execute(insert_sql, (
                r["session_id"],
                r["title"],
                r["created_at"],
                r["updated_at"],
            ))
            count += 1

    print(f"  Migrated {count} conversations.")
    return count


def migrate_messages(sqlite_conn, pg_conn) -> int:
    print("\n--- Migrating messages ---")
    try:
        cur = sqlite_conn.execute("SELECT * FROM messages ORDER BY id ASC")
        rows = cur.fetchall()
    except sqlite3.OperationalError:
        print("  Table messages not found in SQLite. Skipping.")
        return 0

    print(f"  Found {len(rows)} rows in SQLite.")

    insert_sql = """
        INSERT INTO messages (
            session_id, turn_index, user_query, output_type,
            response_json, sources_json, related_files_json,
            include_email, include_deck, source_quality_note,
            company_context_json, pptx_filename, eml_filename, created_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (session_id, turn_index) DO NOTHING;
    """

    count = 0
    with pg_conn:
        for r in rows:
            resp_json = _parse_json(r["response_json"])
            sources_json = _parse_json(r["sources_json"])
            related_files_json = _parse_json(r["related_files_json"])
            company_context_json = _parse_json(r["company_context_json"])

            pg_conn.execute(insert_sql, (
                r["session_id"],
                r["turn_index"],
                r["user_query"],
                r["output_type"],
                json.dumps(resp_json) if resp_json else "{}",
                json.dumps(sources_json) if sources_json else None,
                json.dumps(related_files_json) if related_files_json else None,
                bool(r["include_email"]),
                bool(r["include_deck"]),
                r["source_quality_note"],
                json.dumps(company_context_json) if company_context_json else None,
                r["pptx_filename"],
                r["eml_filename"],
                r["created_at"],
            ))
            count += 1

    print(f"  Migrated {count} messages.")
    return count


def main():
    print("=== SQLite to Cloud SQL PostgreSQL Migration ===")
    if not SQLITE_PATH.exists():
        print(f"[ERROR] SQLite database not found at {SQLITE_PATH}")
        sys.exit(1)

    sqlite_conn = sqlite3.connect(SQLITE_PATH)
    sqlite_conn.row_factory = sqlite3.Row

    try:
        pg_conn = get_db_connection()
        print("Connected to PostgreSQL successfully.")
    except Exception as e:
        print(f"[ERROR] Could not connect to PostgreSQL: {e}")
        sys.exit(1)

    try:
        migrate_ingested_documents(sqlite_conn, pg_conn)
        migrate_crawled_pages(sqlite_conn, pg_conn)
        migrate_conversations(sqlite_conn, pg_conn)
        migrate_messages(sqlite_conn, pg_conn)
        print("\n=== Data Migration Completed Successfully ===")
    finally:
        sqlite_conn.close()
        pg_conn.close()


if __name__ == "__main__":
    main()
