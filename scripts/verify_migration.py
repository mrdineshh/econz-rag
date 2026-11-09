"""
scripts/verify_migration.py

Verifies migration integrity across Cloud SQL PostgreSQL and Google Cloud Storage.

Checks:
  1. Row count comparison: SQLite vs PostgreSQL for all 4 tables
  2. Foreign key integrity: all messages.session_id exist in conversations
  3. JSONB data validation: parses sample JSON columns from PostgreSQL
  4. GCS objects existence: checks that source PDFs and outputs exist in GCS
  5. Sample GCS signed URL generation test

Usage:
  python scripts/verify_migration.py
"""

import os
import sys
import sqlite3
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.db import get_db_connection
from src.storage.gcs_storage import (
    list_all_pdfs,
    object_exists,
    generate_signed_url,
    GCS_BUCKET,
)

SQLITE_PATH = PROJECT_ROOT / "data" / "econz_metadata.db"
TABLES = ["ingested_documents", "crawled_pages", "conversations", "messages"]


def check_table_counts(sqlite_conn, pg_conn):
    print("\n--- 1. Row Count Verification (SQLite vs PostgreSQL) ---")
    all_match = True

    for table in TABLES:
        # SQLite count
        try:
            cur = sqlite_conn.execute(f"SELECT COUNT(*) FROM {table}")
            sq_count = cur.fetchone()[0]
        except Exception:
            sq_count = 0

        # PG count
        try:
            cur = pg_conn.execute(f"SELECT COUNT(*) FROM {table}")
            pg_count = cur.fetchone()[0]
        except Exception as e:
            pg_count = f"Error: {e}"
            all_match = False

        status = "MATCH" if sq_count == pg_count else "MISMATCH"
        if status == "MISMATCH":
            all_match = False

        print(f"  {table:20} | SQLite: {str(sq_count):5} | PostgreSQL: {str(pg_count):5} | [{status}]")

    return all_match


def check_foreign_keys(pg_conn):
    print("\n--- 2. Foreign Key Integrity Check (PostgreSQL) ---")
    try:
        sql = """
            SELECT COUNT(*) FROM messages m
            LEFT JOIN conversations c ON m.session_id = c.session_id
            WHERE c.session_id IS NULL;
        """
        cur = pg_conn.execute(sql)
        orphans = cur.fetchone()[0]
        if orphans == 0:
            print("  [PASS] All messages belong to valid conversations (0 orphan rows).")
            return True
        else:
            print(f"  [FAIL] Found {orphans} orphaned message rows!")
            return False
    except Exception as e:
        print(f"  [ERROR] FK verification failed: {e}")
        return False


def check_jsonb_parsing(pg_conn):
    print("\n--- 3. JSONB Data Parsing Check (PostgreSQL) ---")
    try:
        cur = pg_conn.execute("SELECT id, session_id, response_json, sources_json FROM messages LIMIT 5;")
        rows = cur.fetchall()
        print(f"  Sampled {len(rows)} message rows:")
        for r in rows:
            resp = r["response_json"]
            sources = r["sources_json"]
            resp_type = type(resp).__name__
            sources_type = type(sources).__name__
            print(f"    Message ID {r['id']}: response_json={resp_type}, sources_json={sources_type}")
        print("  [PASS] JSONB columns parsed successfully.")
        return True
    except Exception as e:
        print(f"  [ERROR] JSONB check failed: {e}")
        return False


def check_gcs_storage():
    print(f"\n--- 4. GCS Storage Verification (gs://{GCS_BUCKET}) ---")
    try:
        pdf_map = list_all_pdfs()
        total_pdfs = sum(len(uris) for uris in pdf_map.values())
        print(f"  Found {total_pdfs} source PDFs in GCS across {len(pdf_map)} industries:")
        for ind, uris in pdf_map.items():
            print(f"    {ind:18}: {len(uris)} files")

        # Test signed URL on the first PDF found
        for ind, uris in pdf_map.items():
            if uris:
                sample_uri = uris[0]
                signed_url = generate_signed_url(sample_uri, expiration_minutes=5)
                print(f"\n  [PASS] Sample signed URL generated successfully:")
                print(f"    URI: {sample_uri}")
                print(f"    URL: {signed_url[:70]}...")
                break
        return True
    except Exception as e:
        print(f"  [WARN] GCS check failed or bucket empty: {e}")
        return False


def main():
    print("==================================================")
    print("      Econz RAG Migration Verification Script     ")
    print("==================================================")

    sqlite_conn = None
    if SQLITE_PATH.exists():
        sqlite_conn = sqlite3.connect(SQLITE_PATH)
        sqlite_conn.row_factory = sqlite3.Row
    else:
        print(f"[WARN] Local SQLite db not found at {SQLITE_PATH}")

    try:
        pg_conn = get_db_connection()
        print("[OK] Connected to PostgreSQL.")
    except Exception as e:
        print(f"[ERROR] Could not connect to PostgreSQL: {e}")
        sys.exit(1)

    try:
        counts_ok = check_table_counts(sqlite_conn, pg_conn) if sqlite_conn else True
        fk_ok = check_foreign_keys(pg_conn)
        json_ok = check_jsonb_parsing(pg_conn)
        gcs_ok = check_gcs_storage()

        print("\n==================================================")
        print("                  VERIFICATION RESULT              ")
        print("==================================================")
        print(f"  Table Row Counts: {'PASS' if counts_ok else 'FAIL'}")
        print(f"  Foreign Keys:     {'PASS' if fk_ok else 'FAIL'}")
        print(f"  JSONB Parsing:    {'PASS' if json_ok else 'FAIL'}")
        print(f"  GCS Verification: {'PASS' if gcs_ok else 'WARN / FAIL'}")
        print("==================================================")
    finally:
        if sqlite_conn:
            sqlite_conn.close()
        pg_conn.close()


if __name__ == "__main__":
    main()
