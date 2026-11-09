"""
src/ingestion/crawler/store.py

Persists crawled pages to PostgreSQL (Cloud SQL).
Adds a `crawled_pages` table alongside the existing `ingested_documents` table.

Notes:
  - %s placeholders (pg8000 / psycopg2 style).
  - extracted column is native JSONB — store as json.dumps(), read back as dict.
  - ON CONFLICT(source_url) syntax is identical to SQLite.
"""

import json
from pathlib import Path
from src.utils.db import get_db_connection

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent


def ensure_crawled_pages_schema(conn):
    """Create crawled_pages table if it doesn't exist."""
    cur = conn.cursor()
    try:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS crawled_pages (
                id         SERIAL PRIMARY KEY,
                domain     TEXT NOT NULL,
                source_url TEXT NOT NULL UNIQUE,
                page_type  TEXT NOT NULL,
                raw_text   TEXT,
                extracted  JSONB,
                scraped_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                status     TEXT NOT NULL
            );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_crawled_domain ON crawled_pages(domain);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_crawled_status ON crawled_pages(status);")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    print("[store]    Table 'crawled_pages' ready.")


def save_page(conn, page_record: dict):
    """
    Upsert a crawled page record.
    page_record keys: domain, source_url, page_type, raw_text,
                      extracted (dict), scraped_at, status
    """
    cur = conn.cursor()
    try:
        extracted_json = json.dumps(page_record.get("extracted") or {})
        cur.execute("""
            INSERT INTO crawled_pages
                (domain, source_url, page_type, raw_text, extracted, scraped_at, status)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT(source_url) DO UPDATE SET
                page_type  = EXCLUDED.page_type,
                raw_text   = EXCLUDED.raw_text,
                extracted  = EXCLUDED.extracted,
                scraped_at = EXCLUDED.scraped_at,
                status     = EXCLUDED.status;
        """, (
            page_record["domain"],
            page_record["source_url"],
            page_record["page_type"],
            page_record.get("raw_text", ""),
            extracted_json,
            page_record["scraped_at"],
            page_record["status"],
        ))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    print(f"[store]    Saved: {page_record['source_url']} ({page_record['status']})")


def get_cached_page(conn, url: str) -> dict | None:
    """
    Return the stored record for a URL if previously crawled with status 'ok'.
    Returns None if not cached.
    JSONB `extracted` column is returned as a Python dict directly.
    """
    cur = conn.cursor()
    cur.execute(
        "SELECT domain, source_url, page_type, raw_text, extracted, scraped_at, status "
        "FROM crawled_pages WHERE source_url = %s AND status = 'ok' LIMIT 1;",
        (url,),
    )
    row = cur.fetchone()
    if not row:
        return None
    return {
        "domain":     row["domain"],
        "source_url": row["source_url"],
        "page_type":  row["page_type"],
        "raw_text":   row["raw_text"],
        "extracted":  row["extracted"] or {},   # already a dict from JSONB
        "scraped_at": str(row["scraped_at"]),
        "status":     row["status"],
    }


def get_all_pages_for_domain(conn, domain: str) -> list[dict]:
    """Retrieve all crawled page records for a domain."""
    cur = conn.cursor()
    cur.execute(
        "SELECT domain, source_url, page_type, raw_text, extracted, scraped_at, status "
        "FROM crawled_pages WHERE domain = %s ORDER BY id;",
        (domain,),
    )
    results = []
    for row in cur.fetchall():
        results.append({
            "domain":     row["domain"],
            "source_url": row["source_url"],
            "page_type":  row["page_type"],
            "raw_text":   row["raw_text"],
            "extracted":  row["extracted"] or {},
            "scraped_at": str(row["scraped_at"]),
            "status":     row["status"],
        })
    return results
