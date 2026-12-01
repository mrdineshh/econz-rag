"""
src/ingestion/postgres_persistence.py

Phase 3: PostgreSQL Persistence Layer

Persists the validated Phase 2 chunk_manifest.json into PostgreSQL as the
structured source of truth.

Tables managed:
  1. documents           - Document-level metadata, source lineage, and content hashes.
  2. document_sections   - Structural hierarchy and section metadata.
  3. chunks              - Exact chunk content, chunk-level hashes, and complete lineage.
  4. ingestion_versions  - Audit log and execution metrics for every ingestion run.

Features:
  - Native PostgreSQL (JSONB, TIMESTAMPTZ, %s placeholders, ON CONFLICT upsert)
  - Automatic dialect adaptation for SQLite in test mode
  - Deterministic foreign key relationships: documents -> document_sections -> chunks
  - Complete source lineage on every chunk and document
  - Exact preservation of canonical terminology and content
  - Full transaction isolation with pre-commit validation and automatic rollback
  - Detailed metrics: inserted, updated, skipped, failed
"""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def slugify(text: str) -> str:
    """Generate a clean URL/identifier slug from a string."""
    if not text:
        return "root"
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_") or "section"


def _is_sqlite_conn(conn: Any) -> bool:
    """Check if the connection is a SQLite connection."""
    module_name = getattr(type(conn), "__module__", "").lower()
    class_name = getattr(type(conn), "__name__", "").lower()
    if "sqlite" in module_name or "sqlite" in class_name:
        return True
    if hasattr(conn, "_conn"):
        nested_mod = getattr(type(conn._conn), "__module__", "").lower()
        nested_cls = getattr(type(conn._conn), "__name__", "").lower()
        if "sqlite" in nested_mod or "sqlite" in nested_cls:
            return True
    return False


def _adapt_sql(sql: str, is_sqlite: bool) -> str:
    """
    Adapts SQL syntax for SQLite if needed (e.g. %s -> ? and JSONB casts).
    """
    if not is_sqlite:
        return sql
    # Replace ::jsonb casts
    sql = re.sub(r"::jsonb\b", "", sql, flags=re.IGNORECASE)
    # Replace NOW() with datetime('now')
    sql = re.sub(r"\bNOW\(\)", "datetime('now')", sql, flags=re.IGNORECASE)
    # Replace %s with ?
    sql = sql.replace("%s", "?")
    return sql


def _adapt_param(param: Any, is_sqlite: bool) -> Any:
    """Adapts parameter values (JSON encoding for dicts/lists)."""
    if isinstance(param, (dict, list)):
        return json.dumps(param)
    return param


def execute_query(conn: Any, sql: str, params: Optional[Tuple[Any, ...]] = None) -> Any:
    """
    Executes a query with dialect adaptation for SQLite vs PostgreSQL.
    """
    is_sqlite = _is_sqlite_conn(conn)
    adapted_sql = _adapt_sql(sql, is_sqlite)
    cur = conn.cursor()
    try:
        if params is not None:
            adapted_params = tuple(_adapt_param(p, is_sqlite) for p in params)
            cur.execute(adapted_sql, adapted_params)
        else:
            cur.execute(adapted_sql)
        return cur
    except Exception:
        cur.close()
        raise


# ── DDL Schema Definition ──────────────────────────────────────────────────────

DDL_POSTGRES = """
-- 1. documents table
CREATE TABLE IF NOT EXISTS documents (
    document_id           TEXT PRIMARY KEY,
    industry              TEXT NOT NULL,
    doc_type              TEXT NOT NULL,
    title                 TEXT NOT NULL,
    primary_audience      TEXT,
    tags                  JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_uri            TEXT NOT NULL,
    source_relative_path  TEXT NOT NULL,
    content_hash          TEXT NOT NULL,
    chunk_count           INTEGER NOT NULL DEFAULT 0,
    ingestion_phase       TEXT NOT NULL DEFAULT 'phase_3',
    ingested_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    manifest_generated_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_documents_industry ON documents(industry);
CREATE INDEX IF NOT EXISTS idx_documents_doc_type ON documents(doc_type);
CREATE INDEX IF NOT EXISTS idx_documents_content_hash ON documents(content_hash);

-- 2. document_sections table
CREATE TABLE IF NOT EXISTS document_sections (
    section_id               TEXT PRIMARY KEY,
    document_id              TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    section_heading_original TEXT NOT NULL,
    section                  TEXT NOT NULL,
    parent_section           TEXT,
    section_order            INTEGER,
    chunk_type               TEXT NOT NULL,
    source_start_line        INTEGER NOT NULL,
    source_end_line          INTEGER NOT NULL,
    metadata                 JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at               TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sections_document_id ON document_sections(document_id);
CREATE INDEX IF NOT EXISTS idx_sections_parent_section ON document_sections(parent_section);

-- 3. chunks table
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id                 TEXT PRIMARY KEY,
    document_id              TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    section_id               TEXT NOT NULL REFERENCES document_sections(section_id) ON DELETE CASCADE,
    industry                 TEXT NOT NULL,
    doc_type                 TEXT NOT NULL,
    chunk_type               TEXT NOT NULL,
    chunk_index              INTEGER NOT NULL,
    document_title           TEXT NOT NULL,
    section_heading_original TEXT NOT NULL,
    section                  TEXT NOT NULL,
    parent_section           TEXT,
    section_order            INTEGER,
    primary_audience         TEXT,
    tags                     JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_uri               TEXT NOT NULL,
    source_relative_path     TEXT NOT NULL,
    content_hash             TEXT NOT NULL,
    chunk_content_hash       TEXT NOT NULL,
    source_start_line        INTEGER NOT NULL,
    source_end_line          INTEGER NOT NULL,
    content                  TEXT NOT NULL,
    ingested_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_document_chunk_index UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_section_id ON chunks(section_id);
CREATE INDEX IF NOT EXISTS idx_chunks_chunk_content_hash ON chunks(chunk_content_hash);
CREATE INDEX IF NOT EXISTS idx_chunks_industry_doc_type ON chunks(industry, doc_type);

-- 4. ingestion_versions table
CREATE TABLE IF NOT EXISTS ingestion_versions (
    version_id              SERIAL PRIMARY KEY,
    phase                   TEXT NOT NULL,
    manifest_path           TEXT NOT NULL,
    manifest_generated_at   TIMESTAMPTZ,
    documents_total         INTEGER NOT NULL DEFAULT 0,
    documents_inserted      INTEGER NOT NULL DEFAULT 0,
    documents_updated       INTEGER NOT NULL DEFAULT 0,
    documents_skipped       INTEGER NOT NULL DEFAULT 0,
    documents_failed        INTEGER NOT NULL DEFAULT 0,
    sections_total          INTEGER NOT NULL DEFAULT 0,
    sections_inserted       INTEGER NOT NULL DEFAULT 0,
    sections_updated        INTEGER NOT NULL DEFAULT 0,
    sections_skipped        INTEGER NOT NULL DEFAULT 0,
    sections_failed         INTEGER NOT NULL DEFAULT 0,
    chunks_total            INTEGER NOT NULL DEFAULT 0,
    chunks_inserted         INTEGER NOT NULL DEFAULT 0,
    chunks_updated          INTEGER NOT NULL DEFAULT 0,
    chunks_skipped          INTEGER NOT NULL DEFAULT 0,
    chunks_failed           INTEGER NOT NULL DEFAULT 0,
    validation_passed       BOOLEAN NOT NULL DEFAULT FALSE,
    validation_errors       JSONB NOT NULL DEFAULT '[]'::jsonb,
    ingestion_status        TEXT NOT NULL DEFAULT 'PENDING',
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""

DDL_SQLITE = """
CREATE TABLE IF NOT EXISTS documents (
    document_id           TEXT PRIMARY KEY,
    industry              TEXT NOT NULL,
    doc_type              TEXT NOT NULL,
    title                 TEXT NOT NULL,
    primary_audience      TEXT,
    tags                  TEXT NOT NULL DEFAULT '[]',
    source_uri            TEXT NOT NULL,
    source_relative_path  TEXT NOT NULL,
    content_hash          TEXT NOT NULL,
    chunk_count           INTEGER NOT NULL DEFAULT 0,
    ingestion_phase       TEXT NOT NULL DEFAULT 'phase_3',
    ingested_at           TEXT NOT NULL DEFAULT (datetime('now')),
    manifest_generated_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_documents_industry ON documents(industry);
CREATE INDEX IF NOT EXISTS idx_documents_doc_type ON documents(doc_type);
CREATE INDEX IF NOT EXISTS idx_documents_content_hash ON documents(content_hash);

CREATE TABLE IF NOT EXISTS document_sections (
    section_id               TEXT PRIMARY KEY,
    document_id              TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    section_heading_original TEXT NOT NULL,
    section                  TEXT NOT NULL,
    parent_section           TEXT,
    section_order            INTEGER,
    chunk_type               TEXT NOT NULL,
    source_start_line        INTEGER NOT NULL,
    source_end_line          INTEGER NOT NULL,
    metadata                 TEXT NOT NULL DEFAULT '{}',
    created_at               TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_sections_document_id ON document_sections(document_id);
CREATE INDEX IF NOT EXISTS idx_sections_parent_section ON document_sections(parent_section);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id                 TEXT PRIMARY KEY,
    document_id              TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    section_id               TEXT NOT NULL REFERENCES document_sections(section_id) ON DELETE CASCADE,
    industry                 TEXT NOT NULL,
    doc_type                 TEXT NOT NULL,
    chunk_type               TEXT NOT NULL,
    chunk_index              INTEGER NOT NULL,
    document_title           TEXT NOT NULL,
    section_heading_original TEXT NOT NULL,
    section                  TEXT NOT NULL,
    parent_section           TEXT,
    section_order            INTEGER,
    primary_audience         TEXT,
    tags                     TEXT NOT NULL DEFAULT '[]',
    source_uri               TEXT NOT NULL,
    source_relative_path     TEXT NOT NULL,
    content_hash             TEXT NOT NULL,
    chunk_content_hash       TEXT NOT NULL,
    source_start_line        INTEGER NOT NULL,
    source_end_line          INTEGER NOT NULL,
    content                  TEXT NOT NULL,
    ingested_at              TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_section_id ON chunks(section_id);
CREATE INDEX IF NOT EXISTS idx_chunks_chunk_content_hash ON chunks(chunk_content_hash);
CREATE INDEX IF NOT EXISTS idx_chunks_industry_doc_type ON chunks(industry, doc_type);

CREATE TABLE IF NOT EXISTS ingestion_versions (
    version_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    phase                   TEXT NOT NULL,
    manifest_path           TEXT NOT NULL,
    manifest_generated_at   TEXT,
    documents_total         INTEGER NOT NULL DEFAULT 0,
    documents_inserted      INTEGER NOT NULL DEFAULT 0,
    documents_updated       INTEGER NOT NULL DEFAULT 0,
    documents_skipped       INTEGER NOT NULL DEFAULT 0,
    documents_failed        INTEGER NOT NULL DEFAULT 0,
    sections_total          INTEGER NOT NULL DEFAULT 0,
    sections_inserted       INTEGER NOT NULL DEFAULT 0,
    sections_updated        INTEGER NOT NULL DEFAULT 0,
    sections_skipped        INTEGER NOT NULL DEFAULT 0,
    sections_failed         INTEGER NOT NULL DEFAULT 0,
    chunks_total            INTEGER NOT NULL DEFAULT 0,
    chunks_inserted         INTEGER NOT NULL DEFAULT 0,
    chunks_updated          INTEGER NOT NULL DEFAULT 0,
    chunks_skipped          INTEGER NOT NULL DEFAULT 0,
    chunks_failed           INTEGER NOT NULL DEFAULT 0,
    validation_passed       INTEGER NOT NULL DEFAULT 0,
    validation_errors       TEXT NOT NULL DEFAULT '[]',
    ingestion_status        TEXT NOT NULL DEFAULT 'PENDING',
    created_at              TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def create_schema(conn: Any) -> None:
    """
    Creates the required tables and indexes idempotently.
    """
    is_sqlite = _is_sqlite_conn(conn)
    ddl = DDL_SQLITE if is_sqlite else DDL_POSTGRES
    cur = conn.cursor()
    try:
        if is_sqlite:
            # Foreign keys enabled in SQLite
            cur.execute("PRAGMA foreign_keys = ON;")
            for statement in ddl.strip().split(";"):
                stmt = statement.strip()
                if stmt:
                    cur.execute(stmt)
        else:
            cur.execute(ddl)
        conn.commit()
    except Exception as e:
        conn.rollback()
        raise RuntimeError(f"Failed to create schema: {e}") from e
    finally:
        cur.close()


def drop_schema(conn: Any) -> None:
    """
    Drops Phase 3 tables (used in isolated test setups).
    """
    cur = conn.cursor()
    try:
        tables = ["chunks", "document_sections", "documents", "ingestion_versions"]
        for t in tables:
            cur.execute(f"DROP TABLE IF EXISTS {t} CASCADE;" if not _is_sqlite_conn(conn) else f"DROP TABLE IF EXISTS {t};")
        conn.commit()
    except Exception as e:
        conn.rollback()
        raise RuntimeError(f"Failed to drop schema: {e}") from e
    finally:
        cur.close()


# ── Manifest Transformation Helpers ───────────────────────────────────────────

def extract_documents_from_manifest(manifest_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extracts distinct document records from the chunk manifest.
    Calculates chunk count and preserves exact canonical metadata.
    """
    chunks = manifest_data.get("chunks", [])
    doc_map: Dict[str, Dict[str, Any]] = {}
    doc_chunk_counts: Dict[str, int] = {}

    for c in chunks:
        doc_id = c["document_id"]
        doc_chunk_counts[doc_id] = doc_chunk_counts.get(doc_id, 0) + 1
        if doc_id not in doc_map:
            doc_map[doc_id] = {
                "document_id": doc_id,
                "industry": c["industry"],
                "doc_type": c["doc_type"],
                "title": c["document_title"],
                "primary_audience": c.get("primary_audience"),
                "tags": c.get("tags", []),
                "source_uri": c["source_uri"],
                "source_relative_path": c["source_relative_path"],
                "content_hash": c["content_hash"],
                "ingestion_phase": "phase_3",
                "manifest_generated_at": manifest_data.get("generated_at"),
            }

    docs = []
    for doc_id, doc in doc_map.items():
        doc["chunk_count"] = doc_chunk_counts[doc_id]
        docs.append(doc)

    # Sort deterministically by source_relative_path
    docs.sort(key=lambda d: d["source_relative_path"])
    return docs


def extract_sections_from_manifest(manifest_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extracts distinct document section records from the chunk manifest.
    Generates deterministic section_id for each section.
    """
    chunks = manifest_data.get("chunks", [])
    sections = []

    for c in chunks:
        doc_id = c["document_id"]
        sec_slug = slugify(c["section"])
        section_id = f"{doc_id}__sec__{sec_slug}"
        section = {
            "section_id": section_id,
            "document_id": doc_id,
            "section_heading_original": c["section_heading_original"],
            "section": c["section"],
            "parent_section": c.get("parent_section"),
            "section_order": c.get("section_order") or c["chunk_index"],
            "chunk_type": c["chunk_type"],
            "source_start_line": c["source_start_line"],
            "source_end_line": c["source_end_line"],
            "metadata": {
                "industry": c["industry"],
                "doc_type": c["doc_type"],
            },
        }
        sections.append(section)

    # One record per section_id: a long section is split into several chunks, and a heading can repeat, but it is still one row.
    return list({s["section_id"]: s for s in sections}.values())


def extract_chunks_from_manifest(manifest_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extracts chunk records from the chunk manifest with section_id relationship.
    """
    chunks_raw = manifest_data.get("chunks", [])
    chunks = []

    for c in chunks_raw:
        doc_id = c["document_id"]
        sec_slug = slugify(c["section"])
        section_id = f"{doc_id}__sec__{sec_slug}"

        chunk = {
            "chunk_id": c["chunk_id"],
            "document_id": doc_id,
            "section_id": section_id,
            "industry": c["industry"],
            "doc_type": c["doc_type"],
            "chunk_type": c["chunk_type"],
            "chunk_index": c["chunk_index"],
            "document_title": c["document_title"],
            "section_heading_original": c["section_heading_original"],
            "section": c["section"],
            "parent_section": c.get("parent_section"),
            "section_order": c.get("section_order"),
            "primary_audience": c.get("primary_audience"),
            "tags": c.get("tags", []),
            "source_uri": c["source_uri"],
            "source_relative_path": c["source_relative_path"],
            "content_hash": c["content_hash"],
            "chunk_content_hash": c["chunk_content_hash"],
            "source_start_line": c["source_start_line"],
            "source_end_line": c["source_end_line"],
            "content": c["content"],
        }
        chunks.append(chunk)

    return chunks


# ── Replaced files ────────────────────────────────────────────────────────────

def _retire_replaced_chunks(cur: Any, docs: List[Dict[str, Any]], chunks: List[Dict[str, Any]], is_sqlite: bool) -> int:
    """
    A replaced file can add, rename or remove sections, so chunk ids and positions change. Rows are never deleted: a chunk that is no
    longer in its file gets a NEGATIVE chunk_index. That marks it retired (keyword search and the index builder skip it), frees its
    position for the new chunk, and keeps its text, so the live index (and a rollback) can still read it. A chunk that comes back, or
    only moved, gets its position again from the upsert that follows. Only documents in this manifest are touched.

    Returns how many chunks were newly retired. Runs inside the caller's transaction.
    """
    in_manifest = {c["chunk_id"]: c["chunk_index"] for c in chunks}
    doc_ids = {d["document_id"] for d in docs}
    cur.execute("SELECT chunk_id, document_id, chunk_index FROM chunks;")
    rows = [(row[0], row[1], row[2]) for row in cur.fetchall() if row[1] in doc_ids]

    lowest: Dict[str, int] = {}
    for _cid, doc_id, index in rows:
        lowest[doc_id] = min(lowest.get(doc_id, 0), index)

    update_sql = _adapt_sql("UPDATE chunks SET chunk_index = %s WHERE chunk_id = %s;", is_sqlite)
    retired = 0
    for cid, doc_id, index in sorted(rows):
        if index >= 0 and in_manifest.get(cid) != index:
            lowest[doc_id] -= 1
            cur.execute(update_sql, (lowest[doc_id], cid))
            retired += cid not in in_manifest
    return retired


# ── Persistence Engine with Transactional Safety ──────────────────────────────

def persist_manifest_to_postgres(
    conn: Any,
    manifest_data_or_path: Any,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Persists manifest data into PostgreSQL with transaction isolation and count validation.

    Args:
        conn: Database connection (PostgreSQL or SQLite).
        manifest_data_or_path: Path to chunk_manifest.json or loaded dictionary.
        dry_run: If True, executes without committing transaction.

    Returns:
        Dict summarizing results, operation counts, and validation status.
    """
    if isinstance(manifest_data_or_path, (str, Path)):
        manifest_path = str(manifest_data_or_path)
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest_data = json.load(f)
    else:
        manifest_path = "in-memory manifest"
        manifest_data = manifest_data_or_path

    # Ensure schema exists
    create_schema(conn)

    # Extract entities
    docs = extract_documents_from_manifest(manifest_data)
    sections = extract_sections_from_manifest(manifest_data)
    chunks = extract_chunks_from_manifest(manifest_data)

    expected_docs_count = len(docs)
    expected_sections_count = len(sections)
    expected_chunks_count = len(chunks)

    manifest_target_docs = manifest_data.get("documents_processed", expected_docs_count)
    manifest_target_chunks = manifest_data.get("chunks_generated", expected_chunks_count)

    is_sqlite = _is_sqlite_conn(conn)
    cur = conn.cursor()

    result = {
        "status": "PENDING",
        "phase": "phase_3",
        "manifest_path": manifest_path,
        "manifest_generated_at": manifest_data.get("generated_at"),
        "documents": {
            "total": expected_docs_count,
            "inserted": 0,
            "updated": 0,
            "skipped": 0,
            "failed": 0,
        },
        "sections": {
            "total": expected_sections_count,
            "inserted": 0,
            "updated": 0,
            "skipped": 0,
            "failed": 0,
        },
        "chunks": {
            "total": expected_chunks_count,
            "inserted": 0,
            "updated": 0,
            "skipped": 0,
            "failed": 0,
            "retired": 0,
        },
        "validation_passed": False,
        "validation_errors": [],
        "dry_run": dry_run,
    }

    try:
        # Pre-check manifest integrity against metadata
        if expected_docs_count != manifest_target_docs:
            result["validation_errors"].append(
                f"Manifest document count mismatch: extracted {expected_docs_count}, target {manifest_target_docs}"
            )
        if expected_chunks_count != manifest_target_chunks:
            result["validation_errors"].append(
                f"Manifest chunk count mismatch: extracted {expected_chunks_count}, target {manifest_target_chunks}"
            )

        if result["validation_errors"]:
            result["status"] = "ROLLED_BACK"
            result["validation_passed"] = False
            conn.rollback()
            return result

        # ── 1. Fetch Existing State for Idempotency Classification ───────────
        existing_docs = {}
        cur.execute("SELECT document_id, content_hash FROM documents;")
        for row in cur.fetchall():
            existing_docs[row[0]] = row[1]

        existing_sections = {}
        cur.execute("SELECT section_id, section_heading_original FROM document_sections;")
        for row in cur.fetchall():
            existing_sections[row[0]] = row[1]

        existing_chunks = {}
        cur.execute("SELECT chunk_id, chunk_content_hash FROM chunks;")
        for row in cur.fetchall():
            existing_chunks[row[0]] = row[1]

        # ── 2. Persist Documents ─────────────────────────────────────────────
        doc_upsert_sql = """
            INSERT INTO documents (
                document_id, industry, doc_type, title, primary_audience, tags,
                source_uri, source_relative_path, content_hash, chunk_count,
                ingestion_phase, ingested_at, manifest_generated_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW(), %s)
            ON CONFLICT (document_id) DO UPDATE SET
                industry = EXCLUDED.industry,
                doc_type = EXCLUDED.doc_type,
                title = EXCLUDED.title,
                primary_audience = EXCLUDED.primary_audience,
                tags = EXCLUDED.tags,
                source_uri = EXCLUDED.source_uri,
                source_relative_path = EXCLUDED.source_relative_path,
                content_hash = EXCLUDED.content_hash,
                chunk_count = EXCLUDED.chunk_count,
                ingestion_phase = EXCLUDED.ingestion_phase,
                ingested_at = EXCLUDED.ingested_at,
                manifest_generated_at = EXCLUDED.manifest_generated_at;
        """
        doc_upsert_sql_adapted = _adapt_sql(doc_upsert_sql, is_sqlite)

        for doc in docs:
            doc_id = doc["document_id"]
            if doc_id not in existing_docs:
                result["documents"]["inserted"] += 1
            elif existing_docs[doc_id] != doc["content_hash"]:
                result["documents"]["updated"] += 1
            else:
                result["documents"]["skipped"] += 1

            params = (
                doc["document_id"],
                doc["industry"],
                doc["doc_type"],
                doc["title"],
                doc["primary_audience"],
                _adapt_param(doc["tags"], is_sqlite),
                doc["source_uri"],
                doc["source_relative_path"],
                doc["content_hash"],
                doc["chunk_count"],
                doc["ingestion_phase"],
                doc["manifest_generated_at"],
            )
            cur.execute(doc_upsert_sql_adapted, params)

        # ── 3. Persist Document Sections ──────────────────────────────────────
        sec_upsert_sql = """
            INSERT INTO document_sections (
                section_id, document_id, section_heading_original, section,
                parent_section, section_order, chunk_type, source_start_line,
                source_end_line, metadata, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
            ON CONFLICT (section_id) DO UPDATE SET
                document_id = EXCLUDED.document_id,
                section_heading_original = EXCLUDED.section_heading_original,
                section = EXCLUDED.section,
                parent_section = EXCLUDED.parent_section,
                section_order = EXCLUDED.section_order,
                chunk_type = EXCLUDED.chunk_type,
                source_start_line = EXCLUDED.source_start_line,
                source_end_line = EXCLUDED.source_end_line,
                metadata = EXCLUDED.metadata;
        """
        sec_upsert_sql_adapted = _adapt_sql(sec_upsert_sql, is_sqlite)

        for sec in sections:
            sec_id = sec["section_id"]
            if sec_id not in existing_sections:
                result["sections"]["inserted"] += 1
            elif existing_sections[sec_id] != sec["section_heading_original"]:
                result["sections"]["updated"] += 1
            else:
                result["sections"]["skipped"] += 1

            params = (
                sec["section_id"],
                sec["document_id"],
                sec["section_heading_original"],
                sec["section"],
                sec["parent_section"],
                sec["section_order"],
                sec["chunk_type"],
                sec["source_start_line"],
                sec["source_end_line"],
                _adapt_param(sec["metadata"], is_sqlite),
            )
            cur.execute(sec_upsert_sql_adapted, params)

        # ── 4. Retire replaced chunks, then persist ────────────────────────────
        result["chunks"]["retired"] = _retire_replaced_chunks(cur, docs, chunks, is_sqlite)

        chunk_upsert_sql = """
            INSERT INTO chunks (
                chunk_id, document_id, section_id, industry, doc_type, chunk_type,
                chunk_index, document_title, section_heading_original, section,
                parent_section, section_order, primary_audience, tags,
                source_uri, source_relative_path, content_hash, chunk_content_hash,
                source_start_line, source_end_line, content, ingested_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
            ON CONFLICT (chunk_id) DO UPDATE SET
                document_id = EXCLUDED.document_id,
                section_id = EXCLUDED.section_id,
                industry = EXCLUDED.industry,
                doc_type = EXCLUDED.doc_type,
                chunk_type = EXCLUDED.chunk_type,
                chunk_index = EXCLUDED.chunk_index,
                document_title = EXCLUDED.document_title,
                section_heading_original = EXCLUDED.section_heading_original,
                section = EXCLUDED.section,
                parent_section = EXCLUDED.parent_section,
                section_order = EXCLUDED.section_order,
                primary_audience = EXCLUDED.primary_audience,
                tags = EXCLUDED.tags,
                source_uri = EXCLUDED.source_uri,
                source_relative_path = EXCLUDED.source_relative_path,
                content_hash = EXCLUDED.content_hash,
                chunk_content_hash = EXCLUDED.chunk_content_hash,
                source_start_line = EXCLUDED.source_start_line,
                source_end_line = EXCLUDED.source_end_line,
                content = EXCLUDED.content,
                ingested_at = EXCLUDED.ingested_at;
        """
        chunk_upsert_sql_adapted = _adapt_sql(chunk_upsert_sql, is_sqlite)

        for ch in chunks:
            ch_id = ch["chunk_id"]
            if ch_id not in existing_chunks:
                result["chunks"]["inserted"] += 1
            elif existing_chunks[ch_id] != ch["chunk_content_hash"]:
                result["chunks"]["updated"] += 1
            else:
                result["chunks"]["skipped"] += 1

            params = (
                ch["chunk_id"],
                ch["document_id"],
                ch["section_id"],
                ch["industry"],
                ch["doc_type"],
                ch["chunk_type"],
                ch["chunk_index"],
                ch["document_title"],
                ch["section_heading_original"],
                ch["section"],
                ch["parent_section"],
                ch["section_order"],
                ch["primary_audience"],
                _adapt_param(ch["tags"], is_sqlite),
                ch["source_uri"],
                ch["source_relative_path"],
                ch["content_hash"],
                ch["chunk_content_hash"],
                ch["source_start_line"],
                ch["source_end_line"],
                ch["content"],
            )
            cur.execute(chunk_upsert_sql_adapted, params)

        # ── 5. Pre-Commit Reconciliation Validation ───────────────────────────
        # Everything in the manifest must be in the database. Rows the manifest does not mention (a removed or skipped file, retired
        # chunks) are allowed: this pipeline never deletes, so comparing totals would block every later run.
        errors = []
        for label, sql, wanted in (
            ("document", "SELECT document_id FROM documents;", {d["document_id"] for d in docs}),
            ("section", "SELECT section_id FROM document_sections;", {s["section_id"] for s in sections}),
            ("chunk", "SELECT chunk_id FROM chunks WHERE chunk_index >= 0;", {c["chunk_id"] for c in chunks}),
        ):
            cur.execute(sql)
            missing = wanted - {row[0] for row in cur.fetchall()}
            if missing:
                errors.append(f"{len(missing)} {label}(s) missing from the database after writing, for example {sorted(missing)[0]}")

        if errors:
            result["status"] = "ROLLED_BACK"
            result["validation_passed"] = False
            result["validation_errors"] = errors
            conn.rollback()
            return result

        result["validation_passed"] = True

        # ── 6. Ingestion Versions Audit Log ───────────────────────────────────
        version_sql = """
            INSERT INTO ingestion_versions (
                phase, manifest_path, manifest_generated_at,
                documents_total, documents_inserted, documents_updated, documents_skipped, documents_failed,
                sections_total, sections_inserted, sections_updated, sections_skipped, sections_failed,
                chunks_total, chunks_inserted, chunks_updated, chunks_skipped, chunks_failed,
                validation_passed, validation_errors, ingestion_status, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW());
        """
        version_sql_adapted = _adapt_sql(version_sql, is_sqlite)
        version_params = (
            "phase_3",
            manifest_path,
            manifest_data.get("generated_at"),
            expected_docs_count,
            result["documents"]["inserted"],
            result["documents"]["updated"],
            result["documents"]["skipped"],
            result["documents"]["failed"],
            expected_sections_count,
            result["sections"]["inserted"],
            result["sections"]["updated"],
            result["sections"]["skipped"],
            result["sections"]["failed"],
            expected_chunks_count,
            result["chunks"]["inserted"],
            result["chunks"]["updated"],
            result["chunks"]["skipped"],
            result["chunks"]["failed"],
            1 if is_sqlite else True,
            _adapt_param([], is_sqlite),
            "DRY_RUN" if dry_run else "SUCCESS",
        )
        cur.execute(version_sql_adapted, version_params)

        if dry_run:
            conn.rollback()
            result["status"] = "DRY_RUN_PASSED"
        else:
            conn.commit()
            result["status"] = "SUCCESS"

        return result

    except Exception as e:
        conn.rollback()
        result["status"] = "FAILED"
        result["validation_passed"] = False
        result["validation_errors"].append(str(e))
        return result
    finally:
        cur.close()
