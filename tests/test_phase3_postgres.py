"""
tests/test_phase3_postgres.py

Unit and integration tests for Phase 3: PostgreSQL Persistence.

Verifies:
  1. Schema creation & idempotency
  2. N_DOCS-document extraction and persistence
  3. N_CHUNKS-chunk extraction, section generation, and count reconciliation
  4. Exact content preservation
  5. Canonical terminology & metadata preservation
  6. document -> section -> chunk relationships & foreign keys
  7. Duplicate prevention & unique constraints
  8. Idempotent re-run (skipped / unchanged classification)
  9. Safe re-ingestion on content hash change (update in-place)
 10. Transaction rollback on failure / count mismatch
 11. Complete source lineage on every chunk
 12. Ingestion versions audit trail
"""

import json
import sqlite3
from pathlib import Path
import pytest

from src.ingestion.postgres_persistence import (
    create_schema,
    drop_schema,
    extract_documents_from_manifest,
    extract_sections_from_manifest,
    extract_chunks_from_manifest,
    persist_manifest_to_postgres,
    slugify,
)
from src.ingestion.phase3_pipeline import run_phase3, format_phase3_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "artifacts" / "ingestion" / "chunk_manifest.json"

# Expected counts come from the manifest itself, so adding documents to the knowledge base does not
# break these tests (they used to hard-code the sizes of one particular ingestion run).
import json as _json
_manifest = _json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
_chunks = _manifest["chunks"] if isinstance(_manifest, dict) else _manifest
N_CHUNKS = len(_chunks)
N_DOCS = len({c["document_id"] for c in _chunks})


@pytest.fixture
def manifest_data():
    """Load the Phase 2 chunk manifest."""
    assert MANIFEST_PATH.exists(), f"Manifest not found: {MANIFEST_PATH}"
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def in_memory_db():
    """Provide a fresh in-memory SQLite database with foreign keys enabled."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    yield conn
    conn.close()


# ── Test 1: Schema Creation & Idempotency ──────────────────────────────────────

def test_schema_creation_and_idempotency(in_memory_db):
    """Schema creation must succeed on fresh database and when called repeatedly."""
    create_schema(in_memory_db)

    # Check tables exist
    cur = in_memory_db.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = {row[0] for row in cur.fetchall()}
    cur.close()

    expected_tables = {"documents", "document_sections", "chunks", "ingestion_versions"}
    assert expected_tables.issubset(tables), f"Missing tables: {expected_tables - tables}"

    # Calling create_schema a second time must be completely idempotent
    create_schema(in_memory_db)
    cur = in_memory_db.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables_after = {row[0] for row in cur.fetchall()}
    cur.close()
    assert expected_tables.issubset(tables_after)


# ── Test 2: N_DOCS-Document Extraction & Persistence ───────────────────────────────

def test_48_document_extraction(manifest_data):
    """Extracting documents from manifest must yield exactly N_DOCS unique documents with canonical metadata."""
    docs = extract_documents_from_manifest(manifest_data)
    assert len(docs) == N_DOCS, f"Expected N_DOCS documents, got {len(docs)}"

    doc_ids = {d["document_id"] for d in docs}
    assert len(doc_ids) == N_DOCS, "Duplicate document IDs found"

    # Verify canonical industries (8 distinct industries)
    industries = {d["industry"] for d in docs}
    expected_industries = {
        "BFSI", "Digital Native", "Healthcare", "IT/ITES",
        "Manufacturing", "NBFC", "Pharmaceuticals & Life Sciences", "Retail & E-commerce"
    }
    # the knowledge base may grow beyond these (e.g. a "Cross Industry" portfolio); none may disappear
    assert expected_industries <= industries, f"Missing industries: {expected_industries - industries}"

    # Verify canonical doc_types (6 distinct types)
    doc_types = {d["doc_type"] for d in docs}
    expected_doc_types = {
        "call-pitch-script", "company-overview", "email-templates",
        "one-pager", "technical-overview", "use-cases"
    }
    assert doc_types == expected_doc_types, f"Doc type mismatch: {doc_types ^ expected_doc_types}"


# ── Test 3: N_CHUNKS Chunk and Section Extraction ───────────────────────────────────

def test_297_chunks_and_sections_extraction(manifest_data):
    """Extracting chunks and sections must yield exactly N_CHUNKS chunks and N_CHUNKS sections."""
    sections = extract_sections_from_manifest(manifest_data)
    chunks = extract_chunks_from_manifest(manifest_data)

    assert len(sections) == N_CHUNKS, f"Expected N_CHUNKS sections, got {len(sections)}"
    assert len(chunks) == N_CHUNKS, f"Expected N_CHUNKS chunks, got {len(chunks)}"

    # Verify 1-to-1 matching of chunk_id and section_id relationships
    chunk_section_ids = {c["section_id"] for c in chunks}
    section_ids = {s["section_id"] for s in sections}
    assert chunk_section_ids == section_ids, "Mismatch between chunk section_ids and extracted section_ids"


# ── Test 4: End-to-End Ingestion & Reconciliation ──────────────────────────────

def test_end_to_end_ingestion(in_memory_db, manifest_data):
    """Persisting the manifest must insert N_DOCS docs, N_CHUNKS sections, N_CHUNKS chunks with 0 errors."""
    result = persist_manifest_to_postgres(in_memory_db, manifest_data)

    assert result["status"] == "SUCCESS"
    assert result["validation_passed"] is True
    assert len(result["validation_errors"]) == 0

    assert result["documents"]["inserted"] == N_DOCS
    assert result["sections"]["inserted"] == N_CHUNKS
    assert result["chunks"]["inserted"] == N_CHUNKS

    cur = in_memory_db.cursor()
    cur.execute("SELECT COUNT(*) FROM documents;")
    assert cur.fetchone()[0] == N_DOCS

    cur.execute("SELECT COUNT(*) FROM document_sections;")
    assert cur.fetchone()[0] == N_CHUNKS

    cur.execute("SELECT COUNT(*) FROM chunks;")
    assert cur.fetchone()[0] == N_CHUNKS
    cur.close()


# ── Test 5: Exact Content Preservation ─────────────────────────────────────────

def test_exact_content_preservation(in_memory_db, manifest_data):
    """Every chunk's persisted content must match the manifest character-for-character."""
    persist_manifest_to_postgres(in_memory_db, manifest_data)

    cur = in_memory_db.cursor()
    for chunk in manifest_data["chunks"]:
        cur.execute("SELECT content FROM chunks WHERE chunk_id = ?;", (chunk["chunk_id"],))
        row = cur.fetchone()
        assert row is not None, f"Chunk {chunk['chunk_id']} not found in database"
        db_content = row[0]
        assert db_content == chunk["content"], (
            f"Content mismatch for {chunk['chunk_id']}:\n"
            f"Manifest: {chunk['content'][:50]!r}\n"
            f"DB:       {db_content[:50]!r}"
        )
    cur.close()


# ── Test 6: Canonical Terminology & Metadata Preservation ──────────────────────

def test_metadata_and_canonical_terminology(in_memory_db, manifest_data):
    """Canonical fields (industry, doc_type, audience, tags) must be preserved exactly."""
    persist_manifest_to_postgres(in_memory_db, manifest_data)

    cur = in_memory_db.cursor()
    for chunk in manifest_data["chunks"]:
        cur.execute(
            "SELECT industry, doc_type, primary_audience, tags FROM chunks WHERE chunk_id = ?;",
            (chunk["chunk_id"],),
        )
        row = cur.fetchone()
        assert row is not None
        db_ind, db_doc_type, db_aud, db_tags_raw = row

        assert db_ind == chunk["industry"]
        assert db_doc_type == chunk["doc_type"]
        assert db_aud == chunk["primary_audience"]

        db_tags = json.loads(db_tags_raw) if isinstance(db_tags_raw, str) else db_tags_raw
        assert db_tags == chunk["tags"]
    cur.close()


# ── Test 7: Document -> Section -> Chunk Foreign Key Relationships ─────────────

def test_relational_hierarchy_and_foreign_keys(in_memory_db, manifest_data):
    """Foreign keys from chunks to documents and document_sections must be valid and enforced."""
    persist_manifest_to_postgres(in_memory_db, manifest_data)

    cur = in_memory_db.cursor()
    # Query joined hierarchy
    cur.execute("""
        SELECT c.chunk_id, c.document_id, c.section_id, s.section, d.title
        FROM chunks c
        JOIN document_sections s ON c.section_id = s.section_id
        JOIN documents d ON c.document_id = d.document_id;
    """)
    rows = cur.fetchall()
    assert len(rows) == N_CHUNKS, f"Expected N_CHUNKS joined rows, got {len(rows)}"

    # Test cascade delete
    cur.execute("DELETE FROM documents WHERE document_id = 'doc_bfsi_call_pitch_script';")
    in_memory_db.commit()

    cur.execute("SELECT COUNT(*) FROM chunks WHERE document_id = 'doc_bfsi_call_pitch_script';")
    assert cur.fetchone()[0] == 0, "Chunks were not cascade deleted"

    cur.execute("SELECT COUNT(*) FROM document_sections WHERE document_id = 'doc_bfsi_call_pitch_script';")
    assert cur.fetchone()[0] == 0, "Sections were not cascade deleted"
    cur.close()


# ── Test 8: Idempotent Re-Run & Duplicate Prevention ───────────────────────────

def test_idempotent_rerun(in_memory_db, manifest_data):
    """Running persistence a second time with the same manifest must produce 0 new rows and mark all as skipped."""
    res1 = persist_manifest_to_postgres(in_memory_db, manifest_data)
    assert res1["documents"]["inserted"] == N_DOCS
    assert res1["chunks"]["inserted"] == N_CHUNKS

    res2 = persist_manifest_to_postgres(in_memory_db, manifest_data)
    assert res2["status"] == "SUCCESS"
    assert res2["documents"]["inserted"] == 0
    assert res2["documents"]["skipped"] == N_DOCS
    assert res2["chunks"]["inserted"] == 0
    assert res2["chunks"]["skipped"] == N_CHUNKS

    cur = in_memory_db.cursor()
    cur.execute("SELECT COUNT(*) FROM documents;")
    assert cur.fetchone()[0] == N_DOCS
    cur.execute("SELECT COUNT(*) FROM chunks;")
    assert cur.fetchone()[0] == N_CHUNKS
    cur.close()


# ── Test 9: Safe Re-Ingestion on Content Hash Change ───────────────────────────

def test_safe_reingestion_on_hash_change(in_memory_db, manifest_data):
    """Modifying a chunk content hash updates the existing row in-place without creating duplicates."""
    persist_manifest_to_postgres(in_memory_db, manifest_data)

    # Modify one chunk's content and hash in the manifest copy
    modified_manifest = json.loads(json.dumps(manifest_data))
    target_chunk = modified_manifest["chunks"][0]
    target_chunk_id = target_chunk["chunk_id"]
    target_chunk["content"] = "UPDATED CONTENT FOR TESTING"
    target_chunk["chunk_content_hash"] = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"

    res = persist_manifest_to_postgres(in_memory_db, modified_manifest)
    assert res["status"] == "SUCCESS"
    assert res["chunks"]["updated"] == 1
    assert res["chunks"]["skipped"] == N_CHUNKS - 1
    assert res["chunks"]["inserted"] == 0

    cur = in_memory_db.cursor()
    cur.execute("SELECT COUNT(*) FROM chunks;")
    assert cur.fetchone()[0] == N_CHUNKS, "Total chunk count should still be N_CHUNKS"

    cur.execute("SELECT content, chunk_content_hash FROM chunks WHERE chunk_id = ?;", (target_chunk_id,))
    row = cur.fetchone()
    assert row[0] == "UPDATED CONTENT FOR TESTING"
    assert row[1] == "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
    cur.close()


# ── Test 10: Transaction Rollback on Count Mismatch & Failure ──────────────────

def test_transaction_rollback_on_count_mismatch():
    """Count mismatch against manifest target metadata must trigger rollback and leave 0 rows."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Tamper with chunk count: set target to 300 while having N_CHUNKS chunks
    tampered_manifest = json.loads(json.dumps(data))
    tampered_manifest["chunks_generated"] = 300

    res = persist_manifest_to_postgres(conn, tampered_manifest)
    assert res["status"] == "ROLLED_BACK"
    assert res["validation_passed"] is False
    assert any("chunk count mismatch" in err.lower() for err in res["validation_errors"])

    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM documents;")
    assert cur.fetchone()[0] == 0
    cur.execute("SELECT COUNT(*) FROM chunks;")
    assert cur.fetchone()[0] == 0
    cur.close()
    conn.close()


def test_transaction_rollback_on_constraint_violation():
    """A database constraint violation must rollback the entire transaction."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")

    bad_manifest = {
        "generated_at": "2026-09-22T00:00:00Z",
        "documents_processed": 1,
        "chunks_generated": 2,
        "chunks": [
            {
                "chunk_id": "test_chunk_1",
                "document_id": "doc_test",
                "industry": "BFSI",
                "doc_type": "use-cases",
                "chunk_type": "use_case",
                "document_title": "Test Doc",
                "section_heading_original": "Test Sec",
                "section": "Test Sec",
                "source_uri": "gs://bucket/test.md",
                "source_relative_path": "test.md",
                "content_hash": "hash1",
                "chunk_content_hash": "hash2",
                "chunk_index": 1,
                "source_start_line": 1,
                "source_end_line": 5,
                "content": "Test content",
            },
            {
                # Duplicate chunk_index=1 for same doc_test triggers UNIQUE (document_id, chunk_index)
                "chunk_id": "test_chunk_2",
                "document_id": "doc_test",
                "industry": "BFSI",
                "doc_type": "use-cases",
                "chunk_type": "use_case",
                "document_title": "Test Doc",
                "section_heading_original": "Test Sec 2",
                "section": "Test Sec 2",
                "source_uri": "gs://bucket/test.md",
                "source_relative_path": "test.md",
                "content_hash": "hash1",
                "chunk_content_hash": "hash3",
                "chunk_index": 1,
                "source_start_line": 6,
                "source_end_line": 10,
                "content": "Test content 2",
            }
        ]
    }

    res = persist_manifest_to_postgres(conn, bad_manifest)
    assert res["status"] == "FAILED"
    assert res["validation_passed"] is False

    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM documents;")
    assert cur.fetchone()[0] == 0
    cur.execute("SELECT COUNT(*) FROM chunks;")
    assert cur.fetchone()[0] == 0
    cur.close()
    conn.close()


# ── Test 11: Complete Source Lineage Fields ────────────────────────────────────

def test_source_lineage_fields_present_on_all_chunks(in_memory_db, manifest_data):
    """Every persisted chunk must have all required lineage fields populated."""
    persist_manifest_to_postgres(in_memory_db, manifest_data)

    cur = in_memory_db.cursor()
    cur.execute("""
        SELECT chunk_id, document_id, source_uri, source_relative_path, content_hash, chunk_content_hash,
               source_start_line, source_end_line
        FROM chunks;
    """)
    rows = cur.fetchall()
    assert len(rows) == N_CHUNKS

    for row in rows:
        ch_id, doc_id, uri, rel_path, doc_hash, ch_hash, start_l, end_l = row
        assert ch_id and len(ch_id) > 5
        assert doc_id and doc_id.startswith("doc_")
        assert uri and uri.startswith("gs://econz-rag-assets/sources/")
        assert rel_path and rel_path.endswith(".md")
        assert len(doc_hash) == 64  # SHA-256
        assert len(ch_hash) == 64   # SHA-256
        assert start_l > 0
        assert end_l >= start_l
    cur.close()


# ── Test 12: Ingestion Versions Audit Trail ────────────────────────────────────

def test_ingestion_versions_audit_trail(in_memory_db, manifest_data):
    """Every successful run must record an audit entry in ingestion_versions."""
    res = persist_manifest_to_postgres(in_memory_db, manifest_data)

    cur = in_memory_db.cursor()
    cur.execute("SELECT phase, documents_total, chunks_total, ingestion_status FROM ingestion_versions;")
    row = cur.fetchone()
    assert row is not None
    assert row[0] == "phase_3"
    assert row[1] == N_DOCS
    assert row[2] == N_CHUNKS
    assert row[3] == "SUCCESS"
    cur.close()
