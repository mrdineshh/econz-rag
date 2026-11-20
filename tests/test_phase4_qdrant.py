"""
tests/test_phase4_qdrant.py

Unit and integration tests for Phase 4: Embeddings + Qdrant Semantic Index.

Verifies:
  1. Configurable embedding model and dimensions
  2. Vector dimension validation & NaN/Inf detection
  3. Deterministic UUIDv5 point IDs & canonical chunk_id in payload
  4. Lightweight payload structure (no full text duplication)
  5. Embedding model + dimension metadata stored in payload
  6. Dynamic PostgreSQL chunk count reading (no hardcoded count)
  7. Idempotent upserts (hash-based skipping of unchanged points)
  8. Point update on chunk_content_hash modification
  9. Stale Qdrant point detection without automatic deletion
 10. Transient error retry handling
 11. Count reconciliation between PostgreSQL and Qdrant
"""

import json
import math
import sqlite3
import uuid
from pathlib import Path
from typing import List
import pytest

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance

from src.ingestion.postgres_persistence import (
    create_schema,
    persist_manifest_to_postgres,
)
from src.ingestion.qdrant_indexer import (
    chunk_id_to_point_id,
    validate_vector,
    get_embedding_config,
    ensure_qdrant_collection,
    fetch_chunks_from_postgres,
    fetch_existing_qdrant_points,
    index_chunks_to_qdrant,
)
from src.ingestion.phase4_pipeline import format_phase4_report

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
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def populated_db(manifest_data):
    """Provides an in-memory SQLite database populated with Phase 3 records."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    create_schema(conn)
    persist_manifest_to_postgres(conn, manifest_data)
    yield conn
    conn.close()


@pytest.fixture
def in_memory_qdrant():
    """Provides a fresh in-memory Qdrant client."""
    client = QdrantClient(":memory:")
    yield client
    client.close()


def mock_embedder(dimension: int = 768):
    """Returns a deterministic mock embedding function for testing."""
    def _embed(texts: List[str]) -> List[List[float]]:
        vectors = []
        for text in texts:
            # Deterministic pseudo-random vector based on text length and content
            val = (len(text) % 100) / 100.0
            vector = [val] * dimension
            vectors.append(vector)
        return vectors
    return _embed


# ── Test 1: Configurable Embedding Model ───────────────────────────────────────

def test_configurable_embedding_model(monkeypatch):
    """Embedding model and dimensions must be configurable via environment variables."""
    monkeypatch.setenv("EMBEDDING_MODEL", "custom-model-v2")
    monkeypatch.setenv("EMBEDDING_DIMENSION", "512")
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "15")

    config = get_embedding_config()
    assert config["model"] == "custom-model-v2"
    assert config["dimension"] == 512
    assert config["batch_size"] == 15


# ── Test 2: Vector Validation (Dimensions & NaN/Inf) ───────────────────────────

def test_vector_validation():
    """validate_vector must reject wrong dimensions, non-floats, NaNs, and Infs."""
    # Valid vector
    valid, err = validate_vector([0.1, 0.2, 0.3], expected_dim=3)
    assert valid is True
    assert err is None

    # Dimension mismatch
    valid, err = validate_vector([0.1, 0.2], expected_dim=3)
    assert valid is False
    assert "dimension mismatch" in err.lower()

    # NaN detection
    valid, err = validate_vector([0.1, float("nan"), 0.3], expected_dim=3)
    assert valid is False
    assert "nan" in err.lower()

    # Inf detection
    valid, err = validate_vector([0.1, float("inf"), 0.3], expected_dim=3)
    assert valid is False
    assert "inf" in err.lower()

    # Non-numeric item
    valid, err = validate_vector([0.1, "bad_str", 0.3], expected_dim=3)
    assert valid is False
    assert "non-numeric" in err.lower()


# ── Test 3: Deterministic UUIDv5 Point ID & Canonical chunk_id ─────────────────

def test_deterministic_uuidv5_and_canonical_chunk_id():
    """chunk_id_to_point_id must produce stable UUIDv5 strings matching the chunk_id."""
    cid = "bfsi_call_pitch_script_15_second_opener_001"
    pid1 = chunk_id_to_point_id(cid)
    pid2 = chunk_id_to_point_id(cid)

    assert pid1 == pid2
    # Verify it is a valid UUID string
    parsed_uuid = uuid.UUID(pid1)
    assert str(parsed_uuid) == pid1

    # Different chunk_id must produce a different UUID
    cid_other = "bfsi_call_pitch_script_15_second_opener_002"
    assert chunk_id_to_point_id(cid_other) != pid1


# ── Test 4: Dynamic PostgreSQL Chunk Count Reading ─────────────────────────────

def test_dynamic_postgres_chunk_reading(populated_db):
    """Chunks must be fetched dynamically from PostgreSQL without hardcoding counts."""
    chunks = fetch_chunks_from_postgres(populated_db)
    # The populated DB has all Phase 3 chunks
    assert len(chunks) == N_CHUNKS

    # Verify fields are correctly populated
    first_chunk = chunks[0]
    required_keys = {
        "chunk_id", "document_id", "section_id", "industry", "doc_type",
        "chunk_type", "chunk_index", "document_title", "section_heading_original",
        "section", "primary_audience", "tags", "source_uri", "source_relative_path",
        "content_hash", "chunk_content_hash", "content"
    }
    assert required_keys.issubset(first_chunk.keys())


# ── Test 5: End-to-End Indexing & Reconciliation ───────────────────────────────

def test_end_to_end_indexing(populated_db, in_memory_qdrant):
    """Indexing must insert all PostgreSQL chunks into Qdrant with count reconciliation."""
    embedder = mock_embedder(dimension=768)

    result = index_chunks_to_qdrant(
        conn=populated_db,
        qdrant_client=in_memory_qdrant,
        collection_name="test_econz_chunks",
        embedder_fn=embedder,
    )

    assert result["status"] == "SUCCESS"
    assert result["validation_passed"] is True
    assert result["postgresql_chunks_total"] == N_CHUNKS
    assert result["points_inserted"] == N_CHUNKS
    assert result["points_updated"] == 0
    assert result["points_skipped"] == 0
    assert result["qdrant_points_final"] == N_CHUNKS
    assert result["stale_points_count"] == 0


# ── Test 6: Lightweight Payload Structure (No Full Text Duplication) ───────────

def test_lightweight_payload_structure(populated_db, in_memory_qdrant):
    """Qdrant payloads must contain lightweight metadata and model info, NOT full content."""
    embedder = mock_embedder(dimension=768)

    index_chunks_to_qdrant(
        conn=populated_db,
        qdrant_client=in_memory_qdrant,
        collection_name="test_payload_collection",
        embedder_fn=embedder,
    )

    records, _ = in_memory_qdrant.scroll(
        collection_name="test_payload_collection",
        limit=5,
        with_payload=True,
    )
    assert len(records) > 0

    for rec in records:
        payload = rec.payload
        # Full text content must NOT be duplicated in payload
        assert "content" not in payload, "Full text 'content' should not be in Qdrant payload"
        assert "text" not in payload

        # Required metadata fields
        assert "chunk_id" in payload  # Canonical identifier
        assert "document_id" in payload
        assert "industry" in payload
        assert "doc_type" in payload
        assert "chunk_content_hash" in payload
        assert "content_hash" in payload

        # Model and dimension metadata
        assert payload.get("embedding_model") is not None
        assert payload.get("embedding_dim") == 768
        assert payload.get("embedding_version") is not None


# ── Test 7: Idempotent Re-Run & Hash-Based Skipping ────────────────────────────

def test_idempotent_indexing(populated_db, in_memory_qdrant):
    """Re-running indexing on unchanged database must skip all chunks and produce 0 duplicates."""
    embedder = mock_embedder(dimension=768)

    # First run: inserts N_CHUNKS
    res1 = index_chunks_to_qdrant(
        conn=populated_db,
        qdrant_client=in_memory_qdrant,
        collection_name="test_idempotent_col",
        embedder_fn=embedder,
    )
    assert res1["points_inserted"] == N_CHUNKS

    # Second run: skips N_CHUNKS
    res2 = index_chunks_to_qdrant(
        conn=populated_db,
        qdrant_client=in_memory_qdrant,
        collection_name="test_idempotent_col",
        embedder_fn=embedder,
    )
    assert res2["status"] == "SUCCESS"
    assert res2["points_inserted"] == 0
    assert res2["points_updated"] == 0
    assert res2["points_skipped"] == N_CHUNKS
    assert res2["qdrant_points_final"] == N_CHUNKS


# ── Test 8: Point Update on Content Hash Modification ─────────────────────────

def test_point_update_on_hash_change(populated_db, in_memory_qdrant):
    """Modifying chunk_content_hash in PostgreSQL triggers an update for that point in Qdrant."""
    embedder = mock_embedder(dimension=768)

    index_chunks_to_qdrant(
        conn=populated_db,
        qdrant_client=in_memory_qdrant,
        collection_name="test_update_col",
        embedder_fn=embedder,
    )

    # Update one chunk's content hash in PostgreSQL
    cur = populated_db.cursor()
    cur.execute("SELECT chunk_id FROM chunks LIMIT 1;")
    target_cid = cur.fetchone()[0]
    cur.execute(
        "UPDATE chunks SET chunk_content_hash = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa' WHERE chunk_id = ?;",
        (target_cid,),
    )
    populated_db.commit()
    cur.close()

    # Re-run indexing
    res = index_chunks_to_qdrant(
        conn=populated_db,
        qdrant_client=in_memory_qdrant,
        collection_name="test_update_col",
        embedder_fn=embedder,
    )
    assert res["status"] == "SUCCESS"
    assert res["points_updated"] == 1
    assert res["points_skipped"] == N_CHUNKS - 1
    assert res["points_inserted"] == 0
    assert res["qdrant_points_final"] == N_CHUNKS


# ── Test 9: Stale Point Detection Without Automatic Deletion ───────────────────

def test_stale_point_detection(populated_db, in_memory_qdrant):
    """Points in Qdrant whose chunk_id is not in PostgreSQL must be detected and reported without deleting them."""
    embedder = mock_embedder(dimension=768)

    index_chunks_to_qdrant(
        conn=populated_db,
        qdrant_client=in_memory_qdrant,
        collection_name="test_stale_col",
        embedder_fn=embedder,
    )

    # Manually insert an orphaned point into Qdrant
    stale_pid = str(uuid.uuid4())
    stale_cid = "orphaned_chunk_not_in_postgres_999"
    in_memory_qdrant.upsert(
        collection_name="test_stale_col",
        points=[
            PointStruct(
                id=stale_pid,
                vector=[0.5] * 768,
                payload={"chunk_id": stale_cid, "industry": "Test"},
            )
        ],
    )

    # Delete that chunk from PostgreSQL so it becomes truly stale
    # (it never was in PostgreSQL, so it is stale)
    res = index_chunks_to_qdrant(
        conn=populated_db,
        qdrant_client=in_memory_qdrant,
        collection_name="test_stale_col",
        embedder_fn=embedder,
    )

    assert res["stale_points_count"] == 1
    assert res["stale_points"][0]["chunk_id"] == stale_cid

    # Verify point was NOT deleted automatically
    pts = in_memory_qdrant.retrieve(collection_name="test_stale_col", ids=[stale_pid])
    assert len(pts) == 1, "Stale point should NOT be deleted automatically"


def test_an_index_that_also_holds_unmanaged_points_still_reconciles(populated_db, in_memory_qdrant):
    """
    The production index holds 1,214 older PDF-derived points next to the pipeline's own chunks. They are not in PostgreSQL, so they are
    reported as stale and left alone, and they must NOT make an otherwise complete indexing fail the count reconciliation
    (a live run failed with "PostgreSQL has 321 chunks, Qdrant has 1535 points" for exactly this reason).
    """
    embedder = mock_embedder(dimension=768)
    in_memory_qdrant.create_collection("test_legacy_col", vectors_config=VectorParams(size=768, distance=Distance.COSINE))
    legacy_ids = [str(uuid.uuid4()) for _ in range(7)]
    in_memory_qdrant.upsert(
        collection_name="test_legacy_col",
        points=[PointStruct(id=pid, vector=[0.1] * 768, payload={"chunk_id": f"FIN-00{i}_pdf_chunk", "embedding_version": "reindex_v1"})
                for i, pid in enumerate(legacy_ids)],
    )

    res = index_chunks_to_qdrant(conn=populated_db, qdrant_client=in_memory_qdrant, collection_name="test_legacy_col", embedder_fn=embedder)

    assert res["status"] == "SUCCESS" and res["validation_passed"] is True and res["validation_errors"] == []
    assert res["points_inserted"] == N_CHUNKS and res["stale_points_count"] == 7
    assert res["qdrant_points_final"] == N_CHUNKS + 7 and res["qdrant_points_managed"] == N_CHUNKS
    assert len(in_memory_qdrant.retrieve(collection_name="test_legacy_col", ids=legacy_ids)) == 7      # not one of them was touched

    again = index_chunks_to_qdrant(conn=populated_db, qdrant_client=in_memory_qdrant, collection_name="test_legacy_col", embedder_fn=embedder)
    assert again["status"] == "SUCCESS" and again["points_skipped"] == N_CHUNKS and again["points_inserted"] == 0


def test_a_chunk_that_is_really_missing_from_the_index_is_still_caught(populated_db, in_memory_qdrant, monkeypatch):
    """Leaving the unmanaged points out of the comparison must not hide a real problem: a PostgreSQL chunk with no point still fails."""
    embedder = mock_embedder(dimension=768)
    in_memory_qdrant.create_collection("test_missing_col", vectors_config=VectorParams(size=768, distance=Distance.COSINE))
    in_memory_qdrant.upsert(collection_name="test_missing_col",
                            points=[PointStruct(id=str(uuid.uuid4()), vector=[0.1] * 768, payload={"chunk_id": "legacy_1"})])
    real_upsert = in_memory_qdrant.upsert

    def lossy_upsert(collection_name, points, **kw):         # the index silently drops the last point of each batch
        return real_upsert(collection_name=collection_name, points=points[:-1], **kw)
    monkeypatch.setattr(in_memory_qdrant, "upsert", lossy_upsert)

    res = index_chunks_to_qdrant(conn=populated_db, qdrant_client=in_memory_qdrant, collection_name="test_missing_col", embedder_fn=embedder)

    assert res["status"] == "RECONCILIATION_FAILED" and res["validation_passed"] is False
    assert "Reconciliation mismatch" in res["validation_errors"][0] and "left as they are" in res["validation_errors"][0]


# ── Test 10: Error & Retry Handling on Embedding Failure ───────────────────────

def test_retry_handling_on_failure(populated_db, in_memory_qdrant):
    """Transient errors must be retried; persistent errors must fail gracefully and report errors."""
    call_count = {"attempts": 0}

    def failing_embedder(texts: List[str]) -> List[List[float]]:
        call_count["attempts"] += 1
        raise ConnectionError("Simulated API rate limit error")

    res = index_chunks_to_qdrant(
        conn=populated_db,
        qdrant_client=in_memory_qdrant,
        collection_name="test_fail_col",
        embedder_fn=failing_embedder,
    )

    assert res["status"] == "FAILED"
    assert res["validation_passed"] is False
    assert res["points_failed"] > 0
    assert any("simulated api" in err.lower() for err in res["validation_errors"])
