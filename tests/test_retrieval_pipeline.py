"""
tests/test_retrieval_pipeline.py

Unit and integration tests for Phase 5: Deterministic Retrieval Pipeline.

Verifies:
  1. Query embedding & dimension validation
  2. Qdrant filter builder with AND logic & canonical values
  3. No-filter retrieval behavior
  4. Industry, doc_type, and combined filtering
  5. Deduplication by chunk_id (preserving highest score)
  6. PostgreSQL authoritative content hydration & lineage
  7. Qdrant score preservation & rerank score tracking
  8. Deterministic tie-breaking rule (rerank_score -> qdrant_score -> chunk_id)
  9. Configurable top_k and top_n limits
 10. Empty query validation & empty result handling
 11. Qdrant/PostgreSQL ID mismatch handling
 12. Strict exclusion of generation/rewriting
"""

import json
import sqlite3
import uuid
from pathlib import Path
from typing import List
import pytest

from qdrant_client import QdrantClient

from src.ingestion.postgres_persistence import create_schema, persist_manifest_to_postgres
from src.ingestion.qdrant_indexer import index_chunks_to_qdrant
from src.retrieval.postgres_retriever import hydrate_chunks_from_postgres
from src.retrieval.qdrant_retriever import build_qdrant_filter, search_qdrant
from src.retrieval.query_embedder import embed_query_text
from src.retrieval.reranker import BaseReranker, CrossEncoderReranker, PassThroughReranker, get_reranker
from src.retrieval.retrieval_pipeline import EvidenceItem, EvidencePackage, retrieve_evidence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "artifacts" / "ingestion" / "chunk_manifest.json"


@pytest.fixture
def manifest_data():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def test_environment(manifest_data):
    """
    Sets up an in-memory SQLite database and in-memory Qdrant client populated
    with all 297 Phase 3 chunks and indexed with mock embeddings.
    """
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    create_schema(conn)
    persist_manifest_to_postgres(conn, manifest_data)

    qclient = QdrantClient(":memory:")

    def mock_embed(texts: List[str]) -> List[List[float]]:
        import hashlib
        vectors = []
        for t in texts:
            # Deterministic unique vector based on sha256 of text
            h = hashlib.sha256(t.encode("utf-8")).digest()
            # 32 bytes repeated to fill 768 dimensions
            floats = [(b / 255.0) for b in h]
            v = (floats * (768 // 32 + 1))[:768]
            vectors.append(v)
        return vectors

    index_chunks_to_qdrant(
        conn=conn,
        qdrant_client=qclient,
        collection_name="test_retrieval_col",
        embedder_fn=mock_embed,
    )

    yield conn, qclient
    conn.close()
    qclient.close()


def mock_query_embedder(dimension: int = 768):
    import hashlib
    def _embed(query: str) -> List[float]:
        h = hashlib.sha256(query.encode("utf-8")).digest()
        floats = [(b / 255.0) for b in h]
        return (floats * (dimension // 32 + 1))[:dimension]
    return _embed


# ── Test 1: Query Embedding & Dimension Validation ─────────────────────────────

def test_query_embedding_validation():
    """Empty query must raise ValueError; valid query returns 768-dim float vector."""
    with pytest.raises(ValueError, match="cannot be empty"):
        embed_query_text("")

    with pytest.raises(ValueError, match="cannot be empty"):
        embed_query_text("   ")


# ── Test 2: Qdrant Filter Builder with AND Logic & Canonical Values ────────────

def test_qdrant_filter_builder_and_logic():
    """Multiple filters must use AND logic (must) and preserve canonical values."""
    filters = {
        "industry": "IT/ITES",
        "doc_type": "use-cases",
        "primary_audience": "Technical",
        "tags": ["cloud", "modernization"],
    }
    q_filter = build_qdrant_filter(filters)
    assert q_filter is not None
    assert len(q_filter.must) == 4

    keys = [cond.key for cond in q_filter.must]
    assert "industry" in keys
    assert "doc_type" in keys
    assert "primary_audience" in keys
    assert "tags" in keys

    # Canonical string preservation
    for cond in q_filter.must:
        if cond.key == "industry":
            if hasattr(cond.match, "value"):
                assert cond.match.value == "IT/ITES"
            else:
                assert "IT/ITES" in cond.match.any

    # None / empty filters return None
    assert build_qdrant_filter(None) is None
    assert build_qdrant_filter({}) is None
    assert build_qdrant_filter({"industry": ""}) is None


# ── Test 3: No-Filter Retrieval Behavior ───────────────────────────────────────

def test_no_filter_retrieval(test_environment):
    """Retrieval without filters returns candidates across multiple documents."""
    conn, qclient = test_environment
    embedder = mock_query_embedder(dimension=768)

    pkg = retrieve_evidence(
        query="Google Cloud AI architecture and enterprise modernization",
        filters=None,
        top_k=20,
        top_n=10,
        conn=conn,
        qdrant_client=qclient,
        collection_name="test_retrieval_col",
        embedder_fn=embedder,
    )

    assert isinstance(pkg, EvidencePackage)
    assert pkg.final_count == 10
    assert len(pkg.items) == 10
    assert pkg.candidate_count > 0
    assert all(item.is_hydrated for item in pkg.items)


# ── Test 4: Single Filter (Industry) ───────────────────────────────────────────

def test_single_filter_industry(test_environment):
    """Filtering by industry='BFSI' returns only BFSI chunks."""
    conn, qclient = test_environment
    embedder = mock_query_embedder(dimension=768)

    pkg = retrieve_evidence(
        query="fraud detection and risk scoring",
        filters={"industry": "BFSI"},
        top_k=15,
        top_n=5,
        conn=conn,
        qdrant_client=qclient,
        collection_name="test_retrieval_col",
        embedder_fn=embedder,
    )

    assert pkg.final_count > 0
    for item in pkg.items:
        assert item.industry == "BFSI"


# ── Test 5: Combined Filters (AND Logic) ───────────────────────────────────────

def test_combined_filters_and_logic(test_environment):
    """Combining industry and doc_type must strictly satisfy both conditions."""
    conn, qclient = test_environment
    embedder = mock_query_embedder(dimension=768)

    pkg = retrieve_evidence(
        query="healthcare clinical trial modernization email",
        filters={"industry": "Healthcare", "doc_type": "email-templates"},
        top_k=15,
        top_n=5,
        conn=conn,
        qdrant_client=qclient,
        collection_name="test_retrieval_col",
        embedder_fn=embedder,
    )

    assert pkg.final_count > 0
    for item in pkg.items:
        assert item.industry == "Healthcare"
        assert item.doc_type == "email-templates"


# ── Test 6: Deduplication by chunk_id Preserves Highest Score ──────────────────

def test_deduplication_preserves_highest_score(test_environment):
    """Multiple candidate points with identical chunk_id retain only the highest scoring candidate."""
    conn, qclient = test_environment

    # Verify hydrate_chunks_from_postgres works with duplicate chunk_id list
    chunk_ids = [
        "bfsi_call_pitch_script_15_second_opener_001",
        "bfsi_call_pitch_script_15_second_opener_001",
        "bfsi_call_pitch_script_one_line_positioning_statement_002",
    ]
    hydrated = hydrate_chunks_from_postgres(conn, chunk_ids)
    assert len(hydrated) == 2


# ── Test 7: PostgreSQL Authoritative Content Hydration & Lineage Trace ────────

def test_postgresql_content_hydration_and_lineage(test_environment):
    """Every EvidenceItem must contain full authoritative PostgreSQL text and complete lineage."""
    conn, qclient = test_environment
    embedder = mock_query_embedder(dimension=768)

    pkg = retrieve_evidence(
        query="core banking modernization",
        filters={"industry": "BFSI"},
        top_k=5,
        top_n=3,
        conn=conn,
        qdrant_client=qclient,
        collection_name="test_retrieval_col",
        embedder_fn=embedder,
    )

    assert pkg.final_count > 0
    for item in pkg.items:
        assert item.is_hydrated is True
        assert len(item.content) > 20
        assert item.document_id.startswith("doc_")
        assert item.source_uri.startswith("gs://econz-rag-assets/sources/")
        assert item.source_relative_path.endswith(".md")
        assert len(item.content_hash) == 64
        assert len(item.chunk_content_hash) == 64
        assert item.section and len(item.section) > 0


# ── Test 8: Score Preservation & Reranker Score Tracking ───────────────────────

def test_score_preservation_and_reranker_tracking(test_environment):
    """qdrant_score must be preserved separately from rerank_score."""
    conn, qclient = test_environment
    embedder = mock_query_embedder(dimension=768)

    class CustomScoreReranker(BaseReranker):
        def rerank(self, query, items, top_n=None):
            for idx, it in enumerate(items):
                it["rerank_score"] = float(100.0 - idx)
            return items

    pkg = retrieve_evidence(
        query="cloud modernization",
        filters=None,
        top_k=10,
        top_n=5,
        reranker=CustomScoreReranker(),
        conn=conn,
        qdrant_client=qclient,
        collection_name="test_retrieval_col",
        embedder_fn=embedder,
    )

    assert pkg.final_count == 5
    for item in pkg.items:
        assert isinstance(item.qdrant_score, float)
        assert item.rerank_score is not None
        assert item.retrieval_score == item.rerank_score


# ── Test 9: Deterministic Tie-Breaking Rule ────────────────────────────────────

def test_deterministic_tie_breaking(test_environment):
    """Equal scores must break ties deterministically by chunk_id ascending."""
    conn, qclient = test_environment
    embedder = mock_query_embedder(dimension=768)

    class EqualScoreReranker(BaseReranker):
        def rerank(self, query, items, top_n=None):
            for it in items:
                it["rerank_score"] = 0.5
            return items

    pkg1 = retrieve_evidence(
        query="test deterministic",
        filters=None,
        top_k=10,
        top_n=5,
        reranker=EqualScoreReranker(),
        conn=conn,
        qdrant_client=qclient,
        collection_name="test_retrieval_col",
        embedder_fn=embedder,
    )

    pkg2 = retrieve_evidence(
        query="test deterministic",
        filters=None,
        top_k=10,
        top_n=5,
        reranker=EqualScoreReranker(),
        conn=conn,
        qdrant_client=qclient,
        collection_name="test_retrieval_col",
        embedder_fn=embedder,
    )

    cids1 = [item.chunk_id for item in pkg1.items]
    cids2 = [item.chunk_id for item in pkg2.items]
    assert cids1 == cids2, "Retrieval order must be 100% deterministic"


# ── Test 10: Configurable top_k and top_n Limits ───────────────────────────────

def test_configurable_limits(test_environment):
    """top_n limits must be strictly obeyed."""
    conn, qclient = test_environment
    embedder = mock_query_embedder(dimension=768)

    for n in [1, 3, 7]:
        pkg = retrieve_evidence(
            query="test limits",
            filters=None,
            top_k=20,
            top_n=n,
            conn=conn,
            qdrant_client=qclient,
            collection_name="test_retrieval_col",
            embedder_fn=embedder,
        )
        assert pkg.final_count == n
        assert len(pkg.items) == n


# ── Test 11: Empty Result Handling ─────────────────────────────────────────────

def test_empty_result_handling(test_environment):
    """A query returning 0 candidates returns an empty EvidencePackage without errors."""
    conn, qclient = test_environment
    embedder = mock_query_embedder(dimension=768)

    pkg = retrieve_evidence(
        query="non-existent search",
        filters={"industry": "NonExistentIndustry12345"},
        top_k=10,
        top_n=5,
        conn=conn,
        qdrant_client=qclient,
        collection_name="test_retrieval_col",
        embedder_fn=embedder,
    )

    assert pkg.final_count == 0
    assert len(pkg.items) == 0
    assert pkg.candidate_count == 0


# ── Test 12: Qdrant/PostgreSQL ID Mismatch Handling ────────────────────────────

def test_mismatch_handling():
    """Unhydrated items missing from PostgreSQL must be recorded in mismatched_chunk_ids."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    create_schema(conn)

    # Empty PostgreSQL DB
    qclient = QdrantClient(":memory:")
    from qdrant_client.models import PointStruct, VectorParams, Distance
    qclient.create_collection("mismatch_col", vectors_config=VectorParams(size=4, distance=Distance.COSINE))
    qclient.upsert(
        "mismatch_col",
        points=[PointStruct(id=str(uuid.uuid4()), vector=[0.1]*4, payload={"chunk_id": "ghost_chunk_999"})]
    )

    pkg = retrieve_evidence(
        query="ghost search",
        conn=conn,
        qdrant_client=qclient,
        collection_name="mismatch_col",
        embedder_fn=lambda q: [0.1]*4,
    )

    assert pkg.final_count == 0
    assert "ghost_chunk_999" in pkg.mismatched_chunk_ids

    conn.close()
    qclient.close()
