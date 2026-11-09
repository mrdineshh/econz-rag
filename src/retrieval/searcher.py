"""
src/retrieval/searcher.py

Queries the unified Qdrant collection with a pre-embedded
query vector and optional metadata filters.

Returns up to `top_k` scored chunk dicts, each with full payload
(text, source, industry, doc_type, scores) for downstream use.

Also exposes search_by_metadata() which uses Qdrant scroll (no vector)
to return ALL chunks matching a metadata filter — used for topic-cluster
retrieval in the fallback confidence pipeline.
"""

import os
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, ScrollRequest

PROJECT_ROOT    = Path(__file__).parent.parent.parent
QDRANT_PATH     = str(PROJECT_ROOT / "data" / "qdrant_db")
COLLECTION_NAME = os.environ.get("QDRANT_COLLECTION_NAME", "econz_chunks")


def _get_client() -> QdrantClient:
    qdrant_url = os.environ.get("QDRANT_URL")
    if qdrant_url:
        return QdrantClient(url=qdrant_url, timeout=30)
    from src.ingestion.qdrant_indexer import get_shared_qdrant_client
    return get_shared_qdrant_client()


def _build_filter(filters: dict | None) -> Filter | None:
    """
    Build a Qdrant Filter from a key=value dict.
    Supports any metadata field dynamically (industry, doc_type, chunk_type, tags, etc.).
    """
    if not filters:
        return None

    conditions = []
    for key, value in filters.items():
        if value is None or value == "":
            continue
        conditions.append(
            FieldCondition(key=key, match=MatchValue(value=value))
        )
    if not conditions:
        return None

    return Filter(must=conditions)


def is_boilerplate_chunk(text: str) -> bool:
    """Check if a chunk is purely the boilerplate validation/evidence disclaimer."""
    t_lower = text.lower()
    return (
        "validation and evidence requirement" in t_lower
        or "this document is a candidate solution concept" in t_lower
        or "this is a candidate solution concept" in t_lower
        or "distinguish candidate solution content from verified econz delivery evidence" in t_lower
    )


def search(
    query_vector: list[float],
    top_k: int = 20,
    filters: dict | None = None,
) -> list[dict]:
    """
    Perform semantic search against the unified Qdrant collection.

    Args:
        query_vector: 768-dim float vector from embed_query()
        top_k:        Number of results to return (default 20 for re-ranker input)
        filters:      Optional dict e.g. {"industry": "BFSI"} to pre-filter

    Returns:
        List of chunk dicts sorted by descending similarity score.
        Each dict has: chunk_id, doc_id, filename, industry, doc_type,
                       source_path, text, chunk_index, score
    """
    client = _get_client()
    qdrant_filter = _build_filter(filters)

    # Over-fetch so filtering boilerplate disclaimer chunks leaves plenty of content chunks
    fetch_limit = max(top_k * 5, 200)

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=qdrant_filter,
        limit=fetch_limit,
        with_payload=True,
    )
    client.close()

    results = []
    for hit in response.points:
        payload = hit.payload or {}
        chunk_text = payload.get("text") or payload.get("content") or ""
        if is_boilerplate_chunk(chunk_text):
            continue
        doc_id = payload.get("document_id") or payload.get("doc_id") or ""
        filename = payload.get("filename") or f"{doc_id}.md"
        results.append({
            "chunk_id":    payload.get("chunk_id") or str(hit.id),
            "doc_id":      doc_id,
            "filename":    filename,
            "industry":    payload.get("industry", "General"),
            "doc_type":    payload.get("doc_type", "use_case"),
            "source_path": payload.get("source_path") or payload.get("source_uri") or "",
            "text":        chunk_text,
            "chunk_index": payload.get("chunk_index", 0),
            "score":       round(hit.score, 4),
        })
        if len(results) >= top_k:
            break

    return results


def search_by_metadata(
    filters: dict,
    limit: int = 300,
) -> list[dict]:
    """
    Pull ALL chunks matching a metadata filter using Qdrant scroll (no vector scoring).
    Used for topic-cluster retrieval: we want completeness, not ranking.

    Args:
        filters:  Metadata filter dict e.g. {"industry": "BFSI"}.
        limit:    Maximum number of chunks to return.

    Returns:
        List of chunk dicts with the same payload shape as search(), but without
        a ``score`` field (these are not ranked by relevance).
    """
    qdrant_filter = _build_filter(filters)
    if not qdrant_filter:
        return []

    client = _get_client()
    results = []
    next_offset = None

    while True:
        response, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=qdrant_filter,
            limit=min(limit, 100),          # scroll in pages of ≤100
            offset=next_offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in response:
            payload = point.payload or {}
            chunk_text = payload.get("text") or payload.get("content") or ""
            doc_id = payload.get("document_id") or payload.get("doc_id") or ""
            filename = payload.get("filename") or f"{doc_id}.md"
            results.append({
                "chunk_id":    payload.get("chunk_id") or str(point.id),
                "doc_id":      doc_id,
                "filename":    filename,
                "industry":    payload.get("industry", "General"),
                "doc_type":    payload.get("doc_type", "use_case"),
                "source_path": payload.get("source_path") or payload.get("source_uri") or "",
                "text":        chunk_text,
                "chunk_index": payload.get("chunk_index", 0),
            })
        if next_offset is None or len(results) >= limit:
            break

    client.close()
    return results[:limit]

