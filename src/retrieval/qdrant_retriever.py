"""
src/retrieval/qdrant_retriever.py

Phase 5: Qdrant Candidate Retriever

Performs semantic vector search with structured boolean filters against the
Qdrant vector collection (default: `econz_chunks`).
"""

import os
from typing import Any, Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
)

from src.ingestion.qdrant_indexer import get_embedding_config, get_qdrant_client, get_shared_qdrant_client


INDUSTRY_SYNONYMS: Dict[str, List[str]] = {
    "AI & GenAI": ["AI & GenAI", "ai_genai", "ai", "genai"],
    "Gemini Enterprise": ["Gemini Enterprise", "gemini-enterprise", "gemini_enterprise"],
    "Human Resource Management Hrm": [
        "Human Resource Management Hrm",
        "Human Resource Management (HRM)",
        "human-resource-management-hrm",
        "HRM",
        "hrm",
    ],
    "Cloud": ["Cloud", "cloud"],
    "Google Workspace": ["Google Workspace", "google_workspace", "workspace"],
    "Fintech": ["Fintech", "fintech", "BFSI", "bfsi"],
    "Cross Industry": ["Cross Industry", "cross_industry"],
    "BFSI": ["BFSI", "bfsi", "fintech"],
    "Digital Native": ["Digital Native", "digital native", "digital_native"],
    "Healthcare": ["Healthcare", "healthcare"],
    "IT/ITES": ["IT/ITES", "it_ites", "it/ites", "it-ites"],
    "Manufacturing": ["Manufacturing", "manufacturing"],
    "NBFC": ["NBFC", "nbfc"],
    "Pharmaceuticals & Life Sciences": ["Pharmaceuticals & Life Sciences", "pharmaceuticals & life sciences", "pharma"],
    "Retail & E-commerce": ["Retail & E-commerce", "retail & e-commerce", "retail", "Retail"],
    "Retail": ["Retail & E-commerce", "retail & e-commerce", "retail", "Retail"],
}


def build_qdrant_filter(filters: Optional[Dict[str, Any]]) -> Optional[Filter]:
    """
    Builds a Qdrant Filter using strict AND logic across all provided filter keys.
    Canonical values (e.g. 'IT/ITES', 'Pharmaceuticals & Life Sciences', 'AI & GenAI')
    are expanded to match both canonical and database payload values.
    """
    if not filters:
        return None

    must_conditions: List[FieldCondition] = []

    for key, value in filters.items():
        if value is None or value == "":
            continue

        if key == "industry":
            synonyms: List[str] = []
            if isinstance(value, (list, tuple, set)):
                for v in value:
                    if v in INDUSTRY_SYNONYMS:
                        synonyms.extend(INDUSTRY_SYNONYMS[v])
                    else:
                        # Unknown industry (newly added via admin panel) — search both canonical and slug variants
                        from src.retrieval.industry_loader import auto_alias
                        synonyms.extend(auto_alias(str(v)))
            else:
                if value in INDUSTRY_SYNONYMS:
                    synonyms.extend(INDUSTRY_SYNONYMS[value])
                else:
                    # Unknown industry (newly added via admin panel) — search both canonical and slug variants
                    from src.retrieval.industry_loader import auto_alias
                    synonyms.extend(auto_alias(str(value)))
            # Unique while preserving order
            unique_synonyms = list(dict.fromkeys(synonyms))
            if len(unique_synonyms) == 1:
                must_conditions.append(
                    FieldCondition(key="industry", match=MatchValue(value=unique_synonyms[0]))
                )
            else:
                must_conditions.append(
                    FieldCondition(key="industry", match=MatchAny(any=unique_synonyms))
                )

        elif key in ("doc_type", "chunk_type", "primary_audience", "document_id"):
            if isinstance(value, (list, tuple, set)):
                must_conditions.append(
                    FieldCondition(key=key, match=MatchAny(any=list(value)))
                )
            else:
                must_conditions.append(
                    FieldCondition(key=key, match=MatchValue(value=str(value)))
                )

        elif key == "tags":
            if isinstance(value, (list, tuple, set)):
                must_conditions.append(
                    FieldCondition(key="tags", match=MatchAny(any=list(value)))
                )
            else:
                must_conditions.append(
                    FieldCondition(key="tags", match=MatchValue(value=str(value)))
                )

        else:
            # Flexible generic field match
            if isinstance(value, (list, tuple, set)):
                must_conditions.append(
                    FieldCondition(key=key, match=MatchAny(any=list(value)))
                )
            else:
                must_conditions.append(
                    FieldCondition(key=key, match=MatchValue(value=value))
                )

    if not must_conditions:
        return None

    return Filter(must=must_conditions)


def search_qdrant(
    query_vector: List[float],
    top_k: int = 20,
    filters: Optional[Dict[str, Any]] = None,
    collection_name: Optional[str] = None,
    client: Optional[QdrantClient] = None,
) -> List[Dict[str, Any]]:
    """
    Retrieves candidate points from Qdrant matching the query vector and optional filters.

    Args:
        query_vector: Dense query embedding vector.
        top_k: Number of candidates to retrieve.
        filters: Optional dictionary of metadata filters (combined via AND logic).
        collection_name: Target Qdrant collection (defaults to configured collection).
        client: QdrantClient instance (defaults to standard client).

    Returns:
        List of candidate dictionaries: [{"chunk_id", "point_id", "qdrant_score", "payload"}].
    """
    if not query_vector:
        raise ValueError("Query vector cannot be empty.")

    config = get_embedding_config()
    target_collection = collection_name or config["collection_name"]

    if client is None:
        client = get_shared_qdrant_client()

    qdrant_filter = build_qdrant_filter(filters)

    # Use query_points (modern Qdrant client API)
    response = client.query_points(
        collection_name=target_collection,
        query=query_vector,
        query_filter=qdrant_filter,
        limit=top_k,
        with_payload=True,
    )

    candidates: List[Dict[str, Any]] = []
    for hit in response.points:
        payload = hit.payload or {}
        chunk_id = payload.get("chunk_id") or str(hit.id)
        candidates.append({
            "chunk_id": chunk_id,
            "point_id": str(hit.id),
            "qdrant_score": float(hit.score),
            "payload": payload,
        })

    return candidates


def scroll_qdrant_by_metadata(
    filters: Dict[str, Any],
    limit: int = 300,
    collection_name: Optional[str] = None,
    client: Optional[QdrantClient] = None,
) -> List[Dict[str, Any]]:
    """
    Scrolls through Qdrant points matching structured metadata filters without vector ranking.
    Used for FILTERED_LIST mode to enumerate all matching documents.
    """
    config = get_embedding_config()
    target_collection = collection_name or config["collection_name"]

    if client is None:
        client = get_shared_qdrant_client()

    qdrant_filter = build_qdrant_filter(filters)
    if not qdrant_filter:
        return []

    points, _ = client.scroll(
        collection_name=target_collection,
        scroll_filter=qdrant_filter,
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )

    candidates: List[Dict[str, Any]] = []
    for pt in points:
        payload = pt.payload or {}
        chunk_id = payload.get("chunk_id") or str(pt.id)
        candidates.append({
            "chunk_id": chunk_id,
            "point_id": str(pt.id),
            "qdrant_score": 1.0,  # default match score
            "payload": payload,
        })

    return candidates
