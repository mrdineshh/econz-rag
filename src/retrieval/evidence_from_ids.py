"""
src/retrieval/evidence_from_ids.py

Rebuild an EvidencePackage from known chunk ids (hydrated from the authoritative chunks table).

Used when a request must be grounded in EXACTLY the evidence an earlier answer used:
  * revising / regenerating a deliverable (content_agent/revision.py)
  * refining the previous answer ("explain that briefly", "give an example")

Only ids are trusted; every word of text comes from the database.
"""
from __future__ import annotations

from typing import List, Optional

from src.retrieval.retrieval_pipeline import EvidenceItem, EvidencePackage


class EvidenceUnavailable(Exception):
    """Some of the requested chunks could not be loaded."""


def build_evidence_package(
    chunk_ids: List[str], query: str = "", require_all: bool = True, attachments=None,
) -> Optional[EvidencePackage]:
    """
    Hydrate `chunk_ids` (order preserved, duplicates removed) into an EvidencePackage.

    Returns None when there are no ids. With require_all=True (default) a chunk that cannot be loaded
    raises EvidenceUnavailable rather than silently continuing on a subset.

    Ids of the form "ATT-n-k" are chunks of a file the user attached; they are not in the database and are
    rebuilt from `attachments` (the conversation's saved [{name, text}] list), which yields the same ids.
    """
    from src.attachments.evidence import attachments_to_items
    from src.retrieval.postgres_retriever import hydrate_chunks_from_postgres
    from src.utils.db import get_db_connection

    unique_ids = list(dict.fromkeys(c for c in chunk_ids if c))
    if not unique_ids:
        return None

    attachment_items = {i.chunk_id: i for i in attachments_to_items(attachments)} if attachments else {}
    db_ids = [c for c in unique_ids if not c.startswith("ATT-")]
    hydrated: dict = {}
    if db_ids:
        conn = get_db_connection()
        try:
            hydrated = hydrate_chunks_from_postgres(conn, db_ids)
        finally:
            conn.close()

    if require_all and any(
        (cid not in attachment_items) if cid.startswith("ATT-") else (cid not in hydrated) for cid in unique_ids
    ):
        raise EvidenceUnavailable("Some of the evidence is no longer available.")

    items: List[EvidenceItem] = []
    for rank, cid in enumerate(unique_ids, start=1):
        if cid.startswith("ATT-"):
            if cid in attachment_items:
                items.append(attachment_items[cid])
            continue
        c = hydrated.get(cid)
        if not c:
            continue
        items.append(
            EvidenceItem(
                chunk_id=cid,
                document_id=c.get("document_id", ""),
                content=c.get("content") or "",
                industry=c.get("industry", "") or "",
                doc_type=c.get("doc_type", "") or "",
                chunk_type=c.get("chunk_type", "") or "",
                document_title=c.get("document_title", "") or "",
                section=c.get("section", "") or "",
                section_heading_original=c.get("section_heading_original", "") or "",
                source_uri=c.get("source_uri", "") or "",
                source_relative_path=c.get("source_relative_path", "") or "",
                content_hash=c.get("content_hash", "") or "",
                chunk_content_hash=c.get("chunk_content_hash", "") or "",
                # Already-selected evidence: no similarity filtering is applied again.
                qdrant_score=1.0,
                rerank_score=None,
                retrieval_score=1.0,
                retrieval_rank=rank,
            )
        )
    if not items:
        return None

    return EvidencePackage(
        query=query,
        filters=None,
        top_k=len(items),
        top_n=len(items),
        items=items,
        candidate_count=len(items),
        deduplicated_count=len(items),
        hydrated_count=len(items),
        mismatched_chunk_ids=[],
        final_count=len(items),
        retrieval_latency_ms=0.0,
        reranking_latency_ms=0.0,
        total_latency_ms=0.0,
        source_chunk_ids=[i.chunk_id for i in items],
    )
