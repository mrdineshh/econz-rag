"""
src/retrieval/retriever.py

Main entry point for the retrieval layer.
Orchestrates: embed query -> filter -> semantic search -> re-rank -> return context.

This is what Phase 3 (LangGraph) will call.
Returns a RetrievalResult with ranked chunks and a formatted context string.
"""

from dataclasses import dataclass, field

from src.retrieval.embedder import embed_query
from src.retrieval.searcher import search
from src.retrieval.reranker import rerank


@dataclass
class RetrievalResult:
    query:   str
    chunks:  list[dict]          # top-n ranked chunks with full metadata
    context: str                 # formatted string ready to inject into a prompt


def _format_context(chunks: list[dict]) -> str:
    """
    Format ranked chunks into a prompt-ready context block.
    Each chunk is numbered and includes its source citation.
    """
    if not chunks:
        return "No relevant context found."

    lines = ["RETRIEVED CONTEXT (use only information from these sources):\n"]
    for i, chunk in enumerate(chunks, 1):
        score = chunk.get("rerank_score")
        if score is None:
            score = chunk.get("score", 0.0)
        if score is None:
            score = 0.0
        lines.append(
            f"[{i}] Source: {chunk.get('filename', 'unknown')} | Industry: {chunk.get('industry', 'unknown')} "
            f"| Type: {chunk.get('doc_type', 'unknown')} | Score: {float(score):.3f}"
        )
        lines.append(chunk.get("text", chunk.get("content", "")))
        lines.append("")   # blank line between chunks

    return "\n".join(lines)


def retrieve(
    query: str,
    filters: dict | None = None,
    top_k: int = 10,
    top_n: int = 5,
    use_reranker: bool = True,
) -> RetrievalResult:
    """
    Full retrieval pipeline.

    Args:
        query:        User's natural language question or scenario.
        filters:      Optional Qdrant metadata filters e.g. {"industry": "fintech"}.
        top_k:        Candidates to retrieve from Qdrant before re-ranking (default 10).
        top_n:        Final chunks to return after re-ranking (default 5).
        use_reranker: Whether to apply local cross-encoder re-ranking (default True).

    Returns:
        RetrievalResult with .chunks (list of dicts) and .context (formatted string).
    """
    # Step 1: Embed the query
    query_vector = embed_query(query)

    # Step 2: Semantic search with optional metadata filter
    candidates = search(query_vector, top_k=top_k, filters=filters)

    if not candidates:
        return RetrievalResult(query=query, chunks=[], context="No relevant context found.")

    # Step 3: Re-rank candidates to get true top_n
    # Fast-path: only skip cross-encoder if vector similarity is extremely high (>=0.95).
    # Previously 0.88 caused many synthesis queries to bypass re-ranking, returning
    # chunks in raw cosine order rather than true query-relevance order.
    if use_reranker and candidates[0].get("score", 0) < 0.95:
        ranked = rerank(query, candidates, top_n=top_n)
    else:
        # Take top_n by Qdrant score directly
        ranked = candidates[:top_n]
        for chunk in ranked:
            chunk["rerank_score"] = chunk["score"]

    # Step 4: Add rank field for traceability
    for i, chunk in enumerate(ranked, 1):
        chunk["rank"] = i

    context = _format_context(ranked)

    return RetrievalResult(query=query, chunks=ranked, context=context)


# ── Topic-cluster pull (for fallback confidence pipeline) ────────────────────

def retrieve_topic_cluster(
    vertical: str,
    min_docs: int = 3,
) -> tuple[list[dict], int]:
    """
    Pull ALL case-study chunks tagged to a vertical using metadata filtering
    (no vector similarity — we want completeness, not ranking).

    Returns:
        (cluster_chunks, unique_doc_count)
        cluster_chunks    — deduplicated list of chunk dicts, one per unique doc_id
                            (first chunk only, to keep prompt size manageable).
        unique_doc_count  — number of DISTINCT documents found in the vertical.
                            This is the TOPIC_CLUSTER_COUNT the router uses.
    """
    from src.retrieval.searcher import search_by_metadata
    from src.retrieval.capability_retriever import _discover_industries_from_qdrant
    import re

    # Resolve vertical casing dynamically against discovered industries in the database
    matched_industry = vertical
    discovered = _discover_industries_from_qdrant()
    for ind in discovered:
        if ind.lower() == vertical.lower() or re.sub(r"[^a-z0-9]+", "_", ind.lower()).strip("_") == re.sub(r"[^a-z0-9]+", "_", vertical.lower()).strip("_"):
            matched_industry = ind
            break

    # Only pull case-study docs, not templates, for pattern synthesis
    raw_chunks = search_by_metadata(
        filters={"industry": matched_industry},
        limit=300,
    )
    if not raw_chunks and matched_industry != vertical:
        raw_chunks = search_by_metadata(
            filters={"industry": vertical},
            limit=300,
        )

    # Deduplicate: keep first chunk per doc_id, skip template docs
    template_types = {"email_template", "persona_template", "template"}
    seen: dict[str, dict] = {}
    for chunk in raw_chunks:
        doc_id   = chunk.get("doc_id", "")
        doc_type = chunk.get("doc_type", "")
        if doc_id and doc_id not in seen and doc_type not in template_types:
            seen[doc_id] = chunk

    cluster_chunks = list(seen.values())
    unique_doc_count = len(cluster_chunks)

    return cluster_chunks, unique_doc_count
