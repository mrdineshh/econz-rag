"""
src/retrieval/retrieval_pipeline.py

Phase 5: Deterministic Retrieval Pipeline

Executes the end-to-end evidence retrieval flow:
Query → Query Embedding → Qdrant Search + Filters → Deduplication → PostgreSQL Hydration → Reranking → Deterministic Ordering → Evidence Package
"""

from dataclasses import asdict, dataclass, field
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional

from qdrant_client import QdrantClient

from src.ingestion.qdrant_indexer import get_qdrant_client, get_shared_qdrant_client
from src.retrieval.postgres_retriever import hydrate_chunks_from_postgres
from src.retrieval.qdrant_retriever import search_qdrant
from src.retrieval.query_embedder import embed_query_text, embed_query_texts
from src.retrieval.reranker import BaseReranker, PassThroughReranker, default_reranker, get_reranker, rerank_for_queries
from src.utils.db import get_db_connection


def _not_yet_published(conn: Any, chunk_ids: List[str], client: Optional[Any], collection: Optional[str]) -> set:
    """
    Keyword search reads the database, which is written before a result is published. A chunk of the ingestion pipeline (the `chunks`
    table) that the live index does not hold is therefore not published and must not be answered from. Older content kept only in
    other tables is left as it was. On any problem nothing is held back.
    """
    if not chunk_ids or client is None:
        return set()
    try:
        from src.ingestion.postgres_persistence import _adapt_sql, _is_sqlite_conn
        from src.ingestion.qdrant_indexer import chunk_id_to_point_id
        marks = ", ".join(["%s"] * len(chunk_ids))
        cur = conn.cursor()
        cur.execute(_adapt_sql(f"SELECT chunk_id FROM chunks WHERE chunk_id IN ({marks})", _is_sqlite_conn(conn)), tuple(chunk_ids))
        managed = {row[0] for row in cur.fetchall()}
        if not managed:
            return set()
        name = collection or os.environ.get("QDRANT_COLLECTION_NAME", "econz_chunks")
        found = client.retrieve(name, ids=[chunk_id_to_point_id(c) for c in managed], with_payload=["chunk_id"], with_vectors=False)
        return managed - {(p.payload or {}).get("chunk_id") for p in found}
    except Exception as exc:
        print(f"[retrieval] published check skipped ({type(exc).__name__}: {exc})")
        return set()


def _fuse_with_keywords(
    conn: Any,
    query: str,
    candidates: List[Dict[str, Any]],
    eff_filters: Optional[Dict[str, Any]],
    top_k: int,
    qdrant_client: Optional[Any] = None,
    collection_name: Optional[str] = None,
) -> Dict[str, float]:
    """
    Add keyword-search hits to the vector candidates (in place) and return a fused score per chunk id.
    Never raises: if the keyword side is unavailable the vector results stand alone.
    """
    try:
        from src.retrieval.lexical import lexical_search, reciprocal_rank_fusion
        from src.retrieval.qdrant_retriever import INDUSTRY_SYNONYMS

        industry = (eff_filters or {}).get("industry")
        synonyms = INDUSTRY_SYNONYMS.get(industry, [str(industry)]) if industry else None
        doc_type = (eff_filters or {}).get("doc_type")
        from src.config import cfg as _lex_cfg
        lex_depth = _lex_cfg.LEX_DEPTH
        lex = lexical_search(conn, query, top_k=lex_depth, industry_synonyms=synonyms, doc_type=doc_type)
        if not lex:
            return {}
        dense_ranked = [c["chunk_id"] for c in sorted(candidates, key=lambda c: -float(c.get("qdrant_score", 0.0)))]
        lex_ranked = [cid for cid, _ in lex]
        fused = reciprocal_rank_fusion([dense_ranked, lex_ranked], weights=[1.0, _lex_cfg.LEX_WEIGHT])
        known = {c["chunk_id"] for c in candidates}
        floor = min((float(c.get("qdrant_score", 0.0)) for c in candidates), default=0.0)
        unpublished = _not_yet_published(conn, [c for c in lex_ranked if c not in known], qdrant_client, collection_name)
        for cid in lex_ranked:
            if cid not in known and cid not in unpublished:
                # found by keywords only: carry the weakest vector score so score thresholds treat it like the tail
                candidates.append({"chunk_id": cid, "qdrant_score": floor, "point_id": None})
        return fused
    except Exception as exc:
        print(f"[retrieval] keyword fusion skipped ({type(exc).__name__}: {exc})")
        return {}


def _fuse_weighted(
    conn: Any,
    paired: List[Any],
    dense_rankings: List[List[str]],
    candidates: Dict[str, Dict[str, Any]],
    eff_filters: Optional[Dict[str, Any]],
    top_k: int,
    entity_terms: List[str],
    use_hybrid: bool,
    qdrant_client: Optional[Any] = None,
    collection_name: Optional[str] = None,
) -> Dict[str, float]:
    """
    Weighted Reciprocal Rank Fusion over every query: each one's vector ranking, and (when keyword search is on) its keyword ranking
    at the keyword weight. A chunk several searches agree on rises; a chunk only a minor search found stays below what the person's own
    question found. Chunks found only by keyword join `candidates` (in place) at the weakest vector score, as in the single-query path.
    Never raises: on a problem the vector rankings alone are fused.
    """
    from src.retrieval.lexical import reciprocal_rank_fusion
    rankings = list(dense_rankings)
    weights = [w for _, w in paired]
    try:
        if use_hybrid:
            from src.retrieval.lexical import lexical_search
            from src.retrieval.qdrant_retriever import INDUSTRY_SYNONYMS
            industry = (eff_filters or {}).get("industry")
            synonyms = INDUSTRY_SYNONYMS.get(industry, [str(industry)]) if industry else None
            doc_type = (eff_filters or {}).get("doc_type")
            from src.config import cfg as _lex_cfg
            depth, lex_weight = _lex_cfg.LEX_DEPTH, _lex_cfg.LEX_WEIGHT
            boost = " ".join(entity_terms)
            lexical_ranked: List[List[str]] = []
            for (q, w) in paired:
                hits = lexical_search(conn, f"{q} {boost}".strip(), top_k=depth, industry_synonyms=synonyms, doc_type=doc_type)
                lexical_ranked.append([cid for cid, _ in hits])
                weights.append(w * lex_weight)
            rankings += lexical_ranked
            known = set(candidates)
            floor = min((float(c.get("qdrant_score", 0.0)) for c in candidates.values()), default=0.0)
            extra = [cid for ranked in lexical_ranked for cid in ranked if cid not in known]
            unpublished = _not_yet_published(conn, list(dict.fromkeys(extra)), qdrant_client, collection_name)
            for cid in dict.fromkeys(extra):
                if cid not in unpublished:
                    candidates[cid] = {"chunk_id": cid, "qdrant_score": floor, "point_id": None}
    except Exception as exc:
        print(f"[retrieval] keyword fusion skipped ({type(exc).__name__}: {exc})")
        rankings, weights = list(dense_rankings), [w for _, w in paired]
    return reciprocal_rank_fusion(rankings, weights=weights)


@dataclass
class EvidenceItem:
    """
    Individual evidence item retrieved and hydrated from PostgreSQL.
    Contains complete lineage and both similarity and reranker scores.
    """
    chunk_id: str
    document_id: str
    content: str
    industry: str
    doc_type: str
    chunk_type: str
    document_title: str
    section: str
    section_heading_original: str
    source_uri: str
    source_relative_path: str
    content_hash: str
    chunk_content_hash: str
    qdrant_score: float
    rerank_score: Optional[float]
    retrieval_score: float
    retrieval_rank: int
    is_hydrated: bool = True
    parent_section: Optional[str] = None
    section_order: Optional[int] = None
    primary_audience: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    source_start_line: Optional[int] = None
    source_end_line: Optional[int] = None
    # The pages of the source document a chunk came from, when the ingested record carries them (the PDF conversion drops page numbers today, so
    # these are None for the current library; they are passed on unchanged as soon as ingestion stores them).
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    # Chunks that held the same text and were folded into this one ("<document_id>/<chunk_id>"): nothing about where the text came from is lost.
    also_found_in: List[str] = field(default_factory=list)
    # Why the chunk was kept: every score that was measured (vector, fusion, relevance to the question and to the intent), whether it
    # names an entity of the question, and the reason it was selected. Empty when relevance selection did not run.
    score_detail: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _cosine(a: List[float], b: List[float]) -> float:
    na, nb = sum(x * x for x in a) ** 0.5, sum(x * x for x in b) ** 0.5
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


# (when two chunks are one text: settings NEAR_DUPLICATE_SHARE and NEAR_DUPLICATE_LENGTH_RATIO)


def _text_words(text: str) -> frozenset:
    import re as _re
    return frozenset(_re.findall(r"[a-z0-9]+", (text or "").lower()))


def dedupe_near_duplicates(items: List[Dict[str, Any]], share: Optional[float] = None) -> List[Dict[str, Any]]:
    """
    Items best first, without repeats of the same text. A chunk is a repeat when it has the same content hash, or when at least `share`
    of its words match a better chunk that is about as long (the same paragraph in two documents, or overlapping cuts of one).
    The better chunk stays and lists the others under `also_found_in`, with their document ids, so no source is lost. Order is kept.
    """
    from src.config import cfg
    share = cfg.NEAR_DUPLICATE_SHARE if share is None else share
    length_ratio = cfg.NEAR_DUPLICATE_LENGTH_RATIO
    kept: List[Dict[str, Any]] = []
    words: List[frozenset] = []
    by_hash: Dict[str, int] = {}
    for item in items:
        digest = str(item.get("chunk_content_hash") or "")
        position = by_hash.get(digest) if digest else None
        if position is None:
            mine = _text_words(item.get("content", ""))
            for index, other in enumerate(words):
                smaller, larger = sorted((len(mine), len(other)))
                if smaller and larger and smaller / larger >= length_ratio and len(mine & other) / max(len(mine | other), 1) >= share:
                    position = index
                    break
        if position is None:
            if digest:
                by_hash[digest] = len(kept)
            kept.append(item)
            words.append(_text_words(item.get("content", "")))
        else:
            winner = kept[position]
            winner.setdefault("also_found_in", []).append(f"{item.get('document_id', '')}/{item.get('chunk_id', '')}")
    return kept


@dataclass
class EvidencePackage:
    """
    Complete evidence package returned to callers with telemetry and full lineage.
    """
    query: str
    filters: Optional[Dict[str, Any]]
    top_k: int
    top_n: int
    items: List[EvidenceItem]
    candidate_count: int
    deduplicated_count: int
    hydrated_count: int
    mismatched_chunk_ids: List[str]
    final_count: int
    retrieval_latency_ms: float
    reranking_latency_ms: float
    total_latency_ms: float
    source_chunk_ids: List[str]
    # Summary of the relevance selection (scorer, status, thresholds, counts, parts covered, insufficient evidence) and what it dropped.
    selection: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["items"] = [item.to_dict() for item in self.items]
        return d


def retrieve_evidence(
    query: str,
    filters: Optional[Dict[str, Any]] = None,
    top_k: int = 20,
    top_n: int = 10,
    reranker: Optional[BaseReranker] = None,
    conn: Optional[Any] = None,
    qdrant_client: Optional[QdrantClient] = None,
    collection_name: Optional[str] = None,
    embedder_fn: Optional[Callable[[str], List[float]]] = None,
    retrieval_mode: str = "SEMANTIC",
    completeness_required: bool = False,
    plan: Optional[Any] = None,
) -> EvidencePackage:
    """
    Executes deterministic evidence retrieval.

    Flow:
      1. Query validation & mode determination (SEMANTIC vs FILTERED_LIST)
      2. If FILTERED_LIST: scroll all chunks for structured filter without arbitrary top_n cutoff
      3. If SEMANTIC: Qdrant semantic search with structured AND filters
      4. Deduplication by chunk_id (preserving highest Qdrant score)
      5. PostgreSQL authoritative content and metadata hydration
      6. Filtering unhydrated mismatches
      7. Model-agnostic reranking on PostgreSQL content
      8. Deterministic tie-breaking sort & grouping
      9. Evidence package assembly with complete lineage
    """
    start_total = time.perf_counter()

    if not query or not query.strip():
        raise ValueError("Query string cannot be empty.")

    active_reranker = reranker or default_reranker()

    # Determine effective mode and filters from plan if provided
    eff_mode = retrieval_mode
    eff_completeness = completeness_required
    eff_filters = dict(filters) if filters else {}

    if plan is not None:
        if getattr(plan, "retrieval_mode", None) == "FILTERED_LIST" or getattr(plan, "completeness_required", False):
            eff_mode = "FILTERED_LIST"
            eff_completeness = True
        if getattr(plan, "structured_filters", None) and not eff_filters:
            eff_filters = dict(plan.structured_filters)

    close_conn = False
    use_hybrid = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True
        from src.config import cfg as _cfg
        use_hybrid = _cfg.HYBRID_SEARCH       # injected connections (tests) keep pure vector behaviour
    fusion: Dict[str, float] = {}

    close_qdrant = False   # the shared client is never closed per request
    if qdrant_client is None:
        qdrant_client = get_shared_qdrant_client()

    try:
        t0 = time.perf_counter()
        candidates: List[Dict[str, Any]] = []

        # ── Step 1 & 2: Candidate Retrieval (FILTERED_LIST vs SEMANTIC) ────────
        if eff_mode == "FILTERED_LIST" and eff_filters:
            from src.retrieval.qdrant_retriever import scroll_qdrant_by_metadata
            candidates = scroll_qdrant_by_metadata(
                filters=eff_filters,
                limit=300,
                collection_name=collection_name,
                client=qdrant_client,
            )
            # If scroll yielded candidates, compute similarity against query for tie-breaking
            if candidates:
                qvec = embedder_fn(query.strip()) if embedder_fn else embed_query_text(query.strip())
                # Assign initial scores
                for c in candidates:
                    c["qdrant_score"] = 1.0
            else:
                # Fallback to semantic search with filter
                qvec = embedder_fn(query.strip()) if embedder_fn else embed_query_text(query.strip())
                candidates = search_qdrant(
                    query_vector=qvec,
                    top_k=max(top_k, 50),
                    filters=eff_filters,
                    collection_name=collection_name,
                    client=qdrant_client,
                )
        else:
            qvec = embedder_fn(query.strip()) if embedder_fn else embed_query_text(query.strip())
            candidates = search_qdrant(
                query_vector=qvec,
                top_k=top_k,
                filters=eff_filters if eff_filters else None,
                collection_name=collection_name,
                client=qdrant_client,
            )
            if use_hybrid:
                # library names the question mentions are weighed by the keyword search too
                boost = " ".join(getattr(plan, "entity_terms", None) or [])
                fusion = _fuse_with_keywords(conn, f"{query} {boost}".strip(), candidates, eff_filters, top_k, qdrant_client, collection_name)

        t_retrieval = (time.perf_counter() - t0) * 1000.0
        candidate_count = len(candidates)

        if not candidates:
            total_latency = (time.perf_counter() - start_total) * 1000.0
            return EvidencePackage(
                query=query,
                filters=eff_filters if eff_filters else None,
                top_k=top_k,
                top_n=top_n,
                items=[],
                candidate_count=0,
                deduplicated_count=0,
                hydrated_count=0,
                mismatched_chunk_ids=[],
                final_count=0,
                retrieval_latency_ms=round(t_retrieval, 2),
                reranking_latency_ms=0.0,
                total_latency_ms=round(total_latency, 2),
                source_chunk_ids=[],
            )

        # ── Step 3: Deduplication by chunk_id ──────────────────────────────────
        best_candidate_map: Dict[str, Dict[str, Any]] = {}
        for c in candidates:
            cid = c["chunk_id"]
            if cid not in best_candidate_map:
                best_candidate_map[cid] = c
            else:
                if c["qdrant_score"] > best_candidate_map[cid]["qdrant_score"]:
                    best_candidate_map[cid] = c

        deduped_candidates = list(best_candidate_map.values())
        deduplicated_count = len(deduped_candidates)

        # ── Step 4: PostgreSQL Authoritative Hydration ────────────────────────
        chunk_ids_to_fetch = [c["chunk_id"] for c in deduped_candidates]
        hydrated_map = hydrate_chunks_from_postgres(conn, chunk_ids_to_fetch)

        # ── Step 5: Merge and Validate Hydration ──────────────────────────────
        mismatched_ids: List[str] = []
        valid_items: List[Dict[str, Any]] = []

        for cand in deduped_candidates:
            cid = cand["chunk_id"]
            if cid in hydrated_map:
                pg_data = hydrated_map[cid]
                # Enforce structured scope on hydrated items if filter specified
                if eff_filters and "industry" in eff_filters:
                    target_ind = eff_filters["industry"]
                    from src.retrieval.qdrant_retriever import INDUSTRY_SYNONYMS
                    valid_synonyms = [v.lower() for v in INDUSTRY_SYNONYMS.get(target_ind, [str(target_ind)])]
                    if pg_data.get("industry", "").lower() not in valid_synonyms:
                        mismatched_ids.append(cid)
                        continue
                merged = {
                    **pg_data,
                    "qdrant_score": cand["qdrant_score"],
                    "point_id": cand.get("point_id"),
                    "rerank_score": None,
                    "fusion_score": fusion.get(cid),
                }
                valid_items.append(merged)
            else:
                mismatched_ids.append(cid)

        hydrated_count = len(valid_items)

        # ── Step 6: Reranking on Authoritative Content ────────────────────────
        t1 = time.perf_counter()
        if valid_items:
            reranked_items = active_reranker.rerank(query, valid_items, top_n=None)
        else:
            reranked_items = []
        t_rerank = (time.perf_counter() - t1) * 1000.0

        # ── Step 7: Deterministic Ordering & Representative Selection ─────────
        def sort_key(item: Dict[str, Any]):
            r_score = item.get("rerank_score")
            has_rerank = r_score is not None
            r_val = -float(r_score) if has_rerank else float("-inf")
            q_val = -float(item.get("qdrant_score", 0.0))
            cid = str(item.get("chunk_id", ""))
            return (0 if has_rerank else 1, r_val, q_val, cid)

        sorted_items = sorted(reranked_items, key=sort_key)
        if getattr(plan, "near_dedupe", False):
            sorted_items = dedupe_near_duplicates(sorted_items)

        if eff_mode == "FILTERED_LIST" or eff_completeness:
            # Group by document_id to select representative chunks per document
            from collections import OrderedDict
            doc_groups: Dict[str, List[Dict[str, Any]]] = OrderedDict()
            for it in sorted_items:
                did = it.get("document_id") or it.get("chunk_id")
                doc_groups.setdefault(did, []).append(it)

            # A use-case library holds one chunk PER use case, so every one of them is kept (capping it
            # at 2 chunks listed only 2 of a document's use cases). Other documents (pitch scripts,
            # emails, overviews) contribute up to 2 representative chunks each.
            _USE_CASE_CHUNKS = {"use_case", "use-case", "usecase"}
            final_slice: List[Dict[str, Any]] = []
            for did, doc_chunks in doc_groups.items():
                cases = [c for c in doc_chunks if str(c.get("chunk_type", "")).lower() in _USE_CASE_CHUNKS]
                others = [c for c in doc_chunks if c not in cases]
                final_slice.extend(cases if cases else doc_chunks[:2])
                if cases:
                    final_slice.extend(others[:1])
        else:
            final_slice = sorted_items[:top_n]

        # ── Step 8: Package Evidence Items ────────────────────────────────────
        evidence_items: List[EvidenceItem] = []
        for rank_idx, item in enumerate(final_slice, start=1):
            r_score = item.get("rerank_score")
            eff_score = float(r_score) if r_score is not None else float(item.get("qdrant_score", 0.0))

            evidence_items.append(
                EvidenceItem(
                    chunk_id=item["chunk_id"],
                    document_id=item["document_id"],
                    content=item["content"],
                    industry=item.get("industry", "General"),
                    doc_type=item.get("doc_type", "use_case"),
                    chunk_type=item.get("chunk_type", "body"),
                    document_title=item.get("document_title", item["document_id"]),
                    section=item.get("section", ""),
                    section_heading_original=item.get("section_heading_original", ""),
                    source_uri=item.get("source_uri", ""),
                    source_relative_path=item.get("source_relative_path", ""),
                    content_hash=item.get("content_hash", ""),
                    chunk_content_hash=item.get("chunk_content_hash", ""),
                    qdrant_score=round(float(item["qdrant_score"]), 6),
                    rerank_score=round(float(r_score), 6) if r_score is not None else None,
                    retrieval_score=round(eff_score, 6),
                    retrieval_rank=rank_idx,
                    is_hydrated=True,
                    parent_section=item.get("parent_section"),
                    section_order=item.get("section_order"),
                    primary_audience=item.get("primary_audience"),
                    tags=item.get("tags") or [],
                    source_start_line=item.get("source_start_line"),
                    source_end_line=item.get("source_end_line"),
                    page_start=item.get("page_start"),
                    page_end=item.get("page_end"),
                    also_found_in=list(item.get("also_found_in") or []),
                )
            )

        total_latency = (time.perf_counter() - start_total) * 1000.0

        return EvidencePackage(
            query=query,
            filters=filters,
            top_k=top_k,
            top_n=top_n,
            items=evidence_items,
            candidate_count=candidate_count,
            deduplicated_count=deduplicated_count,
            hydrated_count=hydrated_count,
            mismatched_chunk_ids=mismatched_ids,
            final_count=len(evidence_items),
            retrieval_latency_ms=round(t_retrieval, 2),
            reranking_latency_ms=round(t_rerank, 2),
            total_latency_ms=round(total_latency, 2),
            source_chunk_ids=[item.chunk_id for item in evidence_items],
        )

    finally:
        if close_conn and conn:
            conn.close()
        if close_qdrant and qdrant_client:
            qdrant_client.close()


def retrieve_evidence_multi_query(
    queries: List[str],
    filters: Optional[Dict[str, Any]] = None,
    top_k: int = 30,
    top_n: int = 10,
    reranker: Optional[BaseReranker] = None,
    conn: Optional[Any] = None,
    qdrant_client: Optional[QdrantClient] = None,
    collection_name: Optional[str] = None,
    embedder_fn: Optional[Callable[[str], List[float]]] = None,
    retrieval_mode: str = "SEMANTIC",
    completeness_required: bool = False,
    plan: Optional[Any] = None,
    hybrid: Optional[bool] = None,
) -> EvidencePackage:
    """
    Multi-query retrieval: runs Qdrant search for each query in `queries`,
    merges candidate lists (dedup by chunk_id keeping highest Qdrant score),
    then performs a single PostgreSQL hydration + reranking + packaging pass.

    Used for SEMANTIC / COMPARISON / SYNTHESIS intents where the RetrievalPlan
    provides 2-4 sub-queries to widen semantic recall.

    For FILTERED_LIST mode (completeness), falls through to single-query
    retrieve_evidence since scroll already handles completeness.

    When the plan carries `query_weights` (smart retrieval), the searches are not merged by best score: every query's vector ranking AND
    its keyword ranking are combined by weighted Reciprocal Rank Fusion, the first query (the person's own question) weighing most.
    `plan.entity_terms` (library names the question mentions) are added to every keyword search; `plan.near_dedupe` folds repeats of the
    same text into the best chunk. `hybrid` overrides whether keyword search is used (default: as for a single query).
    """
    if not queries:
        raise ValueError("At least one query must be provided.")

    # FILTERED_LIST / completeness: scroll handles it — no multi-query needed
    if retrieval_mode == "FILTERED_LIST" or completeness_required:
        return retrieve_evidence(
            query=queries[0],
            filters=filters,
            top_k=top_k,
            top_n=top_n,
            reranker=reranker,
            conn=conn,
            qdrant_client=qdrant_client,
            collection_name=collection_name,
            embedder_fn=embedder_fn,
            retrieval_mode=retrieval_mode,
            completeness_required=completeness_required,
            plan=plan,
        )

    import time as _time
    start_total = _time.perf_counter()

    # Relevance selection scores the candidates itself (with the model reranker, against the question and the intent), so the
    # first-stage order here is the fused vector + keyword one: the model is not asked twice.
    relevance_refs = getattr(plan, "relevance", None) if plan is not None else None
    from src.config import cfg as _relevance_cfg
    use_relevance = bool(relevance_refs) and _relevance_cfg.RELEVANCE_SELECTION
    if use_relevance and reranker is None:
        from src.retrieval.reranker import HybridReranker
        active_reranker = HybridReranker()
    else:
        active_reranker = reranker or default_reranker()
    eff_filters: Dict[str, Any] = dict(filters) if filters else {}
    if plan is not None and getattr(plan, "structured_filters", None) and not eff_filters:
        eff_filters = dict(plan.structured_filters)

    close_conn = False
    use_hybrid = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True
        from src.config import cfg as _cfg
        use_hybrid = _cfg.HYBRID_SEARCH
    if hybrid is not None:
        use_hybrid = hybrid
    close_qdrant = False   # the shared client is never closed per request
    if qdrant_client is None:
        qdrant_client = get_shared_qdrant_client()

    query_weights = list(getattr(plan, "query_weights", None) or [])
    entity_terms = list(getattr(plan, "entity_terms", None) or [])

    try:
        # ── Step 1: Gather and merge candidates from all sub-queries ──────────
        merged_candidates: Dict[str, Dict[str, Any]] = {}
        t_retrieval_start = _time.perf_counter()

        paired = [(q.strip(), (query_weights[i] if i < len(query_weights) else _relevance_cfg.SEARCH_WEIGHT_ALTERNATIVE)) for i, q in enumerate(queries) if q and q.strip()]
        clean_queries = [q for q, _ in paired]
        weighted = bool(query_weights)
        # One embedding request for all sub-queries (they used to be requested one after another).
        if embedder_fn:
            vectors = [embedder_fn(q) for q in clean_queries]
        else:
            vectors = embed_query_texts(clean_queries)

        # Intent check by meaning: a search that is not close, in the embedding model's own measure, to the person's question (or to the
        # need read from it) has drifted to another subject, and is not run. Costs nothing extra: these vectors are needed anyway.
        min_similarity = getattr(plan, "min_similarity", None)
        roles = list(getattr(plan, "query_roles", None) or [])
        if min_similarity and len(roles) == len(paired):
            references = [v for v, role in zip(vectors, roles) if role in ("original", "need")]
            kept = []
            for index, (role, vec) in enumerate(zip(roles, vectors)):
                if role in ("original", "need") or not references or max(_cosine(vec, ref) for ref in references) >= min_similarity:
                    kept.append(index)
                else:
                    print(f"[retrieval] search dropped, too far from the question: {paired[index][0]!r}")
            paired = [paired[i] for i in kept]
            vectors = [vectors[i] for i in kept]
            clean_queries = [q for q, _ in paired]
            queries = list(clean_queries)

        dense_rankings: List[List[str]] = []
        for q, qvec in zip(clean_queries, vectors):
            sub_candidates = search_qdrant(
                query_vector=qvec,
                top_k=top_k,
                filters=eff_filters if eff_filters else None,
                collection_name=collection_name,
                client=qdrant_client,
            )
            dense_rankings.append([c["chunk_id"] for c in sorted(sub_candidates, key=lambda c: -float(c.get("qdrant_score", 0.0)))])
            for c in sub_candidates:
                cid = c["chunk_id"]
                if cid not in merged_candidates:
                    merged_candidates[cid] = c
                else:
                    # Keep highest Qdrant score across all sub-queries
                    if c["qdrant_score"] > merged_candidates[cid]["qdrant_score"]:
                        merged_candidates[cid] = c

        multi_fusion: Dict[str, float] = {}
        if weighted and merged_candidates:
            multi_fusion = _fuse_weighted(conn, paired, dense_rankings, merged_candidates, eff_filters, top_k, entity_terms,
                                          use_hybrid, qdrant_client, collection_name)
        elif use_hybrid and merged_candidates:
            _cands = list(merged_candidates.values())
            multi_fusion = _fuse_with_keywords(conn, queries[0], _cands, eff_filters, top_k, qdrant_client, collection_name)
            for _c in _cands:
                merged_candidates.setdefault(_c["chunk_id"], _c)

        t_retrieval = (_time.perf_counter() - t_retrieval_start) * 1000.0
        deduped_candidates = list(merged_candidates.values())
        candidate_count = len(deduped_candidates)

        if not deduped_candidates:
            total_latency = (_time.perf_counter() - start_total) * 1000.0
            from src.retrieval import relevance as _relevance
            return EvidencePackage(
                query=queries[0],
                filters=eff_filters if eff_filters else None,
                top_k=top_k,
                top_n=top_n,
                items=[],
                candidate_count=0,
                deduplicated_count=0,
                hydrated_count=0,
                mismatched_chunk_ids=[],
                final_count=0,
                retrieval_latency_ms=round(t_retrieval, 2),
                reranking_latency_ms=0.0,
                total_latency_ms=round(total_latency, 2),
                source_chunk_ids=[],
                selection=_relevance.empty_summary(_relevance.Settings.from_config(_relevance_cfg)) if use_relevance else {},
            )

        # ── Step 2: PostgreSQL authoritative hydration ────────────────────────
        chunk_ids_to_fetch = [c["chunk_id"] for c in deduped_candidates]
        hydrated_map = hydrate_chunks_from_postgres(conn, chunk_ids_to_fetch)

        mismatched_ids: List[str] = []
        valid_items: List[Dict[str, Any]] = []
        for cand in deduped_candidates:
            cid = cand["chunk_id"]
            if cid in hydrated_map:
                pg_data = hydrated_map[cid]
                if eff_filters and "industry" in eff_filters:
                    target_ind = eff_filters["industry"]
                    if pg_data.get("industry", "").lower() != str(target_ind).lower():
                        mismatched_ids.append(cid)
                        continue
                valid_items.append({
                    **pg_data,
                    "qdrant_score": cand["qdrant_score"],
                    "point_id": cand.get("point_id"),
                    "rerank_score": None,
                    "fusion_score": multi_fusion.get(cid),
                })
            else:
                mismatched_ids.append(cid)

        hydrated_count = len(valid_items)

        # ── Step 3: Rerank against ALL the queries (a chunk found by the second one is not judged by the first only) ──
        t1 = _time.perf_counter()
        reranked_items = rerank_for_queries(active_reranker, list(queries), valid_items, top_n=None) if valid_items else []
        t_rerank = (_time.perf_counter() - t1) * 1000.0

        # ── Step 4: Sort and slice ────────────────────────────────────────────
        def _sort_key(item: Dict[str, Any]):
            r = item.get("rerank_score")
            return (0 if r is not None else 1, -(float(r) if r is not None else float("-inf")), -float(item.get("qdrant_score", 0.0)), str(item.get("chunk_id", "")))

        sorted_items = sorted(reranked_items, key=_sort_key)
        if getattr(plan, "near_dedupe", False):
            sorted_items = dedupe_near_duplicates(sorted_items)
        selection_summary: Dict[str, Any] = {}
        if use_relevance and sorted_items:
            from src.retrieval import relevance as _relevance
            chosen = _relevance.select_evidence(
                sorted_items, relevance_refs, _relevance.Settings.from_config(_relevance_cfg),
                scorer=getattr(plan, "relevance_scorer", None) or _relevance.make_scorer(_relevance_cfg),
                entities=list(entity_terms) + list(relevance_refs.get("entities") or []), max_keep=top_n)
            final_slice = chosen.items
            selection_summary = {**chosen.summary, "dropped_chunks": chosen.dropped}
            print(f"[relevance] {json.dumps({k: v for k, v in chosen.summary.items() if k != 'thresholds'}, ensure_ascii=False, default=str)}")
        elif use_relevance:
            from src.retrieval import relevance as _relevance
            selection_summary = _relevance.empty_summary(_relevance.Settings.from_config(_relevance_cfg))
            final_slice = []
        else:
            final_slice = sorted_items[:top_n]

        # ── Step 5: Package EvidenceItems ─────────────────────────────────────
        evidence_items: List[EvidenceItem] = []
        for rank_idx, item in enumerate(final_slice, start=1):
            r_score = item.get("rerank_score")
            eff_score = float(r_score) if r_score is not None else float(item.get("qdrant_score", 0.0))
            evidence_items.append(
                EvidenceItem(
                    chunk_id=item["chunk_id"],
                    document_id=item["document_id"],
                    content=item["content"],
                    industry=item.get("industry", "General"),
                    doc_type=item.get("doc_type", "general"),
                    chunk_type=item.get("chunk_type", "body"),
                    document_title=item.get("document_title", item["document_id"]),
                    section=item.get("section", ""),
                    section_heading_original=item.get("section_heading_original", ""),
                    source_uri=item.get("source_uri", ""),
                    source_relative_path=item.get("source_relative_path", ""),
                    content_hash=item.get("content_hash", ""),
                    chunk_content_hash=item.get("chunk_content_hash", ""),
                    qdrant_score=round(float(item["qdrant_score"]), 6),
                    rerank_score=round(float(r_score), 6) if r_score is not None else None,
                    retrieval_score=round(eff_score, 6),
                    retrieval_rank=rank_idx,
                    is_hydrated=True,
                    parent_section=item.get("parent_section"),
                    section_order=item.get("section_order"),
                    primary_audience=item.get("primary_audience"),
                    tags=item.get("tags") or [],
                    source_start_line=item.get("source_start_line"),
                    source_end_line=item.get("source_end_line"),
                    page_start=item.get("page_start"),
                    page_end=item.get("page_end"),
                    also_found_in=list(item.get("also_found_in") or []),
                    score_detail=dict(item.get("score_detail") or {}),
                )
            )

        total_latency = (_time.perf_counter() - start_total) * 1000.0
        return EvidencePackage(
            query=queries[0],
            filters=filters,
            top_k=top_k,
            top_n=top_n,
            items=evidence_items,
            candidate_count=candidate_count,
            deduplicated_count=candidate_count,
            hydrated_count=hydrated_count,
            mismatched_chunk_ids=mismatched_ids,
            final_count=len(evidence_items),
            retrieval_latency_ms=round(t_retrieval, 2),
            reranking_latency_ms=round(t_rerank, 2),
            total_latency_ms=round(total_latency, 2),
            source_chunk_ids=[item.chunk_id for item in evidence_items],
            selection=selection_summary,
        )

    finally:
        if close_conn and conn:
            conn.close()
        if close_qdrant and qdrant_client:
            qdrant_client.close()
