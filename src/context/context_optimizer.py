"""
src/context/context_optimizer.py

Context Optimizer — Step 2 of the Context Layer.

Takes a BuiltContext (from ContextBuilder) and produces an OptimizedContext that is budget-constrained, deduplicated and relevance-filtered. The
context feeds the deliverables (decks, emails, documents); a plain answer is written from the evidence package itself.

Two packings, chosen by CONTEXT_PACKING (src/config.py):

  adaptive (the design)
    - no per-category cap and no absolute score cut-off. The categories are a way to group text for a prompt, not a quota: a question whose
      evidence is all "use cases" used to be cut to four of them. A chunk is dropped for a low vector score only if it is below a SHARE of the best
      chunk's score (CONTEXT_RELATIVE_FLOOR) and was not chosen by relevance selection (which has already judged it against the question).
    - near-identical text is collapsed within one document. Between DIFFERENT documents it is corroboration (the same capability in two
      industries' documents) and is kept (CONTEXT_CROSS_DOCUMENT_DEDUPE).
    - the budget is packed, not cut off: every relevant document gets a place first (its best chunk, in priority order, its opening sentences if
      the whole chunk does not fit), then the rest are added in priority order, and a chunk that does not fit is skipped while smaller later ones
      are still tried. The old rule stopped at the first chunk that did not fit and dropped everything after it.
  legacy
    - the earlier rules (per-category caps of 4, or 6 for synthesis; absolute score cut-offs; stop at the first chunk over budget), unchanged, so a
      change of quality can be measured against them and rolled back.

Every item keeps its lineage: document, chunk, section, folder, source path, line range, pages when the record has them, and where else the same
text was found. Full lineage is preserved here; ID stripping happens ONLY in ContextAdapter.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import List, Optional, Set, TYPE_CHECKING

if TYPE_CHECKING:
    from src.retrieval.retrieval_pipeline import EvidenceItem

from src.context.context_builder import BuiltContext, KNOWLEDGE_CATEGORIES

# ── Configuration of the LEGACY packing (env-overridable, as before) ─────────────────────────────────────────
# (the adaptive packing's settings are in src/config.py: CONTEXT_PACKING, CONTEXT_PACK_CHARS, CONTEXT_RELATIVE_FLOOR,
#  CONTEXT_JACCARD_THRESHOLD, CONTEXT_MIN_FRAGMENT_CHARS, CONTEXT_CROSS_DOCUMENT_DEDUPE; the score cut-offs CONTEXT_MIN_SCORE and
#  CONTEXT_SYNTHESIS_MIN_SCORE are there too)
_MAX_CHARS: int = int(os.environ.get("CONTEXT_MAX_CHARS", "8000"))
_JACCARD_THRESHOLD: float = float(os.environ.get("CONTEXT_JACCARD_THRESHOLD", "0.75"))
_MAX_PER_CATEGORY: int = int(os.environ.get("CONTEXT_MAX_PER_CATEGORY", "4"))


# ── Jaccard Similarity ────────────────────────────────────────────────────────

def _tokenize(text: str) -> Set[str]:
    return set(re.findall(r"\b\w{4,}\b", text.lower()))


def _jaccard(a: str, b: str) -> float:
    ta, tb = _tokenize(a), _tokenize(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    return inter / union if union else 0.0


def folder_of(source_relative_path: str) -> str:
    """The folder part of a library path ("healthcare/use-cases.md" -> "healthcare")."""
    path = (source_relative_path or "").replace("\\", "/").strip("/")
    return path.rsplit("/", 1)[0] if "/" in path else ""


def _opening(text: str, limit: int) -> str:
    """The first sentences of `text` that fit in `limit` characters (cut at a sentence end, else at a word)."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    ends = [m.end() for m in re.finditer(r"[.!?](?:\s|$)", cut)]
    if ends and ends[-1] >= limit * 0.4:
        return cut[:ends[-1]].rstrip()
    return cut.rsplit(" ", 1)[0].rstrip() + "…"


# ── Data Model ────────────────────────────────────────────────────────────────

@dataclass
class OptimizedContextItem:
    """
    A single evidence item that survived optimization.
    Full lineage is retained — ID stripping happens in ContextAdapter.
    """
    chunk_id:          str
    document_id:       str
    content:           str          # authoritative content from PostgreSQL hydration
    industry:          str
    doc_type:          str
    section:           str
    source_uri:        str
    document_title:    str
    knowledge_category: str         # which BuiltContext bucket it came from
    qdrant_score:      float
    retrieval_rank:    int
    section_heading_original: str = ""
    relevance_selected: bool = False     # chosen by relevance selection: not dropped again for a low vector score
    # where the evidence is in the library (kept for the source list and the Context panel)
    source_relative_path: str = ""
    folder: str = ""
    chunk_type: str = ""
    parent_section: Optional[str] = None
    section_order: Optional[int] = None
    source_start_line: Optional[int] = None
    source_end_line: Optional[int] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    also_found_in: List[str] = field(default_factory=list)
    relevance: Optional[float] = None    # how relevant relevance selection judged it (None: it did not run)
    truncated: bool = False              # only its opening sentences fit the budget


@dataclass
class OptimizedContext:
    """
    Budget-constrained, deduplicated, relevance-filtered context.
    Passed to ContextAdapter for the generation_view / lineage_view split.
    Full lineage is intact — no IDs have been stripped yet.
    """
    query:        str
    industry:     str
    items:        List[OptimizedContextItem] = field(default_factory=list)
    total_chars:  int = 0
    category_counts: dict = field(default_factory=dict)
    document_count: int = 0

    def items_for_category(self, category: str) -> List[OptimizedContextItem]:
        return [i for i in self.items if i.knowledge_category == category]

    def non_empty_categories(self) -> List[str]:
        return [c for c in KNOWLEDGE_CATEGORIES if self.items_for_category(c)]


# ── Optimizer ─────────────────────────────────────────────────────────────────

class ContextOptimizer:
    """
    Optimizes a BuiltContext into a budget-constrained OptimizedContext.
    Stateless — all methods are class methods.
    """

    @classmethod
    def optimize(
        cls,
        built: BuiltContext,
        query: str = "",
        max_chars: Optional[int] = None,
        min_score: Optional[float] = None,
        max_per_category: Optional[int] = None,
        retrieval_mode: str = "",
    ) -> OptimizedContext:
        """
        Optimize a BuiltContext into a budget-constrained OptimizedContext (see the module description for the two packings).

        Args:
            built:            BuiltContext from ContextBuilder.
            query:            Original query (used for logging, not filtering).
            max_chars:        Maximum total character budget (default: CONTEXT_PACK_CHARS adaptive, CONTEXT_MAX_CHARS legacy).
            min_score:        An absolute vector-score floor. Legacy: always (default CONTEXT_MIN_SCORE). Adaptive: only if given.
            max_per_category: A per-category cap. Legacy: always (default 4, or 6 for synthesis). Adaptive: only if given.
        """
        from src.config import cfg
        if cfg.CONTEXT_PACKING == "adaptive":
            return cls._optimize_adaptive(built, query, max_chars, min_score, max_per_category)
        return cls._optimize_legacy(built, query, max_chars if max_chars is not None else _MAX_CHARS, min_score,
                                    max_per_category if max_per_category is not None else _MAX_PER_CATEGORY, retrieval_mode)

    # ── the design ────────────────────────────────────────────────────────────────

    @classmethod
    def _optimize_adaptive(cls, built: BuiltContext, query: str, max_chars: Optional[int], min_score: Optional[float],
                           max_per_category: Optional[int]) -> OptimizedContext:
        from src.config import cfg
        budget = max_chars if max_chars is not None else cfg.CONTEXT_PACK_CHARS
        items = cls._collect_and_dedup(built)

        # 1. a chunk is dropped for its vector score only relative to the best one, and never if relevance selection chose it
        if items:
            best = max(i.qdrant_score for i in items)
            floor = cfg.CONTEXT_RELATIVE_FLOOR * best
            items = [i for i in items if i.relevance_selected or i.qdrant_score >= floor or (min_score is not None and i.qdrant_score >= min_score)]
            if min_score is not None:
                items = [i for i in items if i.relevance_selected or i.qdrant_score >= min_score]

        # 2. priority order: the retrieval's own order (relevance, then diversity), then score
        items.sort(key=lambda x: (x.retrieval_rank, -x.qdrant_score))

        # 3. near-identical text is collapsed inside one document; across documents it is corroboration and stays
        items = cls._remove_overlaps(items, threshold=cfg.CONTEXT_JACCARD_THRESHOLD, same_document_only=not cfg.CONTEXT_CROSS_DOCUMENT_DEDUPE)

        # 4. a cap per category only when the caller asks for one
        if max_per_category is not None:
            counts: dict = {}
            capped = []
            for item in items:
                counts[item.knowledge_category] = counts.get(item.knowledge_category, 0) + 1
                if counts[item.knowledge_category] <= max_per_category:
                    capped.append(item)
            items = capped

        # 5. pack the budget: a place for every relevant document first, then the rest in priority order
        placed: dict = {}
        total = 0
        first_of_document: List[OptimizedContextItem] = []
        seen_docs: Set[str] = set()
        for item in items:
            if item.document_id not in seen_docs:
                seen_docs.add(item.document_id)
                first_of_document.append(item)
        for item in first_of_document:
            room = budget - total
            if len(item.content) <= room:
                placed[item.chunk_id] = item
                total += len(item.content)
            elif cfg.CONTEXT_MIN_FRAGMENT_CHARS and room >= cfg.CONTEXT_MIN_FRAGMENT_CHARS:
                shortened = _opening(item.content, room)
                from dataclasses import replace
                placed[item.chunk_id] = replace(item, content=shortened, truncated=True)
                total += len(shortened)
        for item in items:
            if item.chunk_id in placed:
                continue
            if total + len(item.content) <= budget:          # one that does not fit is skipped; a smaller later one may
                placed[item.chunk_id] = item
                total += len(item.content)
        kept = [placed[i.chunk_id] for i in items if i.chunk_id in placed]

        return cls._result(built, query, kept, total)

    # ── the earlier rules, unchanged ──────────────────────────────────────────────

    @classmethod
    def _optimize_legacy(cls, built: BuiltContext, query: str, max_chars: int, min_score: Optional[float], max_per_category: int,
                         retrieval_mode: str) -> OptimizedContext:
        """
        Pipeline:
          1. Deduplicate by chunk_id (keep highest qdrant_score)
          2. Filter below min_score threshold
          3. Collapse near-duplicate text within each category (Jaccard)
          4. Cap per category at max_per_category (sorted by retrieval_rank)
          5. Enforce total char budget across all categories
        """
        # Step 1: Collect all items, dedup by chunk_id
        all_items = cls._collect_and_dedup(built)

        # Step 2: Score filter
        # For SYNTHESIS mode, cross-domain evidence may have lower embedding
        # similarity scores. Use a lower threshold to avoid discarding
        # relevant capabilities from adjacent domains.
        from src.config import cfg as _cfg
        if min_score is None:
            min_score = _cfg.CONTEXT_MIN_SCORE
        effective_min_score = _cfg.CONTEXT_SYNTHESIS_MIN_SCORE if retrieval_mode == "SYNTHESIS" else min_score
        # A chunk that relevance selection chose (by a model's judgement of its relevance to the question) is not dropped again for a
        # low VECTOR score: a chunk worded differently from the question can be the best answer to it.
        all_items = [i for i in all_items if i.qdrant_score >= effective_min_score or getattr(i, "relevance_selected", False)]

        # Step 3: Per-category processing (overlap removal + cap)
        # For SYNTHESIS mode, allow more items per category (6 vs 4) to give
        # the generation pipeline richer cross-domain evidence to work with.
        _SYNTHESIS_MAX_PER_CATEGORY = int(
            os.environ.get("CONTEXT_SYNTHESIS_MAX_PER_CATEGORY", "6")
        )
        effective_max_per_category = (
            _SYNTHESIS_MAX_PER_CATEGORY if retrieval_mode == "SYNTHESIS"
            else max_per_category
        )
        categorized: dict[str, list] = {c: [] for c in KNOWLEDGE_CATEGORIES}
        for item in all_items:
            categorized.setdefault(item.knowledge_category, []).append(item)

        kept: List[OptimizedContextItem] = []
        for category in KNOWLEDGE_CATEGORIES:
            cat_items = sorted(
                categorized.get(category, []),
                key=lambda x: (x.retrieval_rank, -x.qdrant_score),
            )
            cat_items = cls._remove_overlaps(cat_items, threshold=_JACCARD_THRESHOLD)
            cat_items = cat_items[:effective_max_per_category]
            kept.extend(cat_items)

        # Step 4: Global token budget — trim from lowest scoring items first
        kept.sort(key=lambda x: (x.retrieval_rank, -x.qdrant_score))
        budgeted: List[OptimizedContextItem] = []
        total = 0
        for item in kept:
            item_chars = len(item.content)
            if total + item_chars > max_chars:
                break
            budgeted.append(item)
            total += item_chars

        return cls._result(built, query, budgeted, total)

    # ── shared ────────────────────────────────────────────────────────────────────

    @staticmethod
    def _result(built: BuiltContext, query: str, items: List[OptimizedContextItem], total: int) -> OptimizedContext:
        cat_counts = {}
        for c in KNOWLEDGE_CATEGORIES:
            cnt = sum(1 for i in items if i.knowledge_category == c)
            if cnt:
                cat_counts[c] = cnt
        return OptimizedContext(
            query=query or built.query,
            industry=built.industry,
            items=items,
            total_chars=total,
            category_counts=cat_counts,
            document_count=len({i.document_id for i in items}),
        )

    @staticmethod
    def _collect_and_dedup(built: BuiltContext) -> List[OptimizedContextItem]:
        """Collect all EvidenceItems from all categories; deduplicate by chunk_id."""
        seen: dict[str, OptimizedContextItem] = {}

        for category in KNOWLEDGE_CATEGORIES:
            for ev in built.category_items(category):
                detail = getattr(ev, "score_detail", None) or {}
                item = OptimizedContextItem(
                    chunk_id=ev.chunk_id,
                    document_id=ev.document_id,
                    content=ev.content or "",
                    industry=ev.industry or "",
                    doc_type=ev.doc_type or "",
                    section=ev.section or "",
                    source_uri=ev.source_uri or "",
                    document_title=ev.document_title or "",
                    knowledge_category=category,
                    qdrant_score=ev.qdrant_score,
                    retrieval_rank=ev.retrieval_rank,
                    section_heading_original=ev.section_heading_original or "",
                    relevance_selected=bool(detail.get("selected")),
                    source_relative_path=getattr(ev, "source_relative_path", "") or "",
                    folder=folder_of(getattr(ev, "source_relative_path", "") or ""),
                    chunk_type=getattr(ev, "chunk_type", "") or "",
                    parent_section=getattr(ev, "parent_section", None),
                    section_order=getattr(ev, "section_order", None),
                    source_start_line=getattr(ev, "source_start_line", None),
                    source_end_line=getattr(ev, "source_end_line", None),
                    page_start=getattr(ev, "page_start", None),
                    page_end=getattr(ev, "page_end", None),
                    also_found_in=list(getattr(ev, "also_found_in", None) or []),
                    relevance=detail.get("relevance"),
                )
                if ev.chunk_id not in seen:
                    seen[ev.chunk_id] = item
                elif ev.qdrant_score > seen[ev.chunk_id].qdrant_score:
                    # Keep higher-scoring duplicate
                    seen[ev.chunk_id] = item

        return list(seen.values())

    @staticmethod
    def _remove_overlaps(
        items: List[OptimizedContextItem],
        threshold: float = _JACCARD_THRESHOLD,
        same_document_only: bool = False,
    ) -> List[OptimizedContextItem]:
        """
        Remove near-duplicate items using Jaccard similarity. Keeps the first (highest ranked) of any pair exceeding the threshold.
        With `same_document_only`, a pair from two different documents is never a duplicate (it is corroboration).
        """
        kept: List[OptimizedContextItem] = []
        for candidate in items:
            is_duplicate = False
            for existing in kept:
                if same_document_only and existing.document_id != candidate.document_id:
                    continue
                if _jaccard(candidate.content, existing.content) >= threshold:
                    is_duplicate = True
                    break
            if not is_duplicate:
                kept.append(candidate)
        return kept
