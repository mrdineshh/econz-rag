"""
src/context/context_optimizer.py

Context Optimizer — Step 2 of the Context Layer.

Takes a BuiltContext (from ContextBuilder) and produces an OptimizedContext
that is budget-constrained, deduplicated, and relevance-filtered.

Responsibilities:
  - Deduplication: removes chunk_id duplicates across categories
  - Relevance filtering: drops items below qdrant_score threshold
  - Overlap removal: collapses near-duplicate text (Jaccard similarity)
  - Token budget enforcement: trims to CONTEXT_MAX_CHARS (env-configurable)
  - Section balancing: ensures no single category dominates
  - Full lineage is preserved — ID stripping happens ONLY in ContextAdapter

The OptimizedContext is then passed to ContextAdapter for the generation_view
/ lineage_view split before it reaches any generation prompt.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import List, Optional, Set, TYPE_CHECKING

if TYPE_CHECKING:
    from src.retrieval.retrieval_pipeline import EvidenceItem

from src.context.context_builder import BuiltContext, KNOWLEDGE_CATEGORIES

# ── Configuration (all env-overridable) ──────────────────────────────────────

_MAX_CHARS: int = int(os.environ.get("CONTEXT_MAX_CHARS", "8000"))
# (the score cut-offs CONTEXT_MIN_SCORE and CONTEXT_SYNTHESIS_MIN_SCORE now live in src/config.py with the other relevance settings)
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
        max_chars: int = _MAX_CHARS,
        min_score: Optional[float] = None,
        max_per_category: int = _MAX_PER_CATEGORY,
        retrieval_mode: str = "",
    ) -> OptimizedContext:
        """
        Optimize a BuiltContext into a budget-constrained OptimizedContext.

        Pipeline:
          1. Deduplicate by chunk_id (keep highest qdrant_score)
          2. Filter below min_score threshold
          3. Collapse near-duplicate text within each category (Jaccard)
          4. Cap per category at max_per_category (sorted by retrieval_rank)
          5. Enforce total char budget across all categories

        Args:
            built:            BuiltContext from ContextBuilder.
            query:            Original query (used for logging, not filtering).
            max_chars:        Maximum total character budget across all items.
            min_score:        Minimum qdrant_score; items below this are dropped.
            max_per_category: Maximum items retained per knowledge category.

        Returns:
            OptimizedContext with full lineage preserved.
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

        cat_counts = {}
        for c in KNOWLEDGE_CATEGORIES:
            cnt = sum(1 for i in budgeted if i.knowledge_category == c)
            if cnt:
                cat_counts[c] = cnt

        return OptimizedContext(
            query=query or built.query,
            industry=built.industry,
            items=budgeted,
            total_chars=total,
            category_counts=cat_counts,
        )

    @staticmethod
    def _collect_and_dedup(built: BuiltContext) -> List[OptimizedContextItem]:
        """Collect all EvidenceItems from all categories; deduplicate by chunk_id."""
        seen: dict[str, OptimizedContextItem] = {}

        for category in KNOWLEDGE_CATEGORIES:
            for ev in built.category_items(category):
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
                    relevance_selected=bool((getattr(ev, "score_detail", None) or {}).get("selected")),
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
    ) -> List[OptimizedContextItem]:
        """
        Remove near-duplicate items within a category using Jaccard similarity.
        Keeps the first (highest ranked) of any pair exceeding the threshold.
        """
        kept: List[OptimizedContextItem] = []
        for candidate in items:
            is_duplicate = False
            for existing in kept:
                if _jaccard(candidate.content, existing.content) >= threshold:
                    is_duplicate = True
                    break
            if not is_duplicate:
                kept.append(candidate)
        return kept
