"""
src/context/context_builder.py

Context Builder — Step 1 of the Context Layer.

Takes the raw EvidencePackage from Phase 5 retrieval and constructs a
structured BuiltContext that groups evidence items by knowledge category.

Responsibilities:
  - Group EvidenceItems by knowledge category
  - Preserve full lineage (chunk_ids, document_ids, source_uris) untouched
  - NO content generation, NO ID stripping (that is Context Optimizer / ContextAdapter's job)

The BuiltContext is then passed to ContextOptimizer for deduplication,
relevance filtering, and token budgeting.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.retrieval.retrieval_pipeline import EvidenceItem, EvidencePackage


# ── Knowledge Categories ──────────────────────────────────────────────────────

KNOWLEDGE_CATEGORIES = [
    "business_problem",
    "capabilities",
    "use_cases",
    "technical_context",
    "company_positioning",
]

# Heuristic section-keyword → category mapping
# Matches against lowercased section_heading_original or doc_type
_SECTION_CATEGORY_MAP: list[tuple[list[str], str]] = [
    (["challenge", "problem", "pain", "current state", "today", "issue", "gap"], "business_problem"),
    (["capabilit", "offering", "service line", "solution", "what we do", "what econz"], "capabilities"),
    (["use case", "case stud", "client", "implementation", "deployment", "success", "outcome"], "use_cases"),
    (["technical", "architecture", "technology", "stack", "platform", "api", "infrastructure", "integration"], "technical_context"),
    (["company", "about", "positioning", "partner", "differentiator", "why econz", "overview", "value proposition"], "company_positioning"),
]


def _classify_item(item: "EvidenceItem") -> str:
    """
    Classify an EvidenceItem into a knowledge category using section heading
    and doc_type heuristics. Falls back to 'capabilities' when ambiguous.
    """
    text = " ".join([
        (item.section_heading_original or ""),
        (item.section or ""),
        (item.doc_type or ""),
        (item.chunk_type or ""),
    ]).lower()

    for keywords, category in _SECTION_CATEGORY_MAP:
        if any(kw in text for kw in keywords):
            return category

    # Fallback: doc_type-level heuristics
    doc_type = (item.doc_type or "").lower()
    if "use-case" in doc_type or "case" in doc_type:
        return "use_cases"
    if "technical" in doc_type or "architecture" in doc_type:
        return "technical_context"

    return "capabilities"


# ── Data Model ────────────────────────────────────────────────────────────────

@dataclass
class BuiltContext:
    """
    Structured context produced by Context Builder from a raw EvidencePackage.
    Full lineage is preserved — no ID stripping at this stage.
    """
    query: str
    industry: str
    business_problem:    List["EvidenceItem"] = field(default_factory=list)
    capabilities:        List["EvidenceItem"] = field(default_factory=list)
    use_cases:           List["EvidenceItem"] = field(default_factory=list)
    technical_context:   List["EvidenceItem"] = field(default_factory=list)
    company_positioning: List["EvidenceItem"] = field(default_factory=list)
    uncategorized:       List["EvidenceItem"] = field(default_factory=list)
    total_items: int = 0

    def all_items(self) -> List["EvidenceItem"]:
        """All items across all categories, in category priority order."""
        return (
            self.capabilities
            + self.use_cases
            + self.technical_context
            + self.business_problem
            + self.company_positioning
            + self.uncategorized
        )

    def category_items(self, category: str) -> List["EvidenceItem"]:
        return getattr(self, category, [])

    def non_empty_categories(self) -> List[str]:
        return [c for c in KNOWLEDGE_CATEGORIES if getattr(self, c)]


# ── Public API ────────────────────────────────────────────────────────────────

class ContextBuilder:
    """
    Builds a BuiltContext from an EvidencePackage.
    Stateless — all methods are class methods.
    """

    @classmethod
    def build(
        cls,
        evidence_package: "EvidencePackage",
        industry: str = "",
    ) -> BuiltContext:
        """
        Group EvidenceItems from the package into knowledge categories.

        Args:
            evidence_package: The raw EvidencePackage from Phase 5 retrieval.
            industry: Canonical industry name (used for context labelling).

        Returns:
            BuiltContext with items grouped by knowledge category.
        """
        ctx = BuiltContext(
            query=evidence_package.query,
            industry=industry or cls._infer_industry(evidence_package),
        )

        for item in evidence_package.items:
            category = _classify_item(item)
            bucket: List = getattr(ctx, category, None)
            if bucket is not None:
                bucket.append(item)
            else:
                ctx.uncategorized.append(item)

        ctx.total_items = len(evidence_package.items)
        return ctx

    @staticmethod
    def _infer_industry(evidence_package: "EvidencePackage") -> str:
        """Infer the dominant industry from retrieved items."""
        if not evidence_package.items:
            return ""
        from collections import Counter
        counts = Counter(
            item.industry for item in evidence_package.items if item.industry
        )
        return counts.most_common(1)[0][0] if counts else ""
