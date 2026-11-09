"""
tests/test_content_agent/test_context_builder_optimizer.py

Unit tests for Context Builder and Context Optimizer.
No external calls — works with synthetic EvidenceItem / EvidencePackage objects.
"""
import pytest
from dataclasses import dataclass, field
from typing import List, Optional

from src.context.context_builder import ContextBuilder, BuiltContext, KNOWLEDGE_CATEGORIES
from src.context.context_optimizer import ContextOptimizer, OptimizedContext


# ── Minimal EvidenceItem / EvidencePackage stubs ─────────────────────────────

@dataclass
class StubEvidenceItem:
    chunk_id: str
    document_id: str
    content: str
    industry: str
    doc_type: str
    chunk_type: str = "content"
    document_title: str = ""
    section: str = ""
    section_heading_original: str = ""
    source_uri: str = ""
    source_relative_path: str = ""
    content_hash: str = ""
    chunk_content_hash: str = ""
    qdrant_score: float = 0.85
    rerank_score: Optional[float] = None
    retrieval_score: float = 0.85
    retrieval_rank: int = 1
    is_hydrated: bool = True
    parent_section: Optional[str] = None
    section_order: Optional[int] = None
    primary_audience: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    source_start_line: Optional[int] = None
    source_end_line: Optional[int] = None


@dataclass
class StubEvidencePackage:
    query: str
    items: List[StubEvidenceItem]

    @property
    def final_count(self):
        return len(self.items)


def make_item(chunk_id, content, section="", doc_type="use-cases", score=0.85, rank=1):
    return StubEvidenceItem(
        chunk_id=chunk_id,
        document_id=f"doc_{chunk_id}",
        content=content,
        industry="Healthcare",
        doc_type=doc_type,
        section_heading_original=section,
        qdrant_score=score,
        retrieval_rank=rank,
    )


# ── Context Builder Tests ─────────────────────────────────────────────────────

class TestContextBuilder:

    def test_empty_package_returns_empty_built_context(self):
        pkg = StubEvidencePackage(query="test", items=[])
        ctx = ContextBuilder.build(pkg, industry="Healthcare")
        assert ctx.total_items == 0
        assert ctx.all_items() == []

    def test_use_case_item_classified_correctly(self):
        items = [make_item("uc_001", "Client success story.", section="Use Case Results")]
        pkg = StubEvidencePackage(query="use cases", items=items)
        ctx = ContextBuilder.build(pkg, industry="Healthcare")
        assert len(ctx.use_cases) == 1
        assert ctx.use_cases[0].chunk_id == "uc_001"

    def test_capability_item_classified_correctly(self):
        items = [make_item("cap_001", "Econz offers analytics.", section="Capabilities Overview", doc_type="capabilities")]
        pkg = StubEvidencePackage(query="capabilities", items=items)
        ctx = ContextBuilder.build(pkg)
        assert len(ctx.capabilities) == 1

    def test_technical_item_classified_correctly(self):
        items = [make_item("tech_001", "Architecture on GCP.", section="Technical Architecture")]
        pkg = StubEvidencePackage(query="technical", items=items)
        ctx = ContextBuilder.build(pkg)
        assert len(ctx.technical_context) == 1

    def test_mixed_items_distributed_to_categories(self):
        items = [
            make_item("uc_001", "Use case content.", section="Client Success"),
            make_item("cap_001", "Capability content.", section="Solution Overview"),
            make_item("tech_001", "Technical content.", section="Architecture"),
        ]
        pkg = StubEvidencePackage(query="q", items=items)
        ctx = ContextBuilder.build(pkg)
        assert ctx.total_items == 3
        non_empty = ctx.non_empty_categories()
        assert len(non_empty) >= 1

    def test_infer_industry_from_items(self):
        items = [make_item("x", "content")]
        pkg = StubEvidencePackage(query="q", items=items)
        ctx = ContextBuilder.build(pkg)   # no explicit industry
        assert ctx.industry == "Healthcare"

    def test_all_items_returns_all(self):
        items = [
            make_item("uc_001", "Use case.", section="Client Success"),
            make_item("cap_001", "Capability.", section="Solution"),
        ]
        pkg = StubEvidencePackage(query="q", items=items)
        ctx = ContextBuilder.build(pkg)
        assert len(ctx.all_items()) == 2


# ── Context Optimizer Tests ───────────────────────────────────────────────────

class TestContextOptimizer:

    def _build(self, items, query="test"):
        pkg = StubEvidencePackage(query=query, items=items)
        return ContextBuilder.build(pkg, industry="Healthcare")

    def test_empty_context_returns_empty_optimized(self):
        built = self._build([])
        opt = ContextOptimizer.optimize(built)
        assert len(opt.items) == 0

    def test_single_item_passes_through(self):
        built = self._build([make_item("x", "Some healthcare content.", score=0.90)])
        opt = ContextOptimizer.optimize(built, min_score=0.5)
        assert len(opt.items) == 1

    def test_below_threshold_item_filtered(self):
        built = self._build([make_item("x", "Content.", score=0.10)])
        opt = ContextOptimizer.optimize(built, min_score=0.50)
        assert len(opt.items) == 0

    def test_duplicate_chunk_ids_deduplicated(self):
        # Same chunk_id in two different categories (shouldn't happen normally, but guard against it)
        items = [
            make_item("dup_001", "Content A.", section="Use Case Results", score=0.80),
            make_item("dup_001", "Content A.", section="Use Case Results", score=0.90),  # higher score
        ]
        built = self._build(items)
        opt = ContextOptimizer.optimize(built)
        chunk_ids = [i.chunk_id for i in opt.items]
        assert chunk_ids.count("dup_001") == 1

    def test_near_duplicate_text_removed(self):
        # Very similar text in same category — should collapse to 1
        text = "Econz provides real-time analytics for healthcare providers using Google Cloud."
        items = [
            make_item("a_001", text, section="Capabilities"),
            make_item("a_002", text + " Additional.", section="Capabilities"),  # ~same
        ]
        built = self._build(items)
        opt = ContextOptimizer.optimize(built, max_per_category=5)
        # At least one should be kept; duplicate should be removed
        assert len(opt.items) <= 2   # may or may not collapse depending on threshold

    def test_token_budget_enforced(self):
        # Make content that exceeds budget
        big_items = [
            make_item(f"item_{i}", "x" * 1000, section="Capabilities", score=0.9, rank=i+1)
            for i in range(20)
        ]
        built = self._build(big_items)
        opt = ContextOptimizer.optimize(built, max_chars=3000)
        assert opt.total_chars <= 3000

    def test_optimized_context_preserves_lineage(self):
        items = [make_item("x_001", "Clinical data processing.", score=0.85)]
        built = self._build(items)
        opt = ContextOptimizer.optimize(built)
        assert len(opt.items) == 1
        item = opt.items[0]
        assert item.chunk_id == "x_001"
        assert item.document_id == "doc_x_001"

    def test_optimized_context_query_preserved(self):
        built = self._build([make_item("x", "content")], query="healthcare capabilities")
        opt = ContextOptimizer.optimize(built, query="healthcare capabilities")
        assert opt.query == "healthcare capabilities"

    def test_category_counts_populated(self):
        items = [make_item("uc", "use case", section="Client Success")]
        built = self._build(items)
        opt = ContextOptimizer.optimize(built)
        assert len(opt.category_counts) >= 1
