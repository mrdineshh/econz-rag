"""
src/generation/content_agent/models.py

Data models for the Content & Deliverable Sub-Agent.

Key design:
  - DeliverableType  — enum of all supported deliverable types (+ NONE)
  - DeliverableIntent — output contract added to Query Director's RetrievalPlan
  - DeliverableRequest — full input to the Content Agent
  - DeliverableResult  — full output from the Content Agent
  - GenerationView / LineageView — the two-view context split (Section 9)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


# ── Deliverable Types ─────────────────────────────────────────────────────────

class DeliverableType(str, Enum):
    NONE         = "NONE"          # plain conversational answer — agent not invoked
    EMAIL        = "EMAIL"
    PITCH        = "PITCH"
    DOCUMENT     = "DOCUMENT"
    ONE_PAGER    = "ONE_PAGER"     # single-page executive brief from GCS doc template
    ONE_SLIDE    = "ONE_SLIDE"     # deprecated: maps to ONE_PAGER (backward compat)
    PRESENTATION = "PRESENTATION"
    TABLE        = "TABLE"         # structured evidence/data table (e.g. evidence traceability)


# ── Deliverable Intent (added to RetrievalPlan output contract) ───────────────

@dataclass
class DeliverableIntent:
    """
    Output of the deliverable-intent classification step inside Query Intelligence.
    Added alongside the existing RetrievalPlan fields — not a separate call.

    deliverable_type        — primary deliverable requested (NONE = plain Q&A)
    deliverable_types       — all explicitly requested types (for multi-ask queries)
    confidence              — 0.0–1.0; below CLARIFY_THRESHOLD → clarification_needed
    clarification_needed    — True when intent is ambiguous and no deliverable is safe to assume
    excluded_types          — types the user explicitly said NOT to generate
    original_user_instruction — the verbatim user query; preserved through query rewriting
    requested_columns       — columns/fields user explicitly named (for TABLE deliverables)
    """
    CLARIFY_THRESHOLD: float = field(default=0.6, init=False, repr=False)

    deliverable_type: DeliverableType = DeliverableType.NONE
    deliverable_types: List[DeliverableType] = field(default_factory=list)
    deliverable_confidence: float = 0.0
    clarification_needed: bool = False
    excluded_types: List[DeliverableType] = field(default_factory=list)
    original_user_instruction: str = ""
    requested_columns: List[str] = field(default_factory=list)

    @property
    def has_deliverable(self) -> bool:
        return self.deliverable_type != DeliverableType.NONE

    @property
    def all_types(self) -> List[DeliverableType]:
        """Deduplicated list of all deliverable types to generate."""
        seen = set()
        out = []
        candidates = self.deliverable_types or (
            [self.deliverable_type] if self.has_deliverable else []
        )
        for t in candidates:
            if t not in seen and t != DeliverableType.NONE:
                seen.add(t)
                out.append(t)
        return out


# ── Two-View Context Split (Section 9) ────────────────────────────────────────

@dataclass
class LineageView:
    """
    Full objects including document_id / chunk_id / section.
    Used ONLY for source_documents and the frontend Context panel.
    NEVER passed into a generation prompt.
    """
    document_id: str
    chunk_id: str
    section: str
    source_uri: str
    doc_type: str
    industry: str
    content_preview: str = ""       # short preview for the UI
    # Where in the library the evidence is (all optional, for the source list and the Context panel; never passed into a prompt)
    document_title: str = ""
    source_relative_path: str = ""  # the document's path in the library
    folder: str = ""                # its folder (the path without the file name)
    source_start_line: Optional[int] = None
    source_end_line: Optional[int] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    parent_section: Optional[str] = None
    also_found_in: List[str] = field(default_factory=list)


@dataclass
class GenerationView:
    """
    Text-only facts — all IDs stripped.
    The ONLY thing passed into Gemini prompts inside agent.py.
    """
    text: str                       # sanitized plain text — no IDs, no metadata tags
    knowledge_category: str = ""    # "business_problem"|"capabilities"|"use_cases"|etc.
    doc_type: str = ""              # source doc type (e.g. "use-cases", "technical-overview")
                                    # used by _build_document_context to filter non-factual sources


# ── Structured Context ────────────────────────────────────────────────────────

@dataclass
class OptimizedContext:
    """
    The context produced by Context Builder → Context Optimizer.
    Both views must be preserved for the dual path (Section 9).
    """
    generation_blocks: List[GenerationView] = field(default_factory=list)
    lineage_items:     List[LineageView]    = field(default_factory=list)
    industry:          str = ""
    audience:          str = ""
    topic:             str = ""


# ── Template Information ──────────────────────────────────────────────────────

@dataclass
class TemplateInfo:
    """Template metadata resolved by TemplateResolver."""
    deliverable_type: DeliverableType
    template_key: str               # e.g. "email" | "pitch" | "one_slide" | "presentation" | "document"
    source_path: Optional[str]      # GCS path or local path to source/template file
    template_text: str              # raw content of the source/structure template
    is_available: bool = True
    missing_reason: str = ""


# ── Deliverable Content ───────────────────────────────────────────────────────

@dataclass
class DeliverableContent:
    """
    The generated content for a single deliverable type.
    All string fields are validated for citation leaks before being set.
    """
    type: DeliverableType
    format: str                             # "text" | "json" | "pptx_data"
    content: Dict[str, Any] = field(default_factory=dict)
    validation_status: str = "PASS"         # "PASS" | "FAIL"
    validation_issues: List[str] = field(default_factory=list)


# ── Agent Request ─────────────────────────────────────────────────────────────

@dataclass
class DeliverableRequest:
    """Full input to the Content & Deliverable Sub-Agent."""
    original_query:     str
    industry:           str
    audience:           str
    intent:             str                     # from RetrievalPlan.intent
    deliverable_type:   DeliverableType         # set by Query Intelligence — never inferred here
    deliverable_types:  List[DeliverableType]   # all requested types (multi-ask)
    optimized_context:  OptimizedContext
    source_documents:   List[LineageView] = field(default_factory=list)
    template_info:      Optional[TemplateInfo] = None
    deliverable_subtype: str = ""


# ── Agent Result ──────────────────────────────────────────────────────────────

@dataclass
class DeliverableResult:
    """Full output of the Content & Deliverable Sub-Agent."""
    deliverables:    List[DeliverableContent] = field(default_factory=list)
    source_documents: List[LineageView]       = field(default_factory=list)
    context_used:    Optional[OptimizedContext] = None
    error:           str = ""

    @property
    def primary(self) -> Optional[DeliverableContent]:
        return self.deliverables[0] if self.deliverables else None

    @property
    def passed(self) -> bool:
        return all(d.validation_status == "PASS" for d in self.deliverables)
