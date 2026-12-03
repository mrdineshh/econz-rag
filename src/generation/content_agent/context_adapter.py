"""
src/generation/content_agent/context_adapter.py

Context Adapter — Step 3 of the Context Layer (after Context Optimizer).

Receives OptimizedContext from ContextOptimizer and produces the two-view split
required by Section 9 of the task spec:

  generation_view  — text-only facts, ALL IDs stripped
                     → the ONLY thing passed into any Gemini prompt
  lineage_view     — full metadata including chunk_id, document_id, source_uri
                     → used ONLY for source_documents and the frontend Evidence panel

NEVER passes lineage_view into a generation prompt.
NEVER receives raw EvidencePackage directly.
"""
from __future__ import annotations

import re
from typing import List, Tuple, TYPE_CHECKING

from src.generation.content_agent.models import GenerationView, LineageView
from src.context.context_optimizer import OptimizedContext, OptimizedContextItem

# Regex to strip any remaining bracketed IDs before text enters a prompt
_BRACKET_ID_RE = re.compile(r"\[[^\[\]]*_\d{2,4}[^\[\]]*\]", re.I)
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_SOURCE_LABEL_RE = re.compile(r"(?im)^\s*(source|sources|citation|citations)\s*:", re.M)
_SHORT_CODE_RE = re.compile(r"\[[A-Z]{2,6}-\d{2,4}\]")  # e.g. [FIN-001]


def _strip_ids(text: str) -> str:
    """Remove all citation/ID artefacts from text before it enters a Gemini prompt."""
    text = _BRACKET_ID_RE.sub("", text)
    text = _UUID_RE.sub("", text)
    text = _SOURCE_LABEL_RE.sub("", text)
    text = _SHORT_CODE_RE.sub("", text)
    # Collapse whitespace artifacts left by substitution
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class ContextAdapter:
    """
    Splits an OptimizedContext into generation_view and lineage_view.

    Usage:
        gen_view, lineage_view = ContextAdapter.split(optimized_ctx)
    """

    @classmethod
    def split(
        cls,
        optimized_ctx: OptimizedContext,
    ) -> Tuple[List[GenerationView], List[LineageView]]:
        """
        Split an OptimizedContext into:
          - generation_view: text-only, all IDs stripped
          - lineage_view:    full lineage metadata

        Args:
            optimized_ctx: Output of ContextOptimizer.optimize().

        Returns:
            (generation_view, lineage_view) tuple.
        """
        generation_view: List[GenerationView] = []
        lineage_view: List[LineageView] = []

        for item in optimized_ctx.items:
            # generation_view — strip all IDs
            clean_text = _strip_ids(item.content)
            if clean_text:
                generation_view.append(
                    GenerationView(
                        text=clean_text,
                        knowledge_category=item.knowledge_category,
                        doc_type=item.doc_type or "",
                    )
                )

            # lineage_view — full metadata, never stripped
            lineage_view.append(
                LineageView(
                    document_id=item.document_id,
                    chunk_id=item.chunk_id,
                    section=item.section_heading_original or item.section,
                    source_uri=item.source_uri,
                    doc_type=item.doc_type,
                    industry=item.industry,
                    content_preview=item.content[:200] if item.content else "",
                    document_title=item.document_title, source_relative_path=item.source_relative_path, folder=item.folder,
                    source_start_line=item.source_start_line, source_end_line=item.source_end_line,
                    page_start=item.page_start, page_end=item.page_end, parent_section=item.parent_section,
                    also_found_in=list(item.also_found_in),
                )
            )

        return generation_view, lineage_view

    @classmethod
    def format_for_prompt(
        cls,
        generation_view: List[GenerationView],
        max_chars: int = 6000,
    ) -> str:
        """
        Format a generation_view list into a single string for insertion into
        a Gemini system/user prompt.

        Groups by knowledge_category for readability. Enforces max_chars budget.
        IDs have already been stripped by split() — this is safe to inject directly.
        """
        from src.context.context_builder import KNOWLEDGE_CATEGORIES

        # Group by category
        grouped: dict[str, list[str]] = {c: [] for c in KNOWLEDGE_CATEGORIES}
        for item in generation_view:
            grouped.setdefault(item.knowledge_category, []).append(item.text)

        parts: list[str] = []
        total = 0

        from src.config import cfg
        for category in KNOWLEDGE_CATEGORIES:
            texts = grouped.get(category, [])
            if not texts:
                continue
            label = category.replace("_", " ").title()
            block = f"## {label}\n" + "\n\n".join(texts)
            if total + len(block) > max_chars:
                if cfg.CONTEXT_PACKING != "adaptive":
                    break                                  # (the earlier rule: the first block that does not fit ends the context)
                # A block that does not fit whole is not thrown away with everything after it: its texts are taken in order while they
                # fit, and the later categories still get their turn.
                kept, used = [], total + len(f"## {label}\n")
                for text in texts:
                    if used + len(text) + 2 <= max_chars:
                        kept.append(text)
                        used += len(text) + 2
                if not kept:
                    continue
                block = f"## {label}\n" + "\n\n".join(kept)
            parts.append(block)
            total += len(block)

        return "\n\n".join(parts)
