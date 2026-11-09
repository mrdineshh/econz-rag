"""
src/generation/content_agent/revision.py

Revise / regenerate an already-generated deliverable.

This is NOT a second generation pipeline. It rebuilds the *same* evidence the original turn
used (by chunk_id, hydrated from the authoritative chunks table) and hands it to the existing
Content Agent, which keeps doing the generation, validation, retry-once and fail-closed work.

  revise      -> ContentAgent.revise_deliverable(current content + user instruction)
  regenerate  -> run_content_agent(original user request)   # never the previous output

Neither action mutates or deletes anything: a failure raises RevisionError and the caller keeps
the last valid version.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from src.context.context_builder import ContextBuilder
from src.context.context_optimizer import ContextOptimizer
from src.generation.content_agent.agent import run_content_agent, run_deliverable_revision
from src.generation.content_agent.context_adapter import ContextAdapter
from src.generation.content_agent.models import DeliverableType, GenerationView, LineageView
from src.generation.content_agent.template_resolver import TemplateResolver
from src.generation.grounded_generation_pipeline import GenerationCancelled

# Every deliverable the chat produces can be revised from an instruction or regenerated. A one-pager
# is a concise DOCUMENT: it is revised and regenerated as one, and comes back as a DOCUMENT.
REVISABLE_TYPES = {
    "PITCH": DeliverableType.PITCH,
    "EMAIL": DeliverableType.EMAIL,
    "DOCUMENT": DeliverableType.DOCUMENT,
    "ONE_PAGER": DeliverableType.ONE_PAGER,
    "PRESENTATION": DeliverableType.PRESENTATION,
}

ACTIONS = ("revise", "regenerate")

_LABEL = {
    DeliverableType.PITCH: "pitch", DeliverableType.EMAIL: "email", DeliverableType.DOCUMENT: "document",
    DeliverableType.ONE_PAGER: "one-pager", DeliverableType.PRESENTATION: "presentation",
}


class RevisionError(Exception):
    """Revision/regeneration could not produce a valid deliverable."""

    def __init__(self, message: str, issues: Optional[List[str]] = None):
        super().__init__(message)
        self.issues = issues or []


def rebuild_generation_context(
    chunk_ids: List[str],
    query: str,
) -> Tuple[List[GenerationView], List[LineageView], str]:
    """
    Rebuild the generation/lineage views for ``chunk_ids`` (in the order given) through the
    existing ContextBuilder -> ContextOptimizer -> ContextAdapter layers.

    Only ids are accepted from the client; all text comes from the authoritative store.
    """
    from src.retrieval.evidence_from_ids import EvidenceUnavailable, build_evidence_package

    try:
        package = build_evidence_package(chunk_ids, query=query)
    except EvidenceUnavailable:
        # A revision must be grounded in the SAME evidence as the draft. Quietly continuing with a
        # subset could let the model fill the gap from memory, so any missing chunk is an error.
        raise RevisionError(
            "Some of the evidence behind this draft is no longer available, so a grounded "
            "revision cannot be produced. Your current draft was kept."
        )
    if package is None:
        return [], [], ""

    built = ContextBuilder.build(package)
    optimized = ContextOptimizer.optimize(built, query=query, min_score=0.0)
    gen_view, lineage_view = ContextAdapter.split(optimized)
    return gen_view, lineage_view, built.industry


def execute_revision(
    *,
    action: str,
    deliverable_type: str,
    original_query: str,
    chunk_ids: List[str],
    instruction: str = "",
    current_content: Optional[Dict[str, Any]] = None,
    progress: Optional[Callable[[str, str], None]] = None,
    cancel_event: Any = None,
    sender: Optional[Dict[str, str]] = None,
    context_loader: Callable[[List[str], str], Tuple[List[GenerationView], List[LineageView], str]] = rebuild_generation_context,
) -> Dict[str, Any]:
    """
    Run one revise / regenerate action and return ``{"type", "format", "content", "validation"}``.

    Raises RevisionError (never returns invalid content) so callers can keep the previous version.
    """
    dtype_key = (deliverable_type or "").upper()
    dtype = REVISABLE_TYPES.get(dtype_key)
    if dtype is None:
        raise RevisionError(f"Revising a {deliverable_type or 'this'} deliverable is not supported.")
    if action not in ACTIONS:
        raise RevisionError(f"Unknown action '{action}'.")
    if not (original_query or "").strip():
        raise RevisionError("The original request is required.")
    if action == "revise":
        if not (instruction or "").strip():
            raise RevisionError("Please describe how you would like to change it.")
        if not isinstance(current_content, dict) or not current_content:
            raise RevisionError("There is no current draft to revise.")

    def _emit(stage: str, label: str) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelled()
        if progress is not None:
            progress(stage, label)

    _emit("retrieving", "Loading the evidence behind this draft")
    gen_view, lineage_view, industry = context_loader(chunk_ids, original_query)
    if not gen_view:
        raise RevisionError(
            "The evidence used for the original draft is no longer available, so a grounded "
            "revision cannot be produced. Your current draft was kept."
        )

    template = TemplateResolver.resolve(dtype, industry)

    if action == "revise":
        _emit("drafting", f"Revising and validating the {_LABEL.get(dtype, 'draft')}")
        result = run_deliverable_revision(
            deliverable_type=dtype,
            generation_view=gen_view,
            template=template,
            industry=industry,
            instruction=instruction.strip(),
            current_content=current_content,
            original_request=original_query.strip(),
            cancel_event=cancel_event,
        )
    else:
        _emit("drafting", "Writing a fresh version and validating it")
        # The ORIGINAL request drives regeneration â€” never the previously generated output.
        result = run_content_agent(
            deliverable_type=dtype,
            generation_view=gen_view,
            lineage_view=lineage_view,
            template=template,
            query=original_query.strip(),
            industry=industry,
            audience="",
            original_user_instruction=original_query.strip(),
            sender=sender,
        )

    if result.validation_status != "PASS" or not result.content:
        raise RevisionError(
            "The new version did not pass validation, so your current draft was kept.",
            issues=list(result.validation_issues or []),
        )

    return {
        "type": getattr(result, "type", dtype).value,      # a one-pager comes back as its DOCUMENT
        "format": getattr(result, "format", "json"),
        "content": result.content,
        "validation": {"status": "PASS", "issues": []},
    }
