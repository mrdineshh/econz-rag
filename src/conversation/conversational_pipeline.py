"""
src/conversation/conversational_pipeline.py

Phase 7: Conversational Grounded Intelligence — Main Orchestrator

Coordinates multi-turn conversational interactions by combining:
  1. Conversation state management & context sliding window (context_manager.py)
  2. Reference resolution and ambiguity detection (reference_resolver.py)
  3. Query rewriting into standalone retrieval queries (query_rewriter.py)
  4. Authoritative Phase 5 retrieval (retrieve_evidence)
  5. Authoritative Phase 6 grounded generation & validation (generate_grounded_response)
  6. Context persistence (conversation_store.py)

Key Invariants:
  - Phase 5 and Phase 6 are never bypassed or modified.
  - Conversation history is context for query understanding, NOT evidence for claims.
  - Only Phase 5 EvidencePackage establishes factual claims.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

from src.config import cfg
from src.utils import stage_timing

from src.conversation.conversation_models import (
    ConversationResponse,
    ConversationState,
    ConversationTurn,
    ResolvedQuery,
    TurnIntent,
)
from src.conversation.conversation_store import (
    BaseConversationStore,
    get_conversation_store,
)
from src.conversation import email_details as _email
from src.conversation.followup import (
    assistant_text_of,
    build_conversation_context,
    is_analysis_followup,
    is_refinement_request,
    is_subjectless_deliverable_request,
    ordinal_reference,
    refinement_constraint,
    refinement_kind,
    section_for_mention,
    section_for_ordinal,
    word_count,
    previous_answer_turn,
)
from src.storage.deliverable_quota import DeliverableQuotaExceeded
from src.conversation.query_rewriter import rewrite_user_query
from src.conversation.query_understanding_agent import understand_query, QueryCategory
from src.generation.grounded_generation_pipeline import (
    GenerationCancelled,
    deliverable_ready_response,
    generate_grounded_response,
    _chat_response,
    _get_generation_model,
)
from src.attachments.evidence import (
    PASTED_NAME,
    asks_for_deliverable,
    attachment_digest,
    attachments_to_items,
    condensed_request,
    is_pasted_material,
    merge_attachments,
)
from src.generation.capability_ideas import IDEAS_INTENT, find_capability_evidence, ideas_query, related_cases
from src.generation.proposal import PROPOSAL_DELIVERABLE_RULES, mark_as_proposal
from src.generation.render_markdown import _GENERATED_INTENTS, is_generated_use_case, render_sections_markdown
from src.generation.review_guidance import applicable_lessons, corrections_of, guidance_for, mandatory_guidance
from src.generation.scope_gate import (
    ScopeVerdict,
    check_scope,
    keep_relevant,
    needs_scope_check,
    out_of_scope_response as scope_out_of_scope_response,
    asks_for_use_case_from_material,
    wants_new_use_case,
    wants_related_use_cases,
)
from src.retrieval.evidence_from_ids import build_evidence_package
from src.retrieval.query_director import detect_use_case_enumeration
from src.retrieval.retrieval_pipeline import retrieve_evidence, retrieve_evidence_multi_query
from src.context.context_builder import ContextBuilder
from src.context.context_optimizer import ContextOptimizer


# (the search depth and the number of chunks kept for each retrieval mode are settings: cfg.mode_limits, src/config.py)


def _rebuild_evidence(ids: List[str], query: str, state: ConversationState):
    """The evidence of an earlier answer, reloaded by id. Ids of the user's attached files come from the
    conversation's saved attachments; everything else comes from the database."""
    saved = (state.metadata or {}).get("attachments")
    if saved:
        return build_evidence_package(ids, query=query, attachments=saved)
    return build_evidence_package(ids, query=query)


# A verb plus the thing: "create a presentation", "make a deck", "draft an email", "turn it into a one-pager".
_ASKS_FOR_A_DELIVERABLE_RE = re.compile(
    r"\b(make|create|generate|build|draft|prepare|write|produce|give me|turn\b[^.?!]{0,12}\binto)\b[^.?!]{0,40}?"
    r"\b(deck|presentation|ppt|pptx|slides?|e-?mail|document|doc|one[- ]?pager|pitch|report|proposal)\b", re.I)


# Someone who attaches a file and says "go through this document" / "summarise this report" is pointing at the file, not asking
# for a document to be made. Only an ask to make one ("make a deck from this", "I need a one-pager") counts.
_MAKE_SOMETHING_RE = re.compile(
    r"\b(i\s+(?:need|want)|can you (?:do|put together)|put together|convert\b[^.?!]{0,30}\binto)\b", re.I)


_YES_RE = re.compile(r"^\s*(?:yes|yeah|yep|yup|sure|ok(?:ay)?|please|go ahead|do it|sounds good|that would be great|definitely)\b[\s,.!:;-]*", re.I)


_USE_CASE_LABEL_RE = re.compile(r"^\s*\**\s*(?:Challenge|Solution|Outcome)\s*:\s*\**\s*", re.I)


def without_use_case_labels(grounded):
    """
    A summary of the customer's file describes THEIR material, so its lines are not 'Challenge:' / 'Solution:' / 'Outcome:' lines: those are the
    shape of an Econz use case, and "Solution: This document outlines a programme" reads as if Econz were proposing it. The writer's format
    rules add them anyway (asking nicely in the prompt did not stop it), so they are removed here.
    """
    sections = []
    for section in grounded.sections or []:
        claims = [c.model_copy(update={"text": _USE_CASE_LABEL_RE.sub("", c.text or "", count=1) or c.text}) for c in section.claims]
        sections.append(section.model_copy(update={"claims": claims}))
    return grounded.model_copy(update={"sections": sections})


def _composes_a_use_case(plan, retrieval_mode, knowledge_type, query, need) -> bool:
    """Whether the request asks the system to COMPOSE something from the library (so the scope check decides, and may send it to the use-case ideas path), as
    opposed to asking a question the library answers or does not. Earlier: any SYNTHESIS retrieval mode or synthesis knowledge type, which the rule-based
    planner assigns by keywords ("the proposed solution", "optimize"), so an ordinary question about how something works was handled as a request to write a
    new use case. With smart retrieval (SCOPE_GATE_ADVISORY) only an explicit ask to create / design a use case, or a named target domain, counts."""
    if cfg.SCOPE_GATE_ADVISORY and cfg.SCOPE_GATE_EXPLICIT_COMPOSITION and need is not None:
        return bool(cfg.SCOPE_GATE) and (wants_new_use_case(query) or bool(getattr(plan, "target_domain", "")))
    return needs_scope_check(plan, retrieval_mode, knowledge_type, query)


def _asks_to_make_something(user_query: str) -> bool:
    return bool(_ASKS_FOR_A_DELIVERABLE_RE.search(user_query) or _MAKE_SOMETHING_RE.search(user_query))


def _is_deliverable_turn(turn) -> bool:
    """True when the turn's answer is the stub that stands for a deck / email / document ("Your presentation is ready.")."""
    g = getattr(turn, "grounded_response", None)
    sections = getattr(g, "sections", None) or []
    return bool(sections) and getattr(sections[0], "label", "") == "Deliverable"


_MAX_KEPT_DELIVERABLE_CHARS = 60_000      # the same bound the revise endpoint puts on a draft


def _remembered(state: ConversationState) -> Dict[str, Any]:
    """The structured context kept across turns (see _remember_context); {} when there is none yet."""
    return dict((state.metadata or {}).get("context") or {})


def _remember_context(
    state: ConversationState, resolved_query: ResolvedQuery, user_query: str, *, pointed_label: str = "",
    pointed_index: Optional[int] = None, grounded: Any = None, deliverable_types: Optional[List[str]] = None,
    requested_columns: Optional[List[str]] = None, excluded_types: Optional[List[str]] = None, proposal: bool = False,
    deliverable_contents: Optional[Dict[str, Any]] = None,
) -> None:
    """
    What the conversation is about, kept as structure instead of re-read from text: the industry, the use case, the item the
    user picked from a list, the deliverable made, the last instruction, formatting constraints and exclusions, and the
    evidence the last answer used. A new topic starts a fresh context, so nothing from an unrelated conversation is carried over.
    """
    ctx = _remembered(state)
    topic = (resolved_query.standalone_query or "").strip()
    same_topic = bool(ctx.get("topic")) and resolved_query.turn_intent == TurnIntent.CONTINUE_PREVIOUS
    if not same_topic:
        ctx = {}
    ctx["topic"] = topic or ctx.get("topic", "")
    if resolved_query.active_domains:
        ctx["industry"] = resolved_query.active_domains[0]
    sections = [s for s in (getattr(grounded, "sections", None) or []) if getattr(s, "claims", None)]
    if pointed_label:
        ctx["selected_item"] = {"index": pointed_index, "label": pointed_label}
        ctx["use_case"] = pointed_label
    elif len(sections) == 1:
        ctx["use_case"] = sections[0].label
        ctx.pop("selected_item", None)
    elif len(sections) > 1:
        ctx["list_items"] = [s.label for s in sections][:30]
        ctx.pop("selected_item", None)
    if deliverable_types:
        ctx["deliverable"] = {"types": list(deliverable_types), "topic": ctx["topic"], "proposal": bool(proposal)}
        # The finished content itself, so "change slide 3" / "make the email shorter" edits THAT draft instead of writing a new one.
        _kept = {k: v for k, v in (deliverable_contents or {}).items() if isinstance(v, dict) and v}
        if _kept and len(json.dumps(_kept, default=str)) <= _MAX_KEPT_DELIVERABLE_CHARS:
            ctx["deliverable"]["contents"] = _kept
    ctx["last_instruction"] = (user_query or "")[:500]
    if requested_columns:
        ctx["requested_columns"] = list(requested_columns)
    if excluded_types:
        ctx["excluded_types"] = list(excluded_types)
    if grounded is not None and getattr(grounded, "chunk_ids_used", None):
        ctx["evidence_chunk_ids"] = list(grounded.chunk_ids_used)[:40]
    ctx["updated_turn"] = state.turns[-1].turn_id if state.turns else 0
    state.metadata = {**(state.metadata or {}), "context": ctx}


def _may_refer_back(user_query: str, state: ConversationState) -> bool:
    """A SHORT message after an answer can be a follow-up; a fresh long question is not worth a second reading."""
    return previous_answer_turn(state) is not None and not state.pending_email and word_count(user_query) <= 15


def _read_in_context(user_query: str, state: ConversationState):
    """The turn reader's reading when it is available AND confident; None otherwise (then nothing changes)."""
    try:
        from src.conversation import turn_reader
        reading = turn_reader.read_turn(user_query, turn_reader.conversation_digest(state))
    except Exception as exc:
        print(f"[conversation_turn] turn reader unavailable ({type(exc).__name__}: {exc})")
        return None
    if reading.error or reading.confidence < cfg.ROUTING_READER_MIN_CONFIDENCE:
        return None
    return reading


def _try_refine_turn(
    user_query: str,
    state: ConversationState,
    conv_id: str,
    store: BaseConversationStore,
    start_time: float,
    stage: Callable[[str, str], None],
    reading: Any = None,
) -> Optional[ConversationResponse]:
    """
    "Explain that briefly", "summarise it for a CFO", "give me an example": the user wants the
    PREVIOUS answer reworked. Searching again with those words finds unrelated material (the topic
    is not in the sentence), so instead the same evidence is reloaded by id and the answer is
    rewritten for the new request. No retrieval, so it is also faster.

    Returns None (the normal pipeline then runs) when this is not a refinement or anything needed
    for it is unavailable — it never degrades into a wrong answer.
    """
    prev = previous_answer_turn(state)
    if prev is None:
        return None
    if _is_deliverable_turn(prev):
        # The last "answer" is the stub for a deck / email / document: there is no text to rework. A request about it
        # (shorter, another audience ...) is a revision of the deliverable, handled by the deliverable path.
        return None
    if _ASKS_FOR_A_DELIVERABLE_RE.search(user_query):
        # "Create a presentation on the second one" points at an item, but it asks for a DECK, not for more text about it:
        # the deliverable path builds it (from that item's own evidence).
        return None
    prior_standalone = prev.resolved_query.standalone_query or ""
    pointed = None
    _ord = ordinal_reference(user_query)
    if _ord is not None:
        pointed = section_for_ordinal(prev, _ord)
    if pointed is None and reading is not None and reading.act == "detail" and reading.item_index:
        pointed = section_for_ordinal(prev, reading.item_index)        # the model worked out which item ("the quick one")
    if pointed is None:
        pointed = section_for_mention(prev, user_query)       # named by its title instead of its position
    _prior_blob = f"{assistant_text_of(prev, 3000)} {prior_standalone}"
    _reader_says_follow_up = reading is not None and reading.act in ("rework", "detail", "analysis")
    if _reader_says_follow_up and state.turns and state.turns[-1] is not prev and not _POINTS_BACK_RE.search(user_query):
        # A greeting or a refusal came after that answer, and this message points at nothing ("give me some use cases"). The reader's
        # guess that it reworks the answer from before the greeting is not enough: it is a new question.
        _reader_says_follow_up = False
    if _reader_says_follow_up and pointed is None and not _POINTS_BACK_RE.search(user_query):
        # The reader's reading is checked, not trusted blindly: a follow-up points at the last answer ("the second one", "that", "shorter"),
        # or only uses words the answer already has. One that names a subject the answer never mentioned is a new question that must
        # be searched ("what does the healthcare one pager cover" after an answer about sales deals).
        from src.conversation.followup import introduces_new_subject as _new_subject
        _is_new = False
        if reading is not None and reading.act == "analysis":
            # (a choosing / comparing question is full of new evaluative words: only a library name the answer lacks makes it a new question)
            try:
                from src.conversation import query_vocab as _qv
                from src.retrieval.query_plan import entities_in_library as _names
                _is_new = any(n.lower() not in _prior_blob.lower() for n in _names([user_query], [], _qv.get_vocabulary()))
            except Exception:
                _is_new = False
        else:
            _is_new = _new_subject(user_query, _prior_blob)
        if _is_new:
            print("[conversation_turn] the reader called this a follow-up, but it names a subject the last answer does not: searched as a new question")
            _reader_says_follow_up = False
    if pointed is None and not (_reader_says_follow_up or is_refinement_request(user_query, _prior_blob)
                                or is_analysis_followup(user_query, _prior_blob)):
        return None

    def _kind() -> str:
        """What kind of rework: the keyword rules first; the reader's reading fills in what they cannot tell."""
        kind = refinement_kind(user_query)
        if kind != "other" or reading is None:
            return kind
        if reading.act == "analysis":
            return "analysis"
        return {"short": "shorter", "long": "longer"}.get(reading.length or "", "other")

    # "tell me more about the second one": work from that item's own evidence, not the whole answer's.
    ask = user_query
    ids = list(prev.grounded_response.chunk_ids_used)
    if pointed is not None:
        own = [c for cl in pointed.claims for c in (cl.chunk_ids or [])]
        ids = list(dict.fromkeys(own)) or ids
        if getattr(prev.grounded_response, "intent", "") == IDEAS_INTENT:
            ask = (f"Describe the idea '{pointed.label}' in more detail: the goal, the existing capability behind it, how it "
                   "would apply, and the next step. Use only what the evidence says about the capability; do not invent "
                   "roles, figures, methods or results.")
        else:
            ask = (f"Describe '{pointed.label}' in more detail: its challenge, its solution and its outcome." if cfg.ANSWER_STYLE == "legacy" else
                   f"Explain '{pointed.label}' in more detail: what it is, the problem it addresses, how it works as far as the evidence says, and what it delivers.")
        prior_standalone = pointed.label

    # (Related library chunks are not added to an answer built from the user's own file: they are unrelated to it.)
    if _kind() == "longer" and not any(i.startswith("ATT-") for i in ids):
        # Elaborating needs MORE material than the first answer used: add the best-matching related chunks
        # (same industry scope) so the longer answer is richer and still fully sourced.
        try:
            plan0 = getattr(prev.resolved_query, "retrieval_plan", None)
            topic = (pointed.label if pointed is not None else (prev.grounded_response.sections[0].label if prev.grounded_response.sections else "")) or prior_standalone
            extra_filters = dict(getattr(plan0, "structured_filters", None) or {})
            extra_filters.pop("doc_type", None)
            more = retrieve_evidence(query=f"{topic} {prior_standalone}".strip(), filters=extra_filters or None, top_k=20, top_n=6)
            # Only more of the SAME documents. Search neighbours from other documents are not about this use case
            # (seen live: "more on readmission risk" pulled in a banking churn document).
            _base = _rebuild_evidence(ids, prior_standalone, state)
            _same_docs = {i.document_id for i in (_base.items if _base is not None else [])}
            ids = list(dict.fromkeys(ids + [i.chunk_id for i in more.items if i.document_id in _same_docs]))[:12]
        except Exception as exc:
            print(f"[conversation_turn] elaborate: could not add related evidence ({exc})")

    try:
        pkg = _rebuild_evidence(ids, prior_standalone, state)
    except Exception as exc:  # evidence gone or database unavailable: use the normal path
        print(f"[conversation_turn] refine: evidence unavailable ({exc}); using normal pipeline.")
        return None
    if pkg is None:
        return None

    stage("generating", "Reworking my previous answer")
    kind = _kind()
    prev_words = word_count(assistant_text_of(prev, 6000))

    def _answer_words(g) -> int:
        return sum(word_count(c.text) for s in (g.sections or []) for c in s.claims)

    def _rework(strict: bool):
        hint = refinement_constraint(kind, prev_words, strict)
        return generate_grounded_response(
            query=f"{ask}\n\n{hint}" if hint else ask,
            evidence_package=pkg,
            knowledge_type="",
            target_industry="",
            conversation_context=build_conversation_context(state),
            answer_mode="refine",
        )

    grounded = _rework(strict=False)
    if kind == "shorter" and not (grounded.error or grounded.out_of_scope) and grounded.sections:
        # "Shorter" has to be checkable: if it did not get meaningfully shorter, one stricter attempt.
        if _answer_words(grounded) > 0.7 * max(prev_words, 1):
            retry = _rework(strict=True)
            if retry.sections and not retry.error and _answer_words(retry) < _answer_words(grounded):
                grounded = retry
    if grounded.error or grounded.out_of_scope or not grounded.sections:
        return None

    # The rework is the same kind of answer as the one it reworks. A library answer stays a library answer (its
    # extra explanation gets the short "explains beyond the documents" note, not a "generated use case" warning),
    # and a generated answer or a set of ideas stays marked as such.
    _inherited = {"generated": is_generated_use_case(prev.grounded_response)}
    if getattr(prev.grounded_response, "intent", "") == IDEAS_INTENT:
        _inherited["intent"] = IDEAS_INTENT
        _inherited["related_cases"] = list(getattr(prev.grounded_response, "related_cases", None) or [])   # still related to the same cases
    grounded = grounded.model_copy(update=_inherited)

    plan = getattr(prev.resolved_query, "retrieval_plan", None)
    try:
        from dataclasses import replace as _replace
        # a "brief" follow-up to a list answer must not get the list's completeness appendix again
        plan = _replace(plan, completeness_required=False) if plan is not None else None
    except Exception:
        pass

    resolved = ResolvedQuery(
        original_user_query=user_query,
        standalone_query=prior_standalone or user_query,
        turn_intent=TurnIntent.CONTINUE_PREVIOUS,
        resolved_references=[],
        active_domains=state.active_domains,
        active_entities=state.active_entities,
        is_clarification_needed=False,
        is_context_reset=False,
        retrieval_plan=plan,
    )
    turn_id = _next_turn_id(state)
    state.turns.append(ConversationTurn(
        turn_id=turn_id, user_query=user_query, resolved_query=resolved, grounded_response=grounded,
    ))
    state.last_chunk_ids = grounded.chunk_ids_used or list(prev.grounded_response.chunk_ids_used)
    state.last_turn_intent = TurnIntent.CONTINUE_PREVIOUS
    _pointed_index = None
    if pointed is not None:
        _labels = [s.label for s in prev.grounded_response.sections if s.claims]
        _pointed_index = (_labels.index(pointed.label) + 1) if pointed.label in _labels else None
    _remember_context(state, resolved, user_query, pointed_label=(pointed.label if pointed is not None else ""),
                      pointed_index=_pointed_index, grounded=grounded)
    store.save_state(state)
    return ConversationResponse(
        conversation_id=conv_id,
        turn_id=turn_id,
        user_query=user_query,
        resolved_query=resolved,
        grounded_response=grounded,
        evidence_package=pkg,
        clarification_needed=False,
        clarification_message=None,
        context_reset=False,
        total_latency_ms=round((time.perf_counter() - start_time) * 1000.0, 2),
        error="",
        deliverables=None,
        route="detail" if pointed is not None else ("analysis" if kind == "analysis" else "rework"),
    )


# A pronoun or phrase that points back at what was just discussed.
_POINTS_BACK_RE = re.compile(r"\b(it|this|that|these|those|them|the above|the same|same)\b", re.I)

# "on the same", "this use case", "based on our conversation": the request points back at the discussion.
_REFERS_BACK_RE = re.compile(
    r"\b(the same|same (use case|topic|one|thing|client)|this (use case|topic|solution|client|one|conversation)|"
    r"that (use case|topic|solution|client)|these (use cases|points|solutions)|those (use cases|points|solutions)|"
    r"above|previous(ly)?|earlier|our (conversation|chat|discussion)|the conversation|based on (it|them|this|that))\b",
    re.I,
)


def _visible_type(dtype):
    """One-pagers are delivered as documents, so a failed one-pager must be reported as one too."""
    from src.generation.content_agent.models import DeliverableType as _DT
    return _DT.DOCUMENT if dtype in (_DT.ONE_PAGER, _DT.ONE_SLIDE) else dtype


def _next_turn_id(state: ConversationState) -> int:
    """1-based id that stays unique even after old turns were trimmed from the stored state."""
    return (state.turns[-1].turn_id + 1) if state.turns else 1


def process_conversation_turn(
    user_query: str,
    conversation_id: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
    top_k: int = 5,
    top_n: int = 5,
    store: Optional[BaseConversationStore] = None,
    embedder_fn: Optional[Any] = None,
    reranker: Optional[Any] = None,
    progress: Optional[Callable[[str, str], None]] = None,
    on_delta: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[Any] = None,
    sender: Optional[Dict[str, str]] = None,
    attachments: Optional[List[Dict[str, str]]] = None,
    quota: Optional[Any] = None,
) -> ConversationResponse:
    """
    Executes a single conversational turn (see _process_conversation_turn_unlocked).

    `quota` (optional): the user's daily allowance of new presentations and documents (src/storage/deliverable_quota.UserQuota).
    A NEW one takes a slot before any model call and raises DeliverableQuotaExceeded when none is left; an edit to the deliverable just
    made is free.

    Turns of the SAME conversation are serialised: the turn reads the stored state, works for
    seconds, then writes it back, so two concurrent requests would otherwise lose one turn.
    """
    # Timing only observes: which stage the turn spent its time in, and every model call it made.
    from src.utils import resilience
    if not resilience.request_id():          # the server sets it per request; a direct call gets its own
        resilience.new_request_id()
    stage_timing.start_trace()
    stage_timing.mark_stage("setup")
    response: Optional[ConversationResponse] = None
    try:
        active_store = store or get_conversation_store()
        conv_id = conversation_id or f"conv_{uuid.uuid4().hex[:12]}"
        shadow = _start_shadow_reading(user_query, active_store, conv_id)
        stage_timing.mark_stage("queued")             # waiting for this conversation's earlier turn, if any
        with active_store.lock(conv_id):
            stage_timing.mark_stage("starting")
            response = _process_conversation_turn_unlocked(
                user_query=user_query,
                conversation_id=conv_id,
                filters=filters,
                top_k=top_k,
                top_n=top_n,
                store=active_store,
                embedder_fn=embedder_fn,
                reranker=reranker,
                progress=progress,
                on_delta=on_delta,
                cancel_event=cancel_event,
                sender=sender,
                attachments=attachments,
                quota=quota,
            )
        _finish_shadow_reading(shadow, user_query, response)
        return response
    finally:
        if response is not None:
            try:
                from src.conversation import turn_reader as _tr
                stage_timing.note("route", _tr.route_of(response))
                stage_timing.note("evidence_basis", getattr(getattr(response, "grounded_response", None), "evidence_basis", "") or "")
            except Exception:
                pass
        stage_timing.note("profile", cfg.RAG_PROFILE or "default")
        _trace = stage_timing.finish_trace()
        if response is not None:
            response.trace = _trace
        _log_turn_trace(_trace)


def _log_turn_trace(trace: Dict[str, Any]) -> None:
    """One log line per turn so latency can be read from the production logs (no prompt or answer text)."""
    if not trace:
        return
    try:
        import json as _json
        from src.utils import resilience
        print(f"[turn_trace] id={resilience.request_id() or '-'} " + _json.dumps(trace, separators=(",", ":")))
    except Exception:
        pass


def _start_shadow_reading(user_query: str, store: BaseConversationStore, conv_id: str):
    """
    Shadow mode (TURN_READER_SHADOW): read the turn with the new reader in a background thread while the
    real pipeline runs. It changes nothing; _finish_shadow_reading only logs how the two compare.
    """
    if not cfg.TURN_READER_SHADOW:
        return None
    try:
        import threading
        from src.conversation import turn_reader

        digest = turn_reader.conversation_digest(store.get_state(conv_id) or ConversationState(conversation_id=conv_id))
        box: Dict[str, Any] = {}
        thread = threading.Thread(target=lambda: box.__setitem__("reading", turn_reader.read_turn(user_query, digest)), daemon=True)
        thread.start()
        return thread, box
    except Exception as exc:
        print(f"[turn_reader] shadow start failed ({type(exc).__name__}: {exc})")
        return None


def _finish_shadow_reading(shadow, user_query: str, response: ConversationResponse) -> None:
    if shadow is None:
        return
    try:
        import json as _json
        from src.conversation import turn_reader

        thread, box = shadow
        thread.join(timeout=2.0)
        reading = box.get("reading")
        route = turn_reader.route_of(response)
        record = {
            "message": user_query[:200], "route": route,
            "reading": reading.as_dict() if reading else None,
            "agree": bool(reading and turn_reader.agrees(reading, route)),
        }
        print(f"[turn_reader] {_json.dumps(record, ensure_ascii=False)}")
        if cfg.TURN_READER_LOG:
            with open(cfg.TURN_READER_LOG, "a", encoding="utf-8") as fh:
                fh.write(_json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:                      # observation must never break a turn
        print(f"[turn_reader] shadow log failed ({type(exc).__name__}: {exc})")


def _process_conversation_turn_unlocked(
    user_query: str,
    conversation_id: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
    top_k: int = 5,
    top_n: int = 5,
    store: Optional[BaseConversationStore] = None,
    embedder_fn: Optional[Any] = None,
    reranker: Optional[Any] = None,
    progress: Optional[Callable[[str, str], None]] = None,
    on_delta: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[Any] = None,
    sender: Optional[Dict[str, str]] = None,
    attachments: Optional[List[Dict[str, str]]] = None,
    quota: Optional[Any] = None,
) -> ConversationResponse:
    """
    Executes a single conversational turn in a multi-turn interaction.

    Args:
        user_query: The incoming raw query string from the user.
        conversation_id: Optional conversation ID. If None, a new conversation is started.
        filters: Optional structured metadata filters for Phase 5 retrieval.
        top_k: Number of candidates to retrieve from Qdrant.
        top_n: Final ranked evidence chunks to hydrate and return.
        store: Optional BaseConversationStore instance (defaults to global store).
        embedder_fn: Optional embedding function override for retrieval testing.
        reranker: Optional reranker instance for Phase 5.
        progress: Optional ``(stage, label)`` callback fired as the turn moves through the
            real pipeline stages. Purely observational — it never alters behaviour.
        on_delta: Optional callback receiving model text fragments. Only CHAT turns
            (free text, no post-generation validation) stream; grounded answers and
            deliverables are validated after generation and are returned whole.
        cancel_event: Optional ``threading.Event``; when set the turn aborts with
            GenerationCancelled before any state is saved for it.

    Returns:
        ConversationResponse containing the grounded response, resolved query, and state details.
    """
    start_time = time.perf_counter()

    if not user_query or not user_query.strip():
        raise ValueError("User query cannot be empty.")

    def _stage(stage: str, label: str) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelled()
        stage_timing.mark_stage(stage)
        if progress is not None:
            progress(stage, label)

    active_store = store or get_conversation_store()
    conv_id = conversation_id or f"conv_{uuid.uuid4().hex[:12]}"

    # ── Step 1: Load or Initialize State ──────────────────────────────────────
    state = active_store.get_state(conv_id)
    if state is None:
        state = ConversationState(conversation_id=conv_id)

    # ── Step 1a: an email request waiting for recipient details ───────────────────
    # The previous turn asked who the email is for. This message is the answer: merge it into the
    # saved request and carry on as if the original request had arrived with those details.
    email_details: Optional[Dict[str, Any]] = None
    if state.pending_email:
        _pending, state.pending_email = state.pending_email, None
        _reply = _email.extract_email_details(user_query, build_conversation_context(state), mode="reply")
        if _reply.get("is_answer", True):
            email_details = _email.merge(_pending.get("details") or {}, _reply)
            user_query = _pending.get("request") or user_query
        # else: an unrelated message; the pending request is dropped and the message handled normally

    # ── Step 1a+: material the user attached (documents, slides, images, messages) ──────
    # It becomes evidence further down. Understanding the request sees only a NEUTRAL note that something
    # was attached ("this" then has a referent), never the file names or text: a ".pptx" name or the
    # word "presentation" inside a deck would otherwise be read as a request for a presentation. The
    # material's topic is added to the retrieval query afterwards (see Step 2b++).
    # A long block of text typed or pasted into the message is material too (a program description, an email, a brief),
    # not a question. It is treated exactly like an attached file, so it is never refused as "outside the library"
    # or fact-checked as if the assistant had claimed it. Only the start and end of it go to query understanding.
    _pasted = False
    if not attachments and is_pasted_material(user_query):
        attachments = [{"name": PASTED_NAME, "text": user_query}]
        _pasted = True
        print(f"[conversation_turn] long message ({len(user_query)} chars) treated as pasted material")
    _fresh_attachments = bool(attachments_to_items(attachments)) if attachments else False
    if _fresh_attachments:
        # New material replaces whatever was attached earlier. It is kept with the conversation so that
        # follow-ups ("make it shorter", "now a one-pager on this") are built from it too.
        state.metadata = {**(state.metadata or {}), "attachments": [dict(a) for a in attachments]}

    # The last answer offered to find what Econz could pitch for the attached file. A "yes" (or "yes, for the vice chancellor") is the
    # reply to that offer: the file comes with it, and the message becomes the request it agreed to (before any "rework the last answer").
    _offer_open = bool((state.metadata or {}).pop("attachment_offer", False)) if state.metadata else False
    _accepted_offer = False
    _saved_for_offer = (state.metadata or {}).get("attachments") or []
    if _offer_open and not _fresh_attachments and _saved_for_offer and word_count(user_query) <= 30 and _YES_RE.match(user_query):
        _extra = _YES_RE.sub("", user_query, count=1).strip(" ,.;:-")
        user_query = ("Find me relevant use cases for this material, and say what we can pitch for it"
                      + (f". Extra detail from the user: {_extra}" if _extra else ""))
        attachments, _fresh_attachments, _accepted_offer = _saved_for_offer, True, True
        print(f"[conversation_turn] the user accepted the offer to look for what to pitch for {len(attachments)} attached file(s)")

    # ── Step 1a++: "Prepare a sales pitch" right after a use-case answer is about THAT use case ──────
    # A request for a pitch / email / deck that names no topic of its own, right after an answer, can only mean "about that".
    # Searched as the literal words, "sales pitch use cases" finds the AI Sales Research Assistant and the pitch is written about
    # selling, not about the use case just discussed. Said as "...for this use case" it takes the existing path that carries the
    # topic and keeps the evidence the answer used.
    if not _fresh_attachments:
        _just_answered = previous_answer_turn(state)
        _just_answered_sections = [s for s in (getattr(getattr(_just_answered, "grounded_response", None), "sections", None) or [])
                                   if getattr(s, "claims", None)]
        if _just_answered_sections and is_subjectless_deliverable_request(user_query) and not _REFERS_BACK_RE.search(user_query):
            _core = re.sub(r"\s+use[\s-]?cases?\s*$", "", user_query.strip().rstrip(".!? "), flags=re.I)
            print(f"[conversation_turn] a request with no topic of its own, after an answer: read as '{_core} for this use case'")
            user_query = f"{_core} for this use case"

    # ── Step 1b: refinement of the previous answer ("explain that briefly") ──────
    # (not when something was just attached: that is new material, not a change to the last answer)
    _refined = None if _fresh_attachments else _try_refine_turn(user_query, state, conv_id, active_store, start_time, _stage)
    if _refined is not None:
        return _refined

    # A second opinion for a SHORT message after an answer, where the keyword rules for follow-ups found nothing. The
    # model-based turn reader reads it with the conversation (measured on eval/understanding_gold.json: 38/38 against 33/36 for
    # the routing alone). It acts only when confident; otherwise, or on any failure, the steps below run exactly as before.
    _reading = None
    _deliverable_revision = False
    _last_deliverable = _remembered(state).get("deliverable") if _is_deliverable_turn(previous_answer_turn(state)) else None
    if not _fresh_attachments and cfg.ROUTING_READER and _may_refer_back(user_query, state):
        _stage("understanding", "Reading your message in context")
        _reading = _read_in_context(user_query, state)
        if _reading is not None and _reading.act in ("rework", "detail", "analysis") and not _last_deliverable:
            _refined = _try_refine_turn(user_query, state, conv_id, active_store, start_time, _stage, reading=_reading)
            if _refined is not None:
                return _refined
    if _last_deliverable and not _fresh_attachments:
        # "Make it more suitable for a plant manager" / "shorter" right after a deck: change the DECK, not its stub text.
        _prev_for_rule = previous_answer_turn(state)
        _revision_by_rules = is_refinement_request(user_query, f"{assistant_text_of(_prev_for_rule, 3000)}")
        _revision_by_reader = _reading is not None and _reading.act == "rework"
        _deliverable_revision = bool(_revision_by_rules or _revision_by_reader)

    # A short follow-up that points back ("tell me more about it", "a one-pager on this") keeps working
    # from the material attached earlier. A fresh question that points at nothing does not.
    _saved_attachments = (state.metadata or {}).get("attachments") or []
    if not _fresh_attachments and _saved_attachments and _POINTS_BACK_RE.search(user_query) and word_count(user_query) <= 14:
        attachments = _saved_attachments
        print(f"[conversation_turn] follow-up reuses {len(attachments)} earlier attachment(s)")

    _att_items = attachments_to_items(attachments) if attachments else []
    _understood_query = user_query
    if _att_items:
        _understood_query = (
            f"{condensed_request(user_query) if _pasted else user_query}"
            f"\n\n(The user attached {len(attachments)} file(s) holding the material this refers to.)"
        )

    # ── Step 2a: Query Intelligence (CHAT/DELIVERABLE/RAG detection) ────────────
    # Run FIRST — before the expensive query rewrite — so CHAT exits immediately
    # and DELIVERABLE signals are captured to wire into the retrieval plan.
    _prior_standalone = state.last_standalone_query or ""
    if not _prior_standalone and state.turns:
        for _t in reversed(state.turns):
            if (_t.resolved_query and _t.resolved_query.standalone_query
                    and _t.resolved_query.turn_intent not in (TurnIntent.CHAT, TurnIntent.CLARIFICATION_NEEDED)):
                _prior_standalone = _t.resolved_query.standalone_query
                break

    _history = [
        {
            "user_query": t.user_query,
            "standalone_query": t.resolved_query.standalone_query,
            "assistant_text": assistant_text_of(t, 500),   # lets "the second one" / "that" be resolved
            # a question the assistant put to the user: the next message is the answer to it
            "assistant_asked": (t.resolved_query.clarification_prompt or "")
            if t.resolved_query.is_clarification_needed else "",
        }
        for t in state.turns[-cfg.QUERY_UNDERSTANDING_HISTORY_POOL:]
    ]
    # A question about a file that has just been attached is about that file. The topic of the earlier chat must not be folded into it
    # ("which industry does this document align with" was answered about the remote patient monitoring deck made a turn before).
    _about_the_file = bool(_att_items) and _fresh_attachments and not _asks_to_make_something(user_query)
    _offer_next_step = _about_the_file and not _accepted_offer       # (once accepted, the answer is the pitch itself: no second offer)
    _rewrite_state = state
    if _about_the_file:
        _history, _prior_standalone = [], ""
        _rewrite_state = state.model_copy(update={"turns": [], "last_standalone_query": None})
    _paging_state = (state.metadata or {}).get("list_paging")     # a long list shown in pieces, if any
    if _history and _paging_state:
        from src.conversation.list_paging import paging_hint
        _history[-1]["list_shown"] = paging_hint(_paging_state)
    _stage("understanding", "Understanding your request")
    _understanding = understand_query(_understood_query, _history, _prior_standalone)
    # The material to work from is attached, so the request is complete: it is never small talk and never
    # needs "which industry?" (the language model, which cannot see the files, otherwise asks exactly that).
    if _att_items and _understanding.category in (QueryCategory.CHAT, QueryCategory.CLARIFICATION):
        from dataclasses import replace as _replace_understanding
        print(f"[conversation_turn] attachments present: {_understanding.category.value} -> RAG_QUERY")
        _understanding = _replace_understanding(
            _understanding, category=QueryCategory.RAG_QUERY, standalone_query=user_query,
            chat_response="", confidence=0.5,
        )

    # The turn reader's confident reading corrects what the understanding step missed on a follow-up: a revision of the last
    # deck / email / document, or a request for one ("make it a pitch for the CFO") that was read as a plain question.
    _deliverable_categories = (QueryCategory.DELIVERABLE, QueryCategory.DELIVERABLE_FOLLOWUP)
    if _understanding.category not in _deliverable_categories and not _att_items:
        from dataclasses import replace as _replace_reading
        if _deliverable_revision:
            _types = list((_last_deliverable or {}).get("types") or []) or ["PRESENTATION"]
            _topic = (_last_deliverable or {}).get("topic") or _prior_standalone or _understanding.standalone_query
            print(f"[conversation_turn] a change to the last deliverable ({_types}): {_understanding.category.value} -> DELIVERABLE_FOLLOWUP")
            _understanding = _replace_reading(
                _understanding, category=QueryCategory.DELIVERABLE_FOLLOWUP, standalone_query=_topic,
                deliverable_type=_types[0], deliverable_types=_types, chat_response="",
                confidence=max(_understanding.confidence, _reading.confidence if _reading else 0.8),
                source="turn_reader" if _reading else "rules",
            )
        elif _reading is not None and _reading.act == "deliverable" and _reading.deliverables:
            print(f"[conversation_turn] the reader sees a request for {_reading.deliverables}: {_understanding.category.value} -> DELIVERABLE")
            _understanding = _replace_reading(
                _understanding,
                category=QueryCategory.DELIVERABLE_FOLLOWUP if _prior_standalone else QueryCategory.DELIVERABLE,
                standalone_query=_reading.standalone_query or _prior_standalone or _understanding.standalone_query,
                deliverable_type=_reading.deliverables[0], deliverable_types=list(_reading.deliverables), chat_response="",
                confidence=max(_understanding.confidence, _reading.confidence), source="turn_reader",
            )

    # Pasted material is full of words like "brief" or "proposal". Unless the person asks for a deck, email or document
    # in their own words, it is a request to work with the material, not to produce a deliverable.
    if _pasted and _understanding.category in (QueryCategory.DELIVERABLE, QueryCategory.DELIVERABLE_FOLLOWUP) \
            and not asks_for_deliverable(user_query):
        from dataclasses import replace as _replace_understanding
        print(f"[conversation_turn] pasted material mentions a deliverable but does not ask for one: {_understanding.category.value} -> RAG_QUERY")
        _understanding = _replace_understanding(
            _understanding, category=QueryCategory.RAG_QUERY, standalone_query=user_query, deliverable_type="",
            deliverable_types=[], chat_response="", confidence=0.5,
        )

    # ── Smart retrieval: read what the person needs (see need_reader.py) ──────
    # Not for attached or pasted material, a change to the last deliverable or the next page of a list: those are
    # about something already in hand, not a new search.
    _need = None
    if (
        cfg.SMART_RETRIEVAL
        and _understanding.category in (QueryCategory.RAG_QUERY, QueryCategory.DELIVERABLE, QueryCategory.DELIVERABLE_FOLLOWUP)
        and not (_att_items or _pasted or _deliverable_revision or getattr(_understanding, "continues_list", False))
        and not getattr(state, "pending_email", None)         # the reply to "who is the email for?" is an answer, not a new request
        and getattr(_understanding, "source", "") != "capability_question_library"
    ):
        from src.conversation import need_reader
        # the understanding call already said what is needed when it could; only otherwise is the need read separately
        _need = getattr(_understanding, "need", None) or need_reader.read_need(_understood_query, _history)
        if _need is not None:
            print(f"[need_reader] {need_reader.trace_line(_need)}")
            if not _need.write_request and _understanding.category != QueryCategory.RAG_QUERY:
                from dataclasses import replace as _replace_need
                _understanding = _replace_need(
                    _understanding, category=QueryCategory.RAG_QUERY, standalone_query=_need.need,
                    deliverable_type="", deliverable_types=[], chat_response="",
                )

    # ── CHAT early-exit: skip ALL retrieval & generation ──────────────────────
    # Use ADK's pre-generated chat_response directly — avoids a second Gemini call.
    if _understanding.category == QueryCategory.CHAT:
        model_name = _get_generation_model()

        # Build conversation history for stateful CHAT responses
        chat_history = []
        # A fixed answer (small talk, "what can you do") is used as written, not re-written by the model from history.
        if cfg.ENABLE_CHAT_HISTORY and getattr(_understanding, "source", "") not in ("capability_question",):
            for t in state.turns[-cfg.CHAT_HISTORY_WINDOW:]:
                asst_text = assistant_text_of(t, cfg.HISTORY_MAX_CHARS_PER_TURN)
                chat_history.append({
                    "user_query": t.user_query,
                    "assistant_text": asst_text,
                })

        _stage("generating", "Writing a reply")
        if _understanding.chat_response:
            chat_resp = _chat_response(
                user_query, model_name,
                prefill=_understanding.chat_response,
                history=chat_history,
                on_delta=on_delta,
                cancel_event=cancel_event,
            )
        else:
            chat_resp = _chat_response(
                user_query, model_name, history=chat_history,
                on_delta=on_delta, cancel_event=cancel_event,
            )
        turn_id = _next_turn_id(state)
        chat_resolved = ResolvedQuery(
            original_user_query=user_query,
            standalone_query=user_query,
            turn_intent=TurnIntent.CHAT,
            resolved_references=[],
            active_domains=state.active_domains,
            active_entities=state.active_entities,
            is_clarification_needed=False,
            is_context_reset=False,
        )
        chat_turn = ConversationTurn(
            turn_id=turn_id,
            user_query=user_query,
            resolved_query=chat_resolved,
            grounded_response=chat_resp,
        )
        state.turns.append(chat_turn)
        state.last_turn_intent = TurnIntent.CHAT
        active_store.save_state(state)
        total_latency = (time.perf_counter() - start_time) * 1000.0
        return ConversationResponse(
            conversation_id=conv_id,
            turn_id=turn_id,
            user_query=user_query,
            resolved_query=chat_resolved,
            grounded_response=chat_resp,
            evidence_package=None,
            clarification_needed=False,
            clarification_message=None,
            context_reset=False,
            total_latency_ms=round(total_latency, 2),
            error="",
            deliverables=None,
        )

    # ── The request cannot be acted on even with the history: ask ONE specific question ──────
    if _understanding.category == QueryCategory.CLARIFICATION and (_understanding.chat_response or "").strip():
        turn_id = _next_turn_id(state)
        _q_resolved = ResolvedQuery(
            original_user_query=user_query, standalone_query=user_query, turn_intent=TurnIntent.CLARIFICATION_NEEDED,
            resolved_references=[], active_domains=state.active_domains, active_entities=state.active_entities,
            is_clarification_needed=True, clarification_prompt=_understanding.chat_response.strip(), is_context_reset=False,
        )
        state.turns.append(ConversationTurn(turn_id=turn_id, user_query=user_query, resolved_query=_q_resolved, grounded_response=None))
        state.last_turn_intent = TurnIntent.CLARIFICATION_NEEDED
        active_store.save_state(state)
        return ConversationResponse(
            conversation_id=conv_id, turn_id=turn_id, user_query=user_query, resolved_query=_q_resolved,
            grounded_response=None, evidence_package=None, clarification_needed=True,
            clarification_message=_understanding.chat_response.strip(), context_reset=False,
            total_latency_ms=round((time.perf_counter() - start_time) * 1000.0, 2), error="",
        )

    # ── Step 2b: Contextual Query Rewriting & Reference Resolution ───────────
    resolved_query = rewrite_user_query(_understood_query, _rewrite_state)
    if _att_items and resolved_query.is_clarification_needed:
        # "this" refers to the attached material, so there is nothing ambiguous to ask about
        resolved_query = resolved_query.model_copy(update={
            "is_clarification_needed": False, "clarification_prompt": None, "turn_intent": TurnIntent.NEW_QUERY,
        })

    # ── Step 2b+: Forward ADK intelligence into resolved_query ────────────────
    # ADK's standalone_query is better resolved (typos fixed, acronyms expanded,
    # pronouns resolved via conversation history). Use it when ADK has high confidence
    # AND the rewriter produced no resolution (no pronoun resolution occurred).
    if (
        _understanding.standalone_query
        and _understanding.confidence >= 0.8
        and _understanding.category == QueryCategory.RAG_QUERY
        and not resolved_query.resolved_references  # rewriter didn't resolve pronouns
    ):
        resolved_query = resolved_query.model_copy(
            update={"standalone_query": _understanding.standalone_query}
        )
        print(
            f"[conversation_turn] ADK standalone override: "
            f"'{_understanding.standalone_query[:70]}' (confidence={_understanding.confidence})"
        )

    # ── Step 2b++: the attached material's topic joins the retrieval query ──────────
    # Intent and deliverable detection have already run on the user's own words. From here on the query is
    # what is searched for and what the answer is written to, so it carries the topic of the material.
    if _att_items:
        _topic = attachment_digest(attachments, limit=300)
        resolved_query = resolved_query.model_copy(update={
            "original_user_query": user_query,
            "standalone_query": f"{resolved_query.standalone_query}\n\nAttached material: {_topic}",
        })
        _plan_queries = getattr(getattr(resolved_query, "retrieval_plan", None), "search_queries", None)
        if isinstance(_plan_queries, list):
            _plan_queries.append(_topic)             # also search the library for the material's own topic
        if not _asks_to_make_something(user_query):
            # "this document" names the attachment; it is a question about it, not a request to produce a document.
            _dl_intent = getattr(getattr(resolved_query, "retrieval_plan", None), "deliverable_intent", None)
            if _dl_intent is not None and getattr(_dl_intent, "has_deliverable", False):
                from src.generation.content_agent.models import DeliverableIntent as _DI
                print(f"[conversation_turn] attachments present, no request to make anything: not a {_dl_intent.deliverable_type.value} request")
                resolved_query.retrieval_plan.deliverable_intent = _DI(original_user_instruction=user_query)
            if _understanding.category in (QueryCategory.DELIVERABLE, QueryCategory.DELIVERABLE_FOLLOWUP):
                from dataclasses import replace as _replace_att
                _understanding = _replace_att(_understanding, category=QueryCategory.RAG_QUERY, deliverable_type="", deliverable_types=[])

    # ── The user asks for the next part of a long list: same topic, same plan, next page ──────
    _continuing_list = bool(
        getattr(_understanding, "continues_list", False)
        and _paging_state and _paging_state.get("next_offset") is not None and _paging_state.get("query")
    )
    if _continuing_list:
        from src.retrieval.query_director import direct_query as _list_plan
        resolved_query = resolved_query.model_copy(update={"standalone_query": _paging_state["query"]})
        resolved_query.retrieval_plan = _list_plan(_paging_state["query"])

    # ── Step 2c: Wire ADK deliverable signal into retrieval plan ──────────────
    # When understand_query classifies as DELIVERABLE or DELIVERABLE_FOLLOWUP,
    # its detected deliverable_type must be injected into resolved_query's plan.
    # This is the critical bridge that was missing — without it, content_agent
    # never runs and no PPTX is generated.
    from src.conversation.query_understanding_agent import QueryCategory as _QC
    _is_deliverable = _understanding.category in (
        _QC.DELIVERABLE, _QC.DELIVERABLE_FOLLOWUP
    )
    if _is_deliverable and _understanding.deliverable_type:
        try:
            from src.generation.content_agent.deliverable_classifier import classify_deliverable_intent
            from src.generation.content_agent.models import DeliverableType, DeliverableIntent
            from src.retrieval.query_director import direct_query

            # Use the ADK-detected standalone topic for retrieval
            _retrieval_topic = (
                _understanding.standalone_query
                or _prior_standalone
                or resolved_query.standalone_query
            )
            # If the rewriter already set up a plan (e.g. pure deliverable follow-up),
            # keep it; otherwise build one from the ADK topic.
            if resolved_query.retrieval_plan is None:
                _plan = direct_query(_retrieval_topic)
                resolved_query.retrieval_plan = _plan
                # Also fix standalone_query to the topic (not the deliverable phrase)
                if _understanding.standalone_query:
                    resolved_query = resolved_query.model_copy(
                        update={"standalone_query": _retrieval_topic}
                    )

            # Classify deliverable intent from query (rule-based + LLM fallback)
            _d_intent = classify_deliverable_intent(user_query)

            # ── Multi-deliverable merge ──────────────────────────────────────
            # ADK's deliverable_types may have caught multi-type requests
            # (e.g. "presentation and document") that the single-pass rule
            # classifier misses. Merge them when ADK found more types.
            _adk_types_raw = _understanding.deliverable_types or []
            if _adk_types_raw:
                _adk_dt_objects = []
                for _t in _adk_types_raw:
                    try:
                        _adk_dt_objects.append(DeliverableType(_t.upper()))
                    except (ValueError, AttributeError):
                        pass
                # "pitch deck" is the sales pitch: a model that read "deck" as slides must not add a presentation.
                if re.search(r"pitch[\s-]*deck", user_query, re.I) and not re.search(
                    r"\b(presentation|slides?|ppt|pptx|powerpoint)\b", user_query, re.I
                ):
                    _adk_dt_objects = [t for t in _adk_dt_objects if t != DeliverableType.PRESENTATION]
                    _d_intent_types = [t for t in _d_intent.all_types if t != DeliverableType.PRESENTATION]
                    if not _adk_dt_objects and _d_intent_types:
                        _adk_dt_objects = _d_intent_types
                # When the language model itself decided the request, its types are the decision: the
                # keyword classifier is consulted only for what the user asked NOT to make.
                _model_decided = getattr(_understanding, "source", "") == "adk_agent"
                if _adk_dt_objects and (_model_decided or len(_adk_dt_objects) >= len(_d_intent.all_types)):
                    # ADK found at least as many types — merge while preserving all
                    # classifier constraint fields. Excluded types must not be reintroduced.
                    _excl = _d_intent.excluded_types or []
                    _merged = [t for t in _adk_dt_objects if t not in _excl]
                    if _merged:
                        _d_intent = DeliverableIntent(
                            deliverable_type=_merged[0],
                            deliverable_types=_merged,
                            deliverable_confidence=max(
                                _d_intent.deliverable_confidence,
                                _understanding.confidence,
                            ),
                            clarification_needed=_d_intent.clarification_needed,
                            excluded_types=_excl,
                            original_user_instruction=(
                                _d_intent.original_user_instruction or user_query
                            ),
                            requested_columns=_d_intent.requested_columns,
                        )
                        print(
                            f"[conversation_turn] ADK multi-deliverable merged: "
                            f"types={[t.value for t in _merged]} | "
                            f"excluded={[t.value for t in _excl]}"
                        )

            resolved_query.retrieval_plan.deliverable_intent = _d_intent
            print(
                f"[conversation_turn] ADK deliverable wired: "
                f"types={[t.value for t in _d_intent.all_types]} | "
                f"topic='{_retrieval_topic[:60]}' | "
                f"has_deliverable={_d_intent.has_deliverable}"
            )
        except Exception as _e:
            print(f"[conversation_turn] Deliverable wiring warning: {_e}")

    # A question about the KINDS of material the library holds ("what types of emails can be written") was decided in
    # understanding to be a library lookup. The words "email" / "pitch" in it must not make the rewriter or the director read
    # it as a request to draft one (that produced the recipient form and "Your pitch is ready").
    if getattr(_understanding, "source", "") == "capability_question_library" and resolved_query.retrieval_plan is not None:
        from src.generation.content_agent.models import DeliverableType as _DT, DeliverableIntent as _DI
        resolved_query.retrieval_plan.deliverable_intent = _DI(
            deliverable_type=_DT.NONE, deliverable_types=[], deliverable_confidence=1.0, clarification_needed=False,
            excluded_types=[], original_user_instruction=user_query, requested_columns=[],
        )
        resolved_query = resolved_query.model_copy(update={"is_clarification_needed": False, "clarification_prompt": None})

    # ── Step 3: Handle Explicit Context Reset ─────────────────────────────────
    if resolved_query.is_context_reset:
        # Clear prior turns and prior context
        state.turns = []
        if state.metadata:
            state.metadata.pop("attachments", None)        # a fresh start forgets the earlier files too
        state.active_domains = resolved_query.active_domains
        state.active_entities = resolved_query.active_entities
        state.last_standalone_query = resolved_query.standalone_query
        state.last_chunk_ids = []
        state.last_turn_intent = TurnIntent.CONTEXT_RESET

    # ── Step 4: Handle Ambiguous References / Clarification Requests ──────────
    if resolved_query.is_clarification_needed:
        total_latency = (time.perf_counter() - start_time) * 1000.0
        turn_id = _next_turn_id(state)
        
        # Record clarification turn in state
        clarification_turn = ConversationTurn(
            turn_id=turn_id,
            user_query=user_query,
            resolved_query=resolved_query,
            grounded_response=None,
        )
        state.turns.append(clarification_turn)
        state.last_turn_intent = TurnIntent.CLARIFICATION_NEEDED
        active_store.save_state(state)

        return ConversationResponse(
            conversation_id=conv_id,
            turn_id=turn_id,
            user_query=user_query,
            resolved_query=resolved_query,
            grounded_response=None,
            evidence_package=None,
            clarification_needed=True,
            clarification_message=resolved_query.clarification_prompt,
            context_reset=False,
            total_latency_ms=round(total_latency, 2),
            error="",
        )

    # The search is for the need that was read, and nothing is written unless it was asked for. (Before the email step,
    # so that "an app that can send mails" is never asked who the email is for.)
    if _need is not None:
        need_reader.apply_to_plan(resolved_query.retrieval_plan, _need)
        # The searches: the person's own question first and weightiest; other searches only when the question is ambiguous or asks for
        # several things, each one kept on the question's subject (src/retrieval/query_plan.py).
        from src.conversation import query_vocab as _query_vocab
        from src.retrieval import query_plan as _query_plan
        _search = _query_plan.build_query_plan(
            original=getattr(_understanding, "corrected_query", "") or user_query,
            standalone=getattr(_understanding, "standalone_query", "") or _need.need,
            need=_need, entities=getattr(_understanding, "entities", None), confidence=getattr(_understanding, "confidence", 1.0),
            vocab=_query_vocab.get_vocabulary(),
        )
        print(f"[query_plan] {json.dumps(_search.trace(), ensure_ascii=False)}")
        # (the searches, their weights, the drift check, the entity terms and what every chunk is judged against: one place, shared with the benchmark)
        _query_plan.configure_plan(resolved_query.retrieval_plan, _search, _need, getattr(_understanding, "entities", None))
        # Two roles, kept apart: the person's own question leads the SEARCH and its ranking (above). What is handed to the coverage
        # check and to the writer of the answer is the understood need: a bare word such as "pharmacovigilance" made the writer explain
        # the term in general instead of drawing on the library, and the answer was then refused as not backed by it.
        resolved_query = resolved_query.model_copy(update={"standalone_query": _need.need})

    # ── Step 4b: an email needs a recipient: ask for what is missing instead of inventing it ──────
    _email_dt = getattr(getattr(getattr(resolved_query, "retrieval_plan", None), "deliverable_intent", None), "all_types", None) or []
    if any(getattr(t, "value", t) == "EMAIL" for t in _email_dt):
        if email_details is None:
            _stage("understanding", "Checking who the email is for")
            email_details = _email.extract_email_details(user_query, build_conversation_context(state))
        if _email.needs_followup(email_details):
            turn_id = _next_turn_id(state)
            _ask = _email.followup_message(email_details)
            state.pending_email = {"request": user_query, "details": email_details}
            state.turns.append(ConversationTurn(
                turn_id=turn_id, user_query=user_query, resolved_query=resolved_query, grounded_response=None,
            ))
            state.last_turn_intent = TurnIntent.CLARIFICATION_NEEDED
            active_store.save_state(state)
            return ConversationResponse(
                conversation_id=conv_id, turn_id=turn_id, user_query=user_query, resolved_query=resolved_query,
                grounded_response=None, evidence_package=None, clarification_needed=True,
                clarification_message=_ask, context_reset=False,
                total_latency_ms=round((time.perf_counter() - start_time) * 1000.0, 2), error="",
            )

    # ── Step 5: Phase 5 Retrieval ─────────────────────────────────────────────
    # Always query Phase 5 using the de-contextualized standalone query
    _stage("retrieving", "Searching the knowledge base")
    plan = getattr(resolved_query, "retrieval_plan", None)
    if _pasted and plan is not None and getattr(getattr(plan, "deliverable_intent", None), "has_deliverable", False) \
            and not asks_for_deliverable(user_query):
        # the planner's rules saw "brief" or "proposal" inside the pasted text: that is not a request for a document
        print("[conversation_turn] pasted text only mentions a deliverable: not producing one")
        plan.deliverable_intent = None
    retrieval_filters = dict(filters) if filters else {}
    retrieval_mode = "SEMANTIC"
    completeness_required = False
    knowledge_type = ""

    if plan:
        if plan.target_industry and "industry" not in retrieval_filters:
            retrieval_filters["industry"] = plan.target_industry
        retrieval_mode = plan.retrieval_mode
        completeness_required = plan.completeness_required
        knowledge_type = getattr(plan, "knowledge_type", "")
        # SYNTHESIS: no industry filter — retrieve broadly across KB
        if retrieval_mode == "SYNTHESIS":
            retrieval_filters = {}
    elif "industry" not in retrieval_filters and len(resolved_query.active_domains) == 1:
        if resolved_query.turn_intent in (TurnIntent.DOMAIN_SWITCH, TurnIntent.NEW_QUERY, TurnIntent.TOPIC_FOLLOWUP):
            retrieval_filters["industry"] = resolved_query.active_domains[0]

    # ── ADK industry fallback: use ADK-detected industries when plan/domains both miss ──
    # The ADK expands acronyms and synonyms giving it better industry detection than
    # the rule-based plan builder. Use its result when no industry filter is set yet.
    if (
        "industry" not in retrieval_filters
        and _understanding.active_industries
        and retrieval_mode != "SYNTHESIS"
    ):
        retrieval_filters["industry"] = _understanding.active_industries[0]
        print(
            f"[conversation_turn] ADK industry fallback applied: "
            f"industry='{_understanding.active_industries[0]}'"
        )

    # Smart retrieval: no rule or guess may narrow the search. Only a filter the caller passed, or an industry the
    # person themselves limited the question to, applies.
    if _need is not None:
        retrieval_filters = dict(filters) if filters else {}
        if _need.industry_only:
            retrieval_filters.setdefault("industry", _need.industry_only)

    # Derive intent-aware top_k / top_n from the plan mode (caller params are overridden
    # by plan mode when the plan provides higher-precision guidance)
    plan_mode = retrieval_mode if retrieval_mode else "SEMANTIC"
    default_top_k, default_top_n = cfg.mode_limits(plan_mode, (top_k, top_n))
    eff_top_k = max(top_k, default_top_k)
    eff_top_n = max(top_n, default_top_n)

    # Decide between single-query and multi-query retrieval
    use_multi_query = (
        plan is not None
        and bool(getattr(plan, "search_queries", None))
        # (smart retrieval: even a single search goes this way, so that it is the person's own question that is searched and weighed)
        and (len(plan.search_queries) > 1 or bool(getattr(plan, "query_weights", None)))
        and retrieval_mode not in ("FILTERED_LIST",)
    )

    if use_multi_query:
        from src.retrieval.adaptive import retrieve_adaptive
        evidence_pkg = retrieve_adaptive(
            retrieve_evidence_multi_query,
            queries=plan.search_queries,
            filters=retrieval_filters if retrieval_filters else None,
            top_k=eff_top_k,
            top_n=eff_top_n,
            plan=plan,
            retrieval_mode=retrieval_mode,
            completeness_required=completeness_required,
            embedder_fn=embedder_fn,
            reranker=reranker,
        )
    else:
        evidence_pkg = retrieve_evidence(
            query=resolved_query.standalone_query,
            filters=retrieval_filters if retrieval_filters else None,
            top_k=eff_top_k,
            top_n=eff_top_n,
            plan=plan,
            retrieval_mode=retrieval_mode,
            completeness_required=completeness_required,
            embedder_fn=embedder_fn,
            reranker=reranker,
        )

    # An industry named in the question is a reading of it, and a reading can be wrong ("a client from the banking sector asks how we
    # handle contract renewals" is about contracts, and the fitting solution is built for another sector). When the industry-limited
    # search leaves part of the question uncovered, the whole library is searched too and whichever covers more is kept.
    if _need is not None and _need.industry_only and not (filters and "industry" in filters):
        _narrow = evidence_pkg.selection or {}
        if True:   # always compared: a wrong industry limit leaves no gap to notice, only weaker evidence
            _wide_filters = {k: v for k, v in retrieval_filters.items() if k != "industry"}
            # The whole-library pass searches by what the solution must DO (the capabilities, phrased without a sector), because the
            # phrasings used above name the industry and would pull the same documents again.
            import copy as _copy
            _wide_plan = _copy.copy(plan)
            _wide_texts = list(dict.fromkeys(_need.capabilities or [])) or list(plan.search_queries)
            _wide_texts = [getattr(_search, "primary", "") or user_query] + [t for t in ([_need.core_question] + _wide_texts) if t]
            _wide_plan.search_queries = _wide_texts
            _wide_plan.query_weights = [1.0] + [0.7] * (len(_wide_texts) - 1)
            _wide_plan.query_roles = ["original"] + ["capability"] * (len(_wide_texts) - 1)
            _wide_plan.target_industries = []
            _wide_plan.structured_filters = None       # (the retrieval would otherwise apply the plan's own industry filter again)
            _wide_plan.entity_terms = []               # (the sector named as background must not boost its own documents either)
            if isinstance(getattr(plan, "relevance", None), dict):
                _wide_plan.relevance = {**plan.relevance, "entities": []}
            _wide_args = dict(filters=_wide_filters or None, top_k=eff_top_k, top_n=eff_top_n, plan=_wide_plan, retrieval_mode=retrieval_mode,
                              completeness_required=completeness_required, embedder_fn=embedder_fn, reranker=reranker)
            try:
                _wide = retrieve_evidence_multi_query(queries=_wide_plan.search_queries, **_wide_args)
                _ws = _wide.selection or {}
                _narrow_gaps = len(_narrow.get("uncovered_parts") or []) + (3 if _narrow.get("insufficient") else 0)
                _wide_gaps = len(_ws.get("uncovered_parts") or []) + (3 if _ws.get("insufficient") else 0)
                print(f"[conversation_turn] industry-limited search left gaps={_narrow_gaps} best={_narrow.get('best_relevance')}; "
                      f"whole-library search gaps={_wide_gaps} best={_ws.get('best_relevance')}")
                if _wide_gaps < _narrow_gaps or (_wide_gaps == _narrow_gaps and (_ws.get("best_relevance") or 0) > (_narrow.get("best_relevance") or 0) + 0.05):
                    evidence_pkg, retrieval_filters = _wide, _wide_filters
                    # The sector was background, not a limit: the coverage check and the writer judge the question without it.
                    if _need.core_question:
                        resolved_query = resolved_query.model_copy(update={"standalone_query": _need.core_question})
            except Exception as _exc:  # noqa: BLE001 — the industry-limited result is still usable
                print(f"[conversation_turn] whole-library search failed ({type(_exc).__name__}); keeping the industry-limited result")

    # Asked for use cases but the plan was a broad / semantic one: the use-case documents themselves are
    # the answer, yet long use-case chunks embed less sharply than short overview chunks and can be
    # outranked. Add the best-matching chunks of doc_type "use-cases" (same industry scope) ahead.
    if (
        retrieval_mode != "FILTERED_LIST"
        and detect_use_case_enumeration(user_query)
        and not any(getattr(i, "doc_type", "") == "use-cases" for i in evidence_pkg.items[:3])
    ):
        try:
            _uc_filters = dict(retrieval_filters)
            _uc_filters["doc_type"] = "use-cases"
            _uc_pkg = retrieve_evidence(
                query=resolved_query.standalone_query,
                filters=_uc_filters,
                top_k=60, top_n=30,
                plan=None, retrieval_mode="SEMANTIC", completeness_required=False,
                embedder_fn=embedder_fn, reranker=reranker,
            )
            if _uc_pkg.final_count > 0:
                _have = {i.chunk_id for i in _uc_pkg.items}
                evidence_pkg = evidence_pkg.model_copy(update={}) if hasattr(evidence_pkg, "model_copy") else evidence_pkg
                _merged_items = list(_uc_pkg.items) + [i for i in evidence_pkg.items if i.chunk_id not in _have]
                from dataclasses import replace as _dc_replace
                evidence_pkg = _dc_replace(
                    evidence_pkg, items=_merged_items, final_count=len(_merged_items),
                    source_chunk_ids=[i.chunk_id for i in _merged_items],
                )
                print(f"[conversation_turn] use-case supplement: +{_uc_pkg.final_count} use-case chunk(s)")
        except Exception as _uc_exc:
            print(f"[conversation_turn] use-case supplement skipped ({_uc_exc})")

    # "...on the same", "turn this into a deck": the request is about what was just discussed. Keep that
    # answer's own evidence first and add the fresh search results, so the deliverable cannot drift to
    # a different topic.
    # A deliverable built on a generated answer, a set of ideas or the user's own file is a PROPOSAL: it keeps only
    # that answer's evidence (a fresh search would pull in unrelated library use cases) and says so.
    _proposal_basis = False
    _evidence_vetted = False      # the evidence is the previous answer's (already checked), not a fresh search
    _wants_deliverable =getattr(getattr(plan, "deliverable_intent", None), "has_deliverable", False)
    _prev_for_deliverable = previous_answer_turn(state) if _wants_deliverable else None
    # (The stub answer of a deck is all "derived", so its own status says nothing: a deck is a proposal only if it was made as one.)
    _prev_is_proposal = bool(_prev_for_deliverable is not None and (
        (bool((_last_deliverable or {}).get("proposal")) if _is_deliverable_turn(_prev_for_deliverable)
         else is_generated_use_case(_prev_for_deliverable.grounded_response))
        or any(i.startswith("ATT-") for i in _prev_for_deliverable.grounded_response.chunk_ids_used)
    ))
    # "Create a presentation on the second one" / on an item named by its title: the deck is about THAT item, so it is built
    # from that item's own evidence and the choice is remembered (not the whole list's evidence plus a fresh search).
    _pointed_for_deliverable = None
    if _wants_deliverable and _prev_for_deliverable is not None and not _is_deliverable_turn(_prev_for_deliverable):
        _ordinal_asked = ordinal_reference(user_query)
        _pointed_for_deliverable = (
            section_for_ordinal(_prev_for_deliverable, _ordinal_asked) if _ordinal_asked is not None else None
        ) or section_for_mention(_prev_for_deliverable, user_query, require_verb=False)
    if _wants_deliverable and (
        _REFERS_BACK_RE.search(user_query)
        or (_prev_is_proposal and resolved_query.turn_intent == TurnIntent.CONTINUE_PREVIOUS)
        or _deliverable_revision
        or _pointed_for_deliverable is not None
    ):
        _prev = _prev_for_deliverable
        if _prev is not None:
            try:
                _prev_ids = list(_prev.grounded_response.chunk_ids_used)
                if _pointed_for_deliverable is not None:
                    _own_ids = [c for cl in _pointed_for_deliverable.claims for c in (cl.chunk_ids or [])]
                    _prev_ids = list(dict.fromkeys(_own_ids)) or _prev_ids
                    resolved_query = resolved_query.model_copy(update={"standalone_query": _pointed_for_deliverable.label})
                _new_ids = [i.chunk_id for i in evidence_pkg.items if i.chunk_id not in _prev_ids]
                if _pointed_for_deliverable is not None or _deliverable_revision:
                    _new_ids = []          # about that one item / the same deck: nothing from a fresh search is added
                if _prev_is_proposal:
                    _new_ids = []      # a proposal or the user's own file: add no unrelated library chunks
                    _proposal_basis = True
                _merged = _rebuild_evidence(
                    _prev_ids + _new_ids[:max(eff_top_n, 5)], resolved_query.standalone_query, state,
                )
                if _merged is not None:
                    print(f"[conversation_turn] deliverable keeps {len(_prev_ids)} chunk(s) from the previous answer + {len(_merged.items) - len(_prev_ids)} new")
                    evidence_pkg = _merged
                    _evidence_vetted = True
            except Exception as _exc:
                print(f"[conversation_turn] could not merge previous evidence ({_exc}); using the new search only")

    print(
        f"[conversation_turn] Turn {state.get_turn_count() + 1} | "
        f"Raw: '{user_query}' -> Standalone: '{resolved_query.standalone_query}' | "
        f"Intent: {resolved_query.turn_intent.value} | "
        f"Mode: {retrieval_mode} | Completeness: {completeness_required} | "
        f"knowledge_type: {knowledge_type!r} | multi_query: {use_multi_query} | "
        f"Filters: {retrieval_filters} | "
        f"Retrieved: {evidence_pkg.final_count} chunks from {len(set(item.document_id for item in evidence_pkg.items))} docs"
    )

    # Evidence Recovery: when SYNTHESIS retrieval yields zero results, retry
    # with a broader semantic-only pass (no industry filter) using the standalone
    # query. Recovers cross-domain evidence that was missed on the first pass.
    if (
        evidence_pkg.final_count == 0
        and retrieval_mode == "SYNTHESIS"
        and resolved_query.standalone_query
    ):
        print("[conversation_turn] Synthesis retrieval returned 0 results; attempting broad recovery pass.")
        try:
            _recovery_pkg = retrieve_evidence(
                query=resolved_query.standalone_query,
                filters=None,
                top_k=eff_top_k,
                top_n=eff_top_n,
                plan=plan,
                retrieval_mode="SEMANTIC",
                completeness_required=False,
                embedder_fn=embedder_fn,
                reranker=reranker,
            )
            if _recovery_pkg.final_count > 0:
                evidence_pkg = _recovery_pkg
                print(
                    f"[conversation_turn] Recovery pass succeeded: "
                    f"{evidence_pkg.final_count} chunks recovered."
                )
        except Exception as _rec_exc:
            print(f"[conversation_turn] Recovery pass error (ignored): {_rec_exc}")

    try:
        _sel = getattr(evidence_pkg, "selection", None) or {}
        if _sel:
            stage_timing.note("relevance", {"selected": _sel.get("selected"), "insufficient": bool(_sel.get("insufficient")),
                                            "best": _sel.get("best_relevance"), "uncovered_parts": len(_sel.get("uncovered_parts") or [])})
            if (_sel.get("adaptive") or {}).get("expanded") is not None:
                stage_timing.note("adaptive_retrieval", {k: _sel["adaptive"].get(k) for k in ("expanded", "used", "reason") if k in _sel["adaptive"]})
    except Exception:
        pass

    # ── Scope gate: a request that would be composed from the library must be covered by it ──
    # Retrieval returns its nearest chunks however unrelated. Without this check a new topic got a
    # "use case" stitched from unrelated documents. Deliverables that build on the previous answer
    # are exempt (their evidence was already vetted).
    _scope_refusal = None
    _ideas_mode = False        # True: the answer is IDEAS built from capabilities, not a use case from the library
    _judged_covered = False    # smart retrieval: the scope gate found documents that cover the need
    _gate_always_ran = False   # whether the gate would have run without smart retrieval (only then is the evidence trimmed)
    _ideas_related: list = []  # the library cases those ideas were related to (title, industry, the job each would do)
    _gen_query = resolved_query.standalone_query     # what the answer is written to (ideas add the capability mapping)
    _plan_deliverable = getattr(getattr(plan, "deliverable_intent", None), "has_deliverable", False)

    # Evidence expansion (capability_ideas.find_capability_evidence) widens the PHRASING and the depth of the search, never its scope: every
    # search goes through the same retrieval as all others (its published-only rule included) with the caller's own filters and the limit the
    # person stated themselves ("only banking use cases"). Attachments are the user's own material and never join a library search.
    _expansion_filters = dict(filters) if filters else {}
    if _need is not None and getattr(_need, "industry_only", ""):
        _expansion_filters.setdefault("industry", _need.industry_only)
    _expansion_trace: list = []

    def _library_search(query):
        return retrieve_evidence(
            query=query, filters=_expansion_filters or None, top_k=30, top_n=5, plan=None, retrieval_mode="SEMANTIC",
            completeness_required=False, embedder_fn=embedder_fn, reranker=reranker,
        )

    def _expand(request, seed_package=None):
        """The staged search for related and distributed evidence: (package, CapabilityMatch); the package is None when it is insufficient."""
        _stage("searching", "Looking for existing capabilities that could apply")
        extra: dict = {}
        if seed_package is not None:
            extra["seed_package"] = seed_package
        if _need is not None and getattr(_need, "capabilities", None):
            # the need was already read: its capabilities are the searches, and it is not read a second time
            extra["plan"] = (getattr(_need, "need", "") or request,
                             list(dict.fromkeys([*_need.capabilities, *(getattr(_need, "search_queries", None) or [])]))[:6], True)
        result = find_capability_evidence(request, search=_library_search, **extra)
        _expansion_trace[:] = list(getattr(result[1], "stages", []) or [])
        stage_timing.note("expansion", getattr(result[1], "support", "") or getattr(result[1], "verdict", ""))
        return result

    if _att_items:
        # The user supplied the subject themselves, so nothing is refused: the use case is built from
        # their material. Library documents are used only when the gate finds them relevant to it
        # (and none if it cannot tell), so unrelated library content cannot leak into the answer.
        _kept_library_docs: set = set()
        _asked_text = " ".join([t.user_query for t in state.turns[-2:]] + [condensed_request(user_query)])
        _asked_related = wants_related_use_cases(_asked_text)
        # "Create a use case around this": the system does not write a new use case from material. It looks for what the library already
        # holds that relates to the material (use cases, then capabilities), exactly as for "find me a relevant use case".
        _asked_create = wants_new_use_case(condensed_request(user_query))
        # ANY ask for a use case with a file attached is "what does the library have for this" (see scope_gate.asks_for_use_case_from_material):
        # otherwise "can i get a use case for this" fell through and a use case was written from the customer's file alone.
        _asked_related = _asked_related or _asked_create or asks_for_use_case_from_material(condensed_request(user_query))
        _scope = None
        if evidence_pkg.final_count > 0:
            _stage("checking", "Checking which library content relates to your material")
            # A request to create a use case is checked as "which existing library content relates to this material" (what is
            # carried out), not as "is a NEW use case covered", which the word "create" makes the check answer "no" to.
            _scope_ask = ("find existing use cases relevant to this material"
                          if (_asked_create and not wants_related_use_cases(_asked_text)) else resolved_query.standalone_query)
            _scope = check_scope(
                _scope_ask, evidence_pkg.items, context=attachment_digest(attachments),
            )
            print(f"[conversation_turn] scope gate (with attachments): {_scope.verdict} | {_scope.reasoning}")
            stage_timing.note("scope_gate", _scope.verdict)
            # Only content that directly covers the material is kept. "Adjacent" library text is dropped here:
            # beside the user's own subject it gets pasted in with its original wording and misapplied.
            if _scope.verdict == "COVERED":
                _kept_library_docs = set(_scope.relevant_doc_ids)
                if _asked_create:
                    _ideas_mode = True          # shown as ideas from what the library holds (labelled, with the related cases), not as a use case
            elif _scope.verdict == "ADJACENT" and _scope.relevant_doc_ids and _asked_related:
                # "Find me a relevant use case" for the user's material: the library's use cases for the same kind of
                # setting (for example universities for a campus programme) are exactly what was asked for. They are
                # offered as related ideas, never as a use case for the user's own subject.
                _kept_library_docs = set(_scope.relevant_doc_ids)
                _ideas_mode = True
        if _asked_related and cfg.CAPABILITY_IDEAS and not _kept_library_docs:
            # They asked for relevant use cases and no document is about their subject: look for capabilities Econz
            # has that could serve what their material is about. Without this the answer was a summary of their own text.
            _stage("searching", "Looking for existing capabilities that could apply")
            # "Create a use case around this" is searched exactly like "find me relevant use cases for this": the word "create" must not
            # make the check stricter (measured: the same material found ideas when asked to find, and nothing when asked to create).
            _cap_ask = ("find me existing use cases and capabilities that are relevant to this material"
                        if (_asked_create and not wants_related_use_cases(_asked_text)) else _asked_text)
            _cap_pkg, _cap_match = find_capability_evidence(
                f"The user shared this material: {attachment_digest(attachments, limit=700)}\n"
                f"The user asked: {_cap_ask}",
                search=_library_search,
            )
            print(f"[conversation_turn] capability search (with material): {_cap_match.verdict} {_cap_match.relevant_doc_ids} | {_cap_match.reasoning}")
            if _cap_pkg is not None:
                evidence_pkg, _kept_library_docs, _ideas_mode = _cap_pkg, set(_cap_match.relevant_doc_ids), True
                _gen_query = ideas_query(resolved_query.standalone_query, _cap_pkg, _cap_match)
                _ideas_related = related_cases(_cap_match, _cap_pkg)
            else:
                # Nothing relates: say so. Never answer "find relevant use cases" with a summary of their own text.
                _scope_refusal = scope_out_of_scope_response(
                    resolved_query.standalone_query,
                    _scope or ScopeVerdict("NONE", reasoning="no related library content"),
                    message=cfg.MATERIAL_NO_RELATED_MESSAGE,
                )
        elif _asked_create and not _kept_library_docs:
            # (the capability search is switched off) there is nothing to relate the material to, and no use case is written from it
            _scope_refusal = scope_out_of_scope_response(
                resolved_query.standalone_query,
                _scope or ScopeVerdict("NONE", reasoning="no related library content"),
                message=cfg.MATERIAL_NO_RELATED_MESSAGE,
            )
        evidence_pkg = merge_attachments(evidence_pkg, _att_items, _kept_library_docs)
        print(
            f"[conversation_turn] evidence = {len(_att_items)} attachment chunk(s) + "
            f"{evidence_pkg.final_count - len(_att_items)} library chunk(s)"
        )
    elif (
        evidence_pkg.final_count > 0
        and (
            # a deck, email or document on a NEW topic is checked like an answer is. One that builds on the
            # previous answer's evidence was already vetted.
            (_plan_deliverable and not _evidence_vetted)
            # (smart retrieval: every search is judged, by this one check; a complete list is left whole)
            or (not _plan_deliverable and ((_need is not None and not completeness_required)
                                           or _composes_a_use_case(plan, retrieval_mode, knowledge_type, user_query, _need)))
        )
    ):
        _stage("checking", "Checking the library covers this topic")
        _gate_always_ran = bool(_plan_deliverable and not _evidence_vetted) or (
            not _plan_deliverable and _composes_a_use_case(plan, retrieval_mode, knowledge_type, user_query, _need))
        _scope = check_scope(resolved_query.standalone_query, evidence_pkg.items)
        print(f"[conversation_turn] scope gate: {_scope.verdict} | {_scope.reasoning}")
        stage_timing.note("scope_gate", _scope.verdict)
        if _plan_deliverable and (_scope.out_of_scope or _scope.verdict == "ADJACENT"):       # (the gate's first reading: expand before refusing)
            # Nothing in the library covers it directly. A deck, email or document is shared with customers, so it is built only from a topic
            # the library covers, from ideas the user has already seen and kept ("make a deck on this" after the ideas), or, now, from
            # related capabilities that the expanded evidence SUPPORTS: then it is built as a PROPOSAL and marked as one. When the evidence is
            # insufficient even after expanding, there is no deck: a deck of stretched or invented content is worse than none.
            _deliv_pkg, _deliv_match = None, None
            if cfg.EXPANSION_FOR_DELIVERABLES and cfg.CAPABILITY_IDEAS:
                _deliv_pkg, _deliv_match = _expand(
                    resolved_query.standalone_query,
                    seed_package=keep_relevant(evidence_pkg, _scope) if _scope.verdict == "ADJACENT" else None,
                )
                print(f"[conversation_turn] capability search (deliverable): {_deliv_match.support} {_deliv_match.relevant_doc_ids} | {_deliv_match.reasoning}")
            if _deliv_pkg is not None:
                evidence_pkg, _ideas_mode, _proposal_basis = _deliv_pkg, True, True
                _gen_query = ideas_query(resolved_query.standalone_query, _deliv_pkg, _deliv_match)
                _ideas_related = related_cases(_deliv_match, _deliv_pkg)
            else:
                _scope_refusal = scope_out_of_scope_response(
                    resolved_query.standalone_query, _scope, message=cfg.DELIVERABLE_OUT_OF_SCOPE_MESSAGE,
                )
        elif (cfg.SCOPE_GATE_ADVISORY and not _plan_deliverable and not _gate_always_ran and _scope.verdict in ("ADJACENT", "NONE")):
            # An ordinary question (not a request to compose a use case, and not a deliverable) that the gate only saw because smart retrieval judges every
            # search. The gate advises; it does not decide. The documents it names are kept (ADJACENT), and the question is answered from what was retrieved,
            # the writer saying what the library does not hold. It is refused only when relevance selection ALSO found nothing usable: sending it into the
            # use-case 'ideas' path, or refusing it as "outside the use-case library", threw away questions that were half answerable.
            _selection = getattr(evidence_pkg, "selection", None) or {}
            _nothing_usable = bool(_selection.get("insufficient"))
            stage_timing.note("scope_gate_advisory", {"verdict": _scope.verdict, "nothing_usable": _nothing_usable})
            if _nothing_usable:
                _scope_refusal = scope_out_of_scope_response(resolved_query.standalone_query, _scope, message=cfg.LOOKUP_NOT_FOUND_MESSAGE)
        elif _scope.out_of_scope:
            # No use case for this topic. Econz may still have a CAPABILITY that does the same job elsewhere:
            # look for those and offer them as clearly labelled ideas. Decline only when none genuinely fits.
            _ideas_pkg = None
            if cfg.CAPABILITY_IDEAS:
                _stage("searching", "Looking for existing capabilities that could apply")
                # The rewrite can drop the goal ("wants to plan launch schedules" becomes "AI for launch schedule
                # planning"), so the capability search also sees the user's own words.
                _own_words = " ".join(user_query.split())
                _cap_request = (
                    resolved_query.standalone_query
                    if (not _own_words or len(_own_words) > 400 or _own_words == resolved_query.standalone_query)
                    else f"{_own_words} (rewritten: {resolved_query.standalone_query})"
                )
                _ideas_pkg, _capabilities = _expand(_cap_request)
                print(
                    f"[conversation_turn] capability search: {_capabilities.verdict} "
                    f"{_capabilities.relevant_doc_ids} | {_capabilities.reasoning}"
                )
            if _ideas_pkg is not None:
                evidence_pkg, _ideas_mode = _ideas_pkg, True
                _gen_query = ideas_query(resolved_query.standalone_query, _ideas_pkg, _capabilities)
                _ideas_related = related_cases(_capabilities, _ideas_pkg)
            elif cfg.CAPABILITY_IDEAS and _capabilities.verdict == "UNCLEAR":
                # a topic was named but no goal: ask what to achieve (ideas would need a made-up need)
                _scope_refusal = scope_out_of_scope_response(
                    resolved_query.standalone_query, _scope, message=cfg.NEED_UNCLEAR_MESSAGE,
                )
            else:
                _scope_refusal = scope_out_of_scope_response(resolved_query.standalone_query, _scope)
        elif _scope.verdict == "COVERED":
            # Evidence is trimmed to the documents the gate named only where it always was. A question the gate used to skip
            # (a list of use cases) keeps its full evidence: trimmed to two or three chunks, the writer pads the list and the
            # answer is then refused as composed.
            _a_list_of_use_cases = detect_use_case_enumeration(user_query) or detect_use_case_enumeration(resolved_query.standalone_query)
            _gate_advises = bool(cfg.SCOPE_GATE_ADVISORY and not _plan_deliverable and not _gate_always_ran)     # (see SCOPE_GATE_ADVISORY)
            if _gate_advises:
                # relevance selection (a semantic ranker over the whole pool, with part and entity coverage) already chose this evidence: a second, language-model
                # filter on top of it dropped good chunks (the IT technical overview and use case, both labelled supporting, were cut in favour of other documents)
                stage_timing.note("scope_gate_trim", "skipped")
            elif _need is None or _gate_always_ran or not _a_list_of_use_cases:
                evidence_pkg = keep_relevant(evidence_pkg, _scope)
            _judged_covered = _need is not None
        elif _scope.verdict == "ADJACENT":
            # no document covers the topic directly, but some hold a capability that fits: ideas, not a use case. The related documents are
            # kept, and the evidence is expanded around them (the parts of the request they leave uncovered, documents the first search did
            # not return); if the expansion confirms nothing, the related documents the gate named stand as they did before.
            _related_pkg = keep_relevant(evidence_pkg, _scope)
            _adj_pkg = None
            if cfg.EXPANSION_FOR_ADJACENT and cfg.CAPABILITY_IDEAS:
                _adj_pkg, _adj_match = _expand(resolved_query.standalone_query, seed_package=_related_pkg)
                print(f"[conversation_turn] capability search (adjacent): {_adj_match.support} {_adj_match.relevant_doc_ids} | {_adj_match.reasoning}")
            if _adj_pkg is not None:
                evidence_pkg = _adj_pkg
                _gen_query = ideas_query(resolved_query.standalone_query, _adj_pkg, _adj_match)
                _ideas_related = related_cases(_adj_match, _adj_pkg)
            else:
                evidence_pkg = _related_pkg
            _ideas_mode = True

    # ── Context Layer: always runs, feeds both plain-answer and deliverable paths ──
    built_ctx =ContextBuilder.build(evidence_pkg, industry=retrieval_filters.get("industry", ""))
    opt_ctx = ContextOptimizer.optimize(built_ctx, query=resolved_query.standalone_query, retrieval_mode=retrieval_mode)

    # Recovery Pass 2 — Empty Optimised Context
    # Fires when evidence was retrieved (final_count > 0) but the context optimizer
    # discarded every item (score too low or budget exhausted at the optimisation step).
    # Retry with a lower min_score and increased per-category cap.
    # Bounded: runs at most once; never fires if the first synthesis recovery already ran.
    _opt_ctx_recovery_done = False
    if (
        not opt_ctx.items
        and evidence_pkg.final_count > 0
        and not _opt_ctx_recovery_done
    ):
        print(
            "[conversation_turn] Optimised context is empty despite retrieved evidence; "
            "retrying with relaxed optimisation thresholds."
        )
        _opt_ctx_recovery_done = True
        import os as _os2
        # Temporarily lower the score floor and raise the per-category cap.
        _relaxed_min = cfg.CONTEXT_SYNTHESIS_MIN_SCORE * 0.75
        _relaxed_cap = 8  # higher than the synthesis default of 6
        opt_ctx = ContextOptimizer.optimize(
            built_ctx,
            query=resolved_query.standalone_query,
            retrieval_mode=retrieval_mode,
            min_score=_relaxed_min,
            max_per_category=_relaxed_cap,
        )
        if opt_ctx.items:
            print(
                f"[conversation_turn] Relaxed optimisation recovered "
                f"{len(opt_ctx.items)} context item(s)."
            )
        else:
            print(
                "[conversation_turn] Relaxed optimisation recovery produced no items; "
                "proceeding to generation which will surface a LIMITATION response."
            )


    # ── Deliverable Gate (Section 1) ──────────────────────────────────────────────────
    d_intent = getattr(plan, "deliverable_intent", None) if plan else None

    if d_intent is not None and d_intent.clarification_needed:
        # Deliverable type is ambiguous — ask before generating
        total_latency = (time.perf_counter() - start_time) * 1000.0
        turn_id = _next_turn_id(state)
        clarification_turn = ConversationTurn(
            turn_id=turn_id,
            user_query=user_query,
            resolved_query=resolved_query,
            grounded_response=None,
        )
        state.turns.append(clarification_turn)
        state.last_turn_intent = TurnIntent.CLARIFICATION_NEEDED
        active_store.save_state(state)
        return ConversationResponse(
            conversation_id=conv_id,
            turn_id=turn_id,
            user_query=user_query,
            resolved_query=resolved_query,
            grounded_response=None,
            clarification_needed=True,
            clarification_message=(
                "I can prepare a deliverable for you — which format would you like?\n"
                "Options: Email, Sales Pitch, Document, One-Slide Summary, or Presentation."
            ),
            context_reset=False,
            total_latency_ms=round(total_latency, 2),
            error="",
        )

    deliverables = []
    if d_intent is not None and d_intent.has_deliverable and _scope_refusal is None:
        # ── Content & Deliverable Agent path ─────────────────────────────────────────
        _stage("drafting", "Drafting and validating the deliverable")
        try:
            from src.generation.content_agent.context_adapter import ContextAdapter
            from src.generation.content_agent.template_resolver import TemplateResolver
            from src.generation.content_agent.agent import run_content_agent
            from src.generation.content_agent.models import DeliverableType

            gen_view, lineage_view = ContextAdapter.split(opt_ctx)
            industry = retrieval_filters.get("industry", "") or (
                plan.target_industries[0] if plan and plan.target_industries else ""
            )

            # Preserve the original user instruction so generation
            # functions receive verbatim output-format constraints
            # (columns, exclusions, format), not just the retrieval query.
            _original_instruction = getattr(d_intent, "original_user_instruction", "") or user_query
            if _proposal_basis:
                _original_instruction = f"{_original_instruction}\n\n{PROPOSAL_DELIVERABLE_RULES}"
            _requested_columns = getattr(d_intent, "requested_columns", []) or []

            # A one-pager is a (short) document: asking for one must not also produce the full document.
            _types = list(d_intent.all_types)
            if any(t in (DeliverableType.ONE_PAGER, DeliverableType.ONE_SLIDE) for t in _types):
                _types = [t for t in _types if t != DeliverableType.DOCUMENT]
            for dtype in _types:
                if cancel_event is not None and cancel_event.is_set():
                    raise GenerationCancelled()   # don't keep spending LLM calls for a gone client
                template = TemplateResolver.resolve(dtype, industry)
                # A change to the deck / email / document just made ("change slide 3", "make the email shorter") edits THAT
                # draft: everything the user did not mention stays as it was. Without the saved draft it is written afresh.
                _draft = ((_last_deliverable or {}).get("contents") or {}).get(_visible_type(dtype).value) if _deliverable_revision else None
                if _draft:
                    from src.generation.content_agent.agent import ContentAgent
                    print(f"[conversation_turn] revising the {dtype.value} just made instead of writing a new one")
                    deliverable = ContentAgent.revise_deliverable(
                        deliverable_type=dtype, generation_view=gen_view, template=template, industry=industry, audience="",
                        instruction=user_query, current_content=_draft,
                        original_request=(_last_deliverable or {}).get("topic") or resolved_query.standalone_query,
                        cancel_event=cancel_event,
                    )
                else:
                    # A NEW presentation or document takes one slot of the user's daily allowance, before any model call is spent on it
                    # (DeliverableQuotaExceeded is not caught here: the caller tells the user). Asking the same request again holds
                    # the slot already. A build that fails gives its slot back.
                    _slot = quota.claim(dtype.value, user_query) if quota is not None else None
                    try:
                        deliverable = run_content_agent(
                            deliverable_type=dtype,
                            generation_view=gen_view,
                            lineage_view=lineage_view,
                            template=template,
                            query=resolved_query.standalone_query,
                            industry=industry,
                            audience="",
                            original_user_instruction=_original_instruction,
                            requested_columns=_requested_columns,
                            conversation_context=build_conversation_context(state, max_turns=4, answer_chars=700),
                            email_details=email_details,
                            sender=sender,
                        )
                    except BaseException:
                        if quota is not None:
                            quota.release(_slot)
                        raise
                    if getattr(deliverable, "validation_status", "") != "PASS" and quota is not None:
                        quota.release(_slot)
                # Fail-closed: surface validation errors to the frontend rather
                # than silently discarding or exposing invalid content.
                if deliverable.validation_status == "PASS":
                    if _proposal_basis:
                        mark_as_proposal(deliverable)
                    deliverables.append(deliverable)
                else:
                    print(
                        f"[conversation_turn] {dtype.value} FAILED validation "
                        f"after retries: {deliverable.validation_issues}"
                    )
                    from src.generation.content_agent.models import DeliverableContent as _DC
                    deliverables.append(_DC(
                        type=_visible_type(dtype),
                        format="error",
                        content={
                            "error": "Deliverable generation failed validation after all retries.",
                            "issues": deliverable.validation_issues,
                        },
                        validation_status="FAIL",
                        validation_issues=deliverable.validation_issues,
                    ))

        except (GenerationCancelled, DeliverableQuotaExceeded):
            raise
        except Exception as exc:
            import traceback
            _err_detail = traceback.format_exc()
            print(f"[conversation_turn] Content agent error: {exc}\n{_err_detail}")
            # Surface the failure as FAIL deliverables (the same fail-closed shape used for
            # validation failures) so the UI can say the deliverable was not produced instead of
            # silently falling through to a plain-text answer. Details stay in the log.
            from src.generation.content_agent.models import DeliverableContent as _DC
            _msg = "The deliverable could not be generated because of an internal error."
            deliverables = [
                _DC(
                    type=_visible_type(_t),
                    format="error",
                    content={"error": _msg, "issues": [_msg]},
                    validation_status="FAIL",
                    validation_issues=[_msg],
                )
                for _t in d_intent.all_types
            ]

    for _d in deliverables:
        if getattr(_d, "validation_status", "") == "PASS":
            _kind = "ONE_PAGER" if (getattr(_d, "content", {}) or {}).get("_format") == "one_pager" else _d.type.value
            if _kind not in state.generated_types:
                state.generated_types.append(_kind)

    # ── Step 6: Phase 6 Grounded Generation ───────────────────────────────────
    # Phase 6 consumes ONLY the Phase 5 EvidencePackage — unchanged path.
    # Also runs when the content agent path was taken, for the summary answer.
    _target_domain_label = (
        getattr(plan, 'target_domain', '') if plan else ''
    ) or retrieval_filters.get('industry', '')
    # When every requested deliverable was generated AND validated, the deliverable is the answer:
    # skip the second, full grounded-answer generation (several seconds) whose text nobody sees.
    _list_paging = None
    _regenerate = None            # writes the same answer again (set where the answer is generated): one more try before a refusal
    _gen_extra: dict = {}         # extra arguments for the grounded answer: ideas mode, reviewed guidance
    _all_deliverables_ok = bool(deliverables) and all(
        getattr(d, "validation_status", "") == "PASS" for d in deliverables
    )
    if _scope_refusal is not None:
        grounded_resp = _scope_refusal
    elif _all_deliverables_ok and evidence_pkg.final_count > 0:
        grounded_resp = deliverable_ready_response(
            query=resolved_query.standalone_query,
            evidence_package=evidence_pkg,
            deliverable_types=[d.type.value for d in deliverables],
            generation_model=_get_generation_model(),
        )
    else:
        _stage("generating", "Writing and fact-checking the answer")
        _gen_pkg = evidence_pkg
        if completeness_required:
            from src.conversation.list_paging import plan_page
            _gen_pkg, _list_paging = plan_page(
                evidence_pkg, cfg.LIST_PAGE_SIZE,
                offset=_paging_state["next_offset"] if _continuing_list else 0,
                order=_paging_state.get("order") if _continuing_list else None,
            )
        # What the solutions team said about answers to similar questions guides this one (never replaces the evidence).
        if _ideas_mode:
            _gen_extra["answer_mode"] = "ideas"
        _guidance = guidance_for(resolved_query.standalone_query)
        if _guidance:
            _gen_extra["guidance"] = _guidance
            print(f"[conversation_turn] reviewed guidance applied ({len(_guidance)} chars)")
        if _need is not None:
            _gen_extra["concise"] = True
            # What shape the answer takes comes from what the question MEANS (answer type, intent and parts, read by the understanding
            # step), not from words in it; the writer also gets the person's own words and how well the library covers the question.
            from src.generation import answer_plan as _answer_plan
            _plan = _answer_plan.plan_answer(understanding=_understanding, need=_need)
            if _plan is not None:
                _gen_extra["answer_plan"] = _plan
                _gen_extra["original_question"] = getattr(_understanding, "corrected_query", "") or user_query
                _gen_extra["coverage"] = _answer_plan.coverage_notes(getattr(evidence_pkg, "selection", None))
                print(f"[answer_plan] {json.dumps(_plan.as_dict(), ensure_ascii=False)}")
        if _judged_covered:
            _gen_extra["evidence_judged"] = True
        def _regenerate():
            return generate_grounded_response(
                query=_gen_query,
                evidence_package=_gen_pkg,
                knowledge_type="synthesis" if _ideas_mode else knowledge_type,
                target_industry=_target_domain_label,
                conversation_context=build_conversation_context(state),
                **_gen_extra,
            )

        grounded_resp = _regenerate()
        # Verify and revise: an answer that ignores an applicable correction is rewritten once with it marked mandatory.
        if _guidance and not _ideas_mode and grounded_resp.sections and not grounded_resp.out_of_scope:
            try:
                from src.evaluation.review_checks import judge as _judge_review
                _fixes = corrections_of(applicable_lessons(resolved_query.standalone_query))
                _draft = render_sections_markdown(grounded_resp)
                _missed, _reasons = [], []
                for _fix in _fixes:
                    _ok, _why = _judge_review("correction", _gen_query, _fix["note"], _draft)
                    if not _ok:
                        _missed.append(_fix)
                        _reasons.append(_why)
                if _missed:
                    _retry = generate_grounded_response(
                        query=_gen_query,
                        evidence_package=_gen_pkg,
                        knowledge_type="synthesis" if _ideas_mode else knowledge_type,
                        target_industry=_target_domain_label,
                        conversation_context=build_conversation_context(state),
                        **{**_gen_extra, "guidance": mandatory_guidance(_missed, _reasons)},
                    )
                    if _retry.sections and not _retry.out_of_scope and _retry.chunk_ids_used:
                        grounded_resp = _retry
                        print(f"[conversation_turn] answer revised to follow {len(_missed)} reviewed correction(s)")
            except Exception as _exc:
                print(f"[conversation_turn] correction check skipped ({type(_exc).__name__}: {_exc})")

    # Recovery Pass 3 — Budget Exhaustion (compact context retry)
    # Fires when the generation pipeline set recovery_hint=True, meaning evidence
    # was retrieved and optimised but the prompt builder could not fit any chunk
    # within the token budget. Retry with a compacted evidence set (top 3 chunks).
    # Bounded: runs at most once; rebuilds a minimal EvidencePackage from the
    # highest-scoring items so the generation pipeline gets usable context.
    if (
        grounded_resp.recovery_hint
        and evidence_pkg.final_count > 0
    ):
        print(
            "[conversation_turn] Generation recovery_hint=True (budget exhaustion); "
            "retrying with compacted evidence set (top 3 chunks)."
        )
        from dataclasses import replace as _dc_replace
        _compact_items = sorted(
            evidence_pkg.items,
            key=lambda x: (-x.retrieval_score, x.retrieval_rank),
        )[:3]
        _compact_pkg = _dc_replace(
            evidence_pkg,
            items=_compact_items,
            final_count=len(_compact_items),
            candidate_count=len(_compact_items),
        )
        _compact_resp = generate_grounded_response(
            query=_gen_query,
            evidence_package=_compact_pkg,
            knowledge_type="synthesis" if _ideas_mode else knowledge_type,
            target_industry=_target_domain_label,
            conversation_context=build_conversation_context(state),
            **_gen_extra,
        )
        # Only accept the compact recovery if it did not itself signal budget exhaustion
        # and produced at least one chunk citation. This prevents cascading retries.
        if not _compact_resp.recovery_hint and _compact_resp.chunk_ids_used:
            grounded_resp = _compact_resp
            print(
                f"[conversation_turn] Compact-context recovery succeeded: "
                f"{len(grounded_resp.chunk_ids_used)} chunk(s) cited."
            )
        else:
            # Recovery failed: surface the original LIMITATION response to the user
            # but clear recovery_hint so it is not propagated further.
            grounded_resp = grounded_resp.model_copy(update={"recovery_hint": False})
            print(
                "[conversation_turn] Compact-context recovery did not succeed; "
                "surfacing LIMITATION response."
            )

    # No use-case creation. The order is: the exact use case in the library, else ideas from capabilities the library really has, else
    # out of scope. A fresh answer that COMPOSED a use case (a synthesis, or mostly reasoned beyond its evidence) is none of those: it
    # would show something that is not in the library as if it were, so it is not shown. (Deliverables, reworks and the user's own
    # attached material are handled elsewhere.)
    def _composed(g) -> bool:
        flagged = bool(not _ideas_mode and _scope_refusal is None and not deliverables and not _att_items
                       and not g.error and not g.out_of_scope and g.sections
                       and getattr(g, "generated", None) is None and is_generated_use_case(g))
        if (flagged and not cfg.COMPOSED_GATE_FOR_LOOKUPS and getattr(g, "intent", "") not in _GENERATED_INTENTS
                and not _composes_a_use_case(plan, retrieval_mode, knowledge_type, user_query, _need)       # (a request to compose a use case keeps its gate)
                and any(getattr(c.level, "value", c.level) != "UNSUPPORTED" for s in (g.sections or []) for c in s.claims)):
            # An ordinary answer keeps what survived claim-by-claim verification (it is labelled as reasoning where it goes beyond the documents)
            # instead of being refused as a "composed use case" because the average support of what is left is low.
            stage_timing.note("composed_gate", "kept (weak support, claims verified one by one)")
            return False
        return flagged

    if _composed(grounded_resp) and _regenerate is not None and grounded_resp.intent not in _GENERATED_INTENTS:
        # Judged by how well the claims match the library text they cite, and one sample of the model can be a bad one (a good answer to
        # the welcome-card question was refused live once while the same question passed every time locally). Write it once more before
        # refusing. (A request that is composed by its very kind - a synthesis - would only be composed again, so it is not retried.)
        print(f"[conversation_turn] the answer looks composed (library_support={getattr(grounded_resp, 'library_support', None)}); writing it once more.")
        stage_timing.note("composed_gate", "regenerated")
        try:
            _second = _regenerate()
        except Exception as _retry_exc:
            _second = None
            print(f"[conversation_turn] the second try failed ({type(_retry_exc).__name__}); keeping the first.")
        if _second is not None and not _composed(_second) and not _second.error and not _second.out_of_scope and _second.sections:
            print(f"[conversation_turn] the second try is backed by the library (library_support={getattr(_second, 'library_support', None)}); using it.")
            grounded_resp = _second

    if _composed(grounded_resp):
        _levels = [getattr(c.level, "value", c.level) for s in (grounded_resp.sections or []) for c in s.claims]
        print(f"[conversation_turn] the answer composed a use case ({grounded_resp.intent}); out of scope instead. "
              f"library_support={getattr(grounded_resp, 'library_support', None)} (needs {cfg.LIBRARY_SUPPORT_MIN}) "
              f"claims={len(_levels)} derived={_levels.count('DERIVED')} cited_chunks={len(grounded_resp.chunk_ids_used or [])} "
              f"evidence_chunks={getattr(evidence_pkg, 'final_count', None)}")
        stage_timing.note("composed_gate", "refused")
        grounded_resp = scope_out_of_scope_response(
            resolved_query.standalone_query, ScopeVerdict("NONE", reasoning="The answer would have composed a use case that is not in the library."),
        )

    # Ideas from existing capabilities: an answer that cites nothing means the model found no capability that
    # really fits (or the call failed), so decline exactly as if no capability had been found. Otherwise mark
    # the answer as ideas, so it is labelled as such and recorded as a gap in the library.
    if _ideas_mode and _scope_refusal is None and not grounded_resp.error and not grounded_resp.out_of_scope:
        if grounded_resp.chunk_ids_used and grounded_resp.sections:
            grounded_resp = grounded_resp.model_copy(update={"intent": IDEAS_INTENT, "related_cases": _ideas_related})
        else:
            print("[conversation_turn] ideas: the answer cited no capability; declining instead.")
            grounded_resp = scope_out_of_scope_response(
                resolved_query.standalone_query, ScopeVerdict("NONE", reasoning="No capability genuinely fits."),
            )

    # What kind of support the answer rests on: direct (a library document addresses it), synthesis (related capabilities that retrieved evidence
    # supports, combined, and said to be) or insufficient (nothing supports an answer, even after expanding).
    if grounded_resp is not None and not getattr(grounded_resp, "evidence_basis", ""):
        if grounded_resp.out_of_scope:
            _basis = "insufficient"
        elif _ideas_mode or getattr(grounded_resp, "intent", "") == IDEAS_INTENT:
            _basis = "synthesis"
        else:
            _basis = "direct" if (grounded_resp.sections and grounded_resp.chunk_ids_used) else ""
        grounded_resp = grounded_resp.model_copy(update={"evidence_basis": _basis,
                                                         "expansion": list(_expansion_trace) if _basis in ("synthesis", "insufficient") else []})

    # A follow-up that finds out what the user is after. The writer normally supplies one from the answer itself; when it wrote nothing
    # or only "Would you like to know more?", one short discovery question is asked instead, a different one each time.
    _asked_dim = ""
    try:
        from src.conversation import discovery as _discovery
        # (the natural style does not add a scripted question after an answer: the writer's own follow-up, when it gave one, is the only one)
        if (cfg.ANSWER_DISCOVERY_QUESTION
                and _discovery.eligible(grounded_resp, source=getattr(_understanding, "source", ""), has_deliverables=bool(deliverables),
                                        has_attachments=bool(_att_items))
                and not (getattr(grounded_resp, "follow_up", "") or "").strip()):
            _asked_dim, _question = _discovery.next_question(state, grounded_resp)
            if _question:
                grounded_resp = grounded_resp.model_copy(update={"follow_up": _question})
                stage_timing.note("discovery_question", _asked_dim)
    except Exception as _disc_exc:                     # a follow-up is a convenience: it never stops an answer
        _asked_dim = ""
        print(f"[conversation_turn] discovery follow-up skipped ({type(_disc_exc).__name__}: {_disc_exc})")

    # The file has been read and the question about it answered. The next step is the point of attaching it: what can Econz offer this
    # customer? It is offered, not run: finding the related use cases and capabilities costs several model calls, so it waits for a yes.
    # (Not after an ask for use cases: that was already answered from the library, as ideas or a refusal, and the offer would repeat it.)
    _file_answer = False
    if (_offer_next_step and grounded_resp is not None and not grounded_resp.error
            and not grounded_resp.out_of_scope and getattr(grounded_resp, "sections", None)
            and not _ideas_mode and getattr(grounded_resp, "intent", "") != IDEAS_INTENT
            and not (asks_for_use_case_from_material(user_query) or wants_related_use_cases(user_query) or wants_new_use_case(user_query))):
        _file_answer = True            # it says what the customer's file is about: labelled so, never as a "generated use case"
        grounded_resp = without_use_case_labels(grounded_resp).model_copy(update={"follow_up": cfg.ATTACHMENT_NEXT_STEP_QUESTION})
        state.metadata = {**(state.metadata or {}), "attachment_offer": True}

    # A cancelled turn must not become part of the conversation state.
    if cancel_event is not None and cancel_event.is_set():
        raise GenerationCancelled()

    # ── Step 7: Update Conversation State ───────────────────────────────────────
    turn_id = _next_turn_id(state)
    new_turn = ConversationTurn(
        turn_id=turn_id,
        user_query=user_query,
        resolved_query=resolved_query,
        grounded_response=grounded_resp,
    )
    state.turns.append(new_turn)

    if resolved_query.turn_intent in (TurnIntent.DOMAIN_SWITCH, TurnIntent.CONTEXT_RESET, TurnIntent.NEW_QUERY):
        state.active_domains = resolved_query.active_domains
    else:
        state.active_domains = list(dict.fromkeys(state.active_domains + resolved_query.active_domains))

    state.active_entities = list(dict.fromkeys(state.active_entities + resolved_query.active_entities))
    state.last_standalone_query = resolved_query.standalone_query
    state.last_chunk_ids = grounded_resp.chunk_ids_used
    state.last_turn_intent = resolved_query.turn_intent
    if _list_paging and _list_paging.get("next_offset") is not None:
        state.metadata["list_paging"] = _list_paging
    else:
        state.metadata.pop("list_paging", None)

    # What this turn established, kept as structure for the next one (the industry, the use case, the item picked, the
    # deck made and what was asked for it). A new topic starts a new context.
    try:
        _made = [d.type.value for d in deliverables if getattr(d, "validation_status", "") == "PASS"]
        _labels_before = [s.label for s in _prev_for_deliverable.grounded_response.sections if s.claims] if _prev_for_deliverable is not None else []
        _picked_index = (_labels_before.index(_pointed_for_deliverable.label) + 1
                         if _pointed_for_deliverable is not None and _pointed_for_deliverable.label in _labels_before else None)
        _intent_obj = getattr(plan, "deliverable_intent", None)
        _remember_context(
            state, resolved_query, user_query,
            pointed_label=(_pointed_for_deliverable.label if _pointed_for_deliverable is not None else ""), pointed_index=_picked_index,
            grounded=grounded_resp, deliverable_types=_made or None, proposal=bool(_proposal_basis and _made),
            deliverable_contents={d.type.value: d.content for d in deliverables if getattr(d, "validation_status", "") == "PASS"},
            requested_columns=list(getattr(_intent_obj, "requested_columns", None) or []) or None,
            excluded_types=[t.value for t in (getattr(_intent_obj, "excluded_types", None) or [])] or None,
        )
        from src.conversation import discovery as _discovery
        _discovery.remember_asked(state, _asked_dim)       # so the next turn asks something new
    except Exception as _ctx_exc:                      # remembering is a convenience: it never stops an answer
        print(f"[conversation_turn] context not kept ({type(_ctx_exc).__name__}: {_ctx_exc})")

    active_store.save_state(state)

    # Several requests in one message: say plainly which one the answer left out instead of dropping it silently.
    _coverage_note = ""
    if (
        grounded_resp.sections and not grounded_resp.out_of_scope and not grounded_resp.error
        and not deliverables and not _att_items
    ):
        from src.generation.topic_coverage import coverage_note, not_addressed
        if _gen_extra.get("answer_plan") is not None:
            # What was not covered is already known: relevance selection found no evidence for those parts, and the writer named what
            # it could not cover. No model call is made to find out again.
            _selection = getattr(evidence_pkg, "selection", None) or {}
            _missing = list(dict.fromkeys(list(_selection.get("uncovered_parts") or []) + list(grounded_resp.not_covered or [])))[:3]
            _coverage_note = coverage_note(_missing)
        else:
            _coverage_note = coverage_note(not_addressed(user_query, render_sections_markdown(grounded_resp)))
        if _coverage_note:
            print(f"[conversation_turn] answer leaves out part of the request: {_coverage_note}")

    total_latency = (time.perf_counter() - start_time) * 1000.0

    return ConversationResponse(
        conversation_id=conv_id,
        turn_id=turn_id,
        user_query=user_query,
        resolved_query=resolved_query,
        grounded_response=grounded_resp,
        evidence_package=evidence_pkg,
        clarification_needed=False,
        clarification_message=None,
        context_reset=resolved_query.is_context_reset,
        total_latency_ms=round(total_latency, 2),
        error=grounded_resp.error if grounded_resp.error else "",
        deliverables=deliverables if deliverables else None,
        proposal_basis=bool(_proposal_basis and deliverables),
        coverage_note=_coverage_note,
        list_paging=_list_paging,
        route="file" if _file_answer else "",
    )
