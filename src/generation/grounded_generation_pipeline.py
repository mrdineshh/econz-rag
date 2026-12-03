"""
src/generation/grounded_generation_pipeline.py

Phase 6: Grounded Response Generation — Main Orchestrator

Consumes a Phase 5 EvidencePackage and returns a GroundedResponse.

Flow:
  1. Validate EvidencePackage (raises InsufficientEvidenceError if empty → OUT_OF_SCOPE).
  2. Classify intent (intent_classifier.py).
  3. Build prompt (prompt_builder_v2.py — prompt-injection hardened).
  4. Call Gemini with a content_type-specific schema (output_schemas.py).
     Post-call guards (structure_guard.py + citation-leak check) run before Node 4.5.
     Each guard retries once on failure with the error appended to the system prompt.
  5. Validate Gemini draft (response_validator.py).
  6. Python assembles metadata: chunk_ids_used, evidence_summary, generation_model,
     generation_latency_ms — NEVER from Gemini (A1).
  7. Return GroundedResponse.

Error handling:
  - Empty evidence    → InsufficientEvidenceError → out_of_scope=True GroundedResponse.
  - Gemini API error  → GroundedResponse with error field set; never silent failure.
  - Invalid JSON x2   → GroundedResponse with error field set.
  - Structure failure → retry once with error appended; raise if still failing.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.retrieval.retrieval_pipeline import EvidencePackage

from src.generation.intent_classifier import IntentType, classify_intent
from src.generation.output_schemas import (
    CONTENT_TYPE_PROMPT_ADDENDA,
    CONTENT_TYPE_SCHEMA,
    VALID_CONTENT_TYPES,
)
from src.generation.prompt_builder_v2 import build_prompt
from src.generation.response_models import (
    CitedClaim,
    EvidenceLevel,
    GeminiResponseDraft,
    GroundedResponse,
    GroundedSection,
    InsufficientEvidenceError,
)
from src.generation.response_validator import validate_response
from src.generation.structure_guard import StructureError, validate_output, retry_message
from src.config import cfg
from src.utils.gemini_client import thinking_kwargs


# ── Configuration ──────────────────────────────────────────────────────────────

_DEFAULT_MODEL = "gemini-2.5-flash"   # overridden by cfg.GENERATION_MODEL at runtime


def _get_generation_model() -> str:
    return cfg.GENERATION_MODEL


# ── Out-of-scope response factory ─────────────────────────────────────────────

def _out_of_scope_response(
    query: str,
    generation_model: str,
    reason: str = "",
) -> GroundedResponse:
    """Build a structured OUT_OF_SCOPE response (no Gemini call needed)."""
    # The model's own wording talks about "the retrieved evidence" / "the evidence base": internal jargon that tells the
    # person nothing. Say it plainly and say what they can do.
    _jargon = ("retrieved evidence", "evidence base", "provided evidence", "evidence provided", "retrieved documents",
               "retrieved sections", "retrieved context", "provided context", "provided documents")
    if reason and not any(j in reason.lower() for j in _jargon):
        explanation = reason
    else:
        explanation = (
            "I couldn't find that in the Econz library, so I won't guess. Try rephrasing it, or ask the administrator "
            "to have it added."
        )
    section = GroundedSection(
        label="Response",
        claims=[
            CitedClaim(
                text=explanation,
                level=EvidenceLevel.UNSUPPORTED,
                chunk_ids=[],
                validation_note="OUT_OF_SCOPE: no evidence available.",
            )
        ],
    )
    return GroundedResponse(
        query=query,
        intent=IntentType.OUT_OF_SCOPE.value,
        sections=[section],
        flagged_claims=[section.claims[0]],
        is_grounded=False,
        out_of_scope=True,
        chunk_ids_used=[],
        evidence_summary={"FACT": 0, "DERIVED": 0, "UNSUPPORTED": 1, "total": 1},
        generation_model=generation_model,
        generation_latency_ms=0.0,
    )


# ── Chat response factory (greetings, conversational) ─────────────────────────

_CHAT_SYSTEM_PROMPT = """\
You are Repository AI, an enterprise AI assistant for the Econz sales team powered by Google Cloud and Gemini.
You have memory of this conversation — refer to earlier messages naturally when relevant.
Respond warmly and conversationally. Match the user's tone (brief question = brief answer).
You can help with: exploring industry use cases, creating presentations (PPT),
drafting sales emails, building pitch scripts, and generating documents.
Be concise and professional. Do NOT mention RAG, embeddings, or internal architecture.
"""

# ── Conversational Tone Layer ─────────────────────────────────────────────────
# Injects a natural 1-line opener into every RAG / deliverable response so the
# entire product feels like a conversation, not a report dump.

import random as _random

# The FIRST entry of each pool is the one used (see conversational_preamble). The others are kept
# only so the existing "already has a preamble" check keeps recognising older stored answers.
_RAG_OPENERS = [
    "Here's what the Econz knowledge base has on that.",
    "Great question! Here's what I found for you.",
    "Sure! Here's what the Econz knowledge base has on that.",
    "Happy to help — here's the relevant intelligence.",
    "Here's what I found across the Econz case library.",
    "Got it! Here's the grounded insight from our knowledge base.",
    "Absolutely — let me walk you through what we have.",
    "Here's the relevant content from our industry knowledge base.",
]

_DELIVERABLE_OPENERS = {
    "PRESENTATION": [
        "I've put together a presentation for you — ready to review!",
        "Your deck is ready! Here's what was created.",
        "Done! I've structured a presentation based on what you asked.",
    ],
    "ONE_PAGER": [
        "Here's your one-pager executive brief — all set!",
        "I've drafted a one-pager for you. Take a look!",
        "Done! Your one-page executive summary is ready.",
    ],
    "EMAIL": [
        "I've drafted an email for you — feel free to personalise it.",
        "Here's your outreach email, ready to review and send.",
        "Your email draft is ready! Adjust the details as needed.",
    ],
    "PITCH": [
        "Your pitch script is ready — let me know if you want to adjust the tone.",
        "Here's your call script, grounded in the Econz knowledge base.",
        "Done! Your pitch script is ready to use.",
    ],
    "DOCUMENT": [
        "Here's your document brief — all structured and ready.",
        "Your document draft is ready for review.",
        "Done! I've put together the document based on your request.",
    ],
}


def conversational_preamble(intent: str = "rag", deliverable_type: str = "") -> str:
    """
    Returns a friendly 1-line opener that wraps every response in a conversational tone.
    Keeps chitchat mode active even for RAG queries and deliverables.

    Args:
        intent: 'rag', 'deliverable', or 'chat' (chat = no preamble needed)
        deliverable_type: e.g. 'PRESENTATION', 'EMAIL', etc.

    Returns:
        A short opener string (no trailing newline).
    """
    if intent == "chat":
        return ""  # CHAT responses are already conversational by nature
    # Deterministic: the first opener of each pool. A random one made identical questions open
    # differently ("Great question!" / "Happy to help ...") and read as inconsistent.
    if intent == "deliverable" and deliverable_type:
        pool = _DELIVERABLE_OPENERS.get(deliverable_type.upper(), _RAG_OPENERS)
        return pool[0]
    return _RAG_OPENERS[0]




def _limitation_response(
    query: str,
    generation_model: str,
    target_industry: str = "",
    reason: str = "",
    recovery_hint: bool = False,
) -> GroundedResponse:
    """
    Build a structured LIMITATION response for synthesis requests where the
    knowledge base does not yet contain direct evidence for the target domain.
    Distinct from OUT_OF_SCOPE: the system acknowledges the limitation clearly
    and provides useful next steps rather than a silent refusal.

    Args:
        recovery_hint: When True, signals the caller that evidence was retrieved
            but context-budget constraints prevented it from being used. The
            caller may attempt a compact-context retry before surfacing this
            response to the user.
    """
    industry_phrase = f" for {target_industry}" if target_industry else ""
    explanation = reason or (
        f"The Econz knowledge base does not yet contain direct case studies or "
        f"documented deployments{industry_phrase}. "
        f"However, Econz's existing capabilities (e.g. real-time data processing, "
        f"ML risk scoring, automated workflow orchestration) may be adaptable to "
        f"this domain. To generate a defensible proposal, please provide: "
        f"(1) a description of the specific business problem, "
        f"(2) existing Econz case studies you wish to adapt from, or "
        f"(3) a target industry that is covered in the knowledge base."
    )
    section = GroundedSection(
        label="Limitation Notice",
        claims=[
            CitedClaim(
                text=explanation,
                level=EvidenceLevel.UNSUPPORTED,
                chunk_ids=[],
                validation_note="LIMITATION: no grounded evidence for target domain.",
            )
        ],
    )
    return GroundedResponse(
        query=query,
        intent=IntentType.OUT_OF_SCOPE.value,
        sections=[section],
        flagged_claims=[],
        is_grounded=False,
        out_of_scope=True,
        chunk_ids_used=[],
        evidence_summary={"FACT": 0, "DERIVED": 0, "UNSUPPORTED": 1, "total": 1},
        generation_model=generation_model,
        generation_latency_ms=0.0,
        error="LIMITATION: insufficient evidence for cross-domain synthesis.",
        recovery_hint=recovery_hint,
    )

class GenerationCancelled(Exception):
    """Raised when the caller cancels an in-flight generation (e.g. client disconnect)."""


def _chat_response(
    query: str,
    generation_model: str,
    prefill: str = "",
    history: list | None = None,
    on_delta: Optional[Callable[[str], None]] = None,
    cancel_event: Any = None,
) -> GroundedResponse:
    """Direct friendly response for conversational queries.

    Sends full conversation history to Gemini so the LLM has memory across turns
    (controlled by cfg.CHAT_HISTORY_WINDOW env var, default=5).
    If cfg.ENABLE_CHAT_HISTORY is False, behaves like the original single-turn call.

    prefill: ADK-generated response — used ONLY when no history exists (avoids
             context-blind responses on multi-turn sessions).

    on_delta: when provided, the model call uses ``generate_content_stream`` and every
              text fragment is forwarded to this callback as it arrives (genuine model
              streaming). CHAT output is free text with no post-generation validation,
              which is why it can be streamed safely. If the stream fails after some
              text was already forwarded the error propagates — a truncated reply is
              never silently replaced by a different canned message.
    cancel_event: ``threading.Event``-like; when set mid-stream, GenerationCancelled is raised.
    """
    import time as _time
    t0 = _time.perf_counter()
    history = history or []

    # Use prefill only when there is no prior history to incorporate.
    # With history, we always call Gemini so it can reference earlier turns.
    pieces: list[str] = []   # text fragments already forwarded to on_delta
    if prefill and not history and cfg.ENABLE_CHAT_HISTORY:
        chat_text = prefill.strip()
    else:
        try:
            from google.genai import types as _types
            from src.utils.gemini_client import get_gemini_client
            client = get_gemini_client()   # shared, keeps its connection open

            if cfg.ENABLE_CHAT_HISTORY and history:
                # Build multi-turn contents so the LLM has full conversation memory
                contents = []
                max_chars = cfg.HISTORY_MAX_CHARS_PER_TURN
                for turn in history[-cfg.CHAT_HISTORY_WINDOW:]:
                    u = turn.get("user_query", "").strip()
                    a = turn.get("assistant_text", "").strip()
                    if len(a) > max_chars:
                        a = a[:max_chars] + "..."
                    if u:
                        contents.append({"role": "user",  "parts": [u]})
                    if a:
                        contents.append({"role": "model", "parts": [a]})
                contents.append({"role": "user", "parts": [query]})
            else:
                # No history or feature disabled — single-turn call
                contents = query

            _gen_config = _types.GenerateContentConfig(
                system_instruction=_CHAT_SYSTEM_PROMPT,
                temperature=cfg.CHAT_TEMPERATURE,
                **thinking_kwargs(),
            )
            if on_delta is not None:
                for chunk in client.models.generate_content_stream(
                    model=cfg.CHAT_MODEL,
                    contents=contents,
                    config=_gen_config,
                ):
                    if cancel_event is not None and cancel_event.is_set():
                        raise GenerationCancelled()
                    piece = getattr(chunk, "text", None) or ""
                    if piece:
                        pieces.append(piece)
                        on_delta(piece)
                chat_text = "".join(pieces).strip()
                if not chat_text:
                    raise RuntimeError("Model stream returned no text.")
            else:
                resp = client.models.generate_content(
                    model=cfg.CHAT_MODEL,
                    contents=contents,
                    config=_gen_config,
                )
                chat_text = resp.text.strip()

        except GenerationCancelled:
            raise
        except Exception as exc:
            if pieces:
                raise   # partial output was already shown — never mask it with a canned reply
            print(f"[grounded_generation_pipeline] Chat response failed: {exc}")
            # Graceful degradation — use prefill if available, else default message
            chat_text = prefill.strip() if prefill else (
                "Hello! I'm Repository AI, your enterprise AI assistant. "
                "I can help you explore industry use cases, create presentations, "
                "draft sales emails, build pitch scripts, and generate documents. "
                "What would you like to work on?"
            )

    latency = (_time.perf_counter() - t0) * 1000
    section = GroundedSection(
        label="Response",
        claims=[
            CitedClaim(
                text=chat_text,
                level=EvidenceLevel.UNSUPPORTED,
                chunk_ids=[],
                validation_note="CHAT: direct conversational response.",
            )
        ],
    )
    return GroundedResponse(
        query=query,
        intent=IntentType.CHAT.value,
        sections=[section],
        flagged_claims=[],
        is_grounded=False,
        out_of_scope=False,
        chunk_ids_used=[],
        evidence_summary={"FACT": 0, "DERIVED": 0, "UNSUPPORTED": 0, "total": 0},
        generation_model=generation_model,
        generation_latency_ms=round(latency, 2),
    )



def _call_gemini(
    system_prompt: str,
    user_prompt: str,
    model_name: str,
    max_retries: int = 1,
    response_schema: Any = None,
) -> tuple[GeminiResponseDraft, float]:
    """
    Call Gemini with a structured output schema.
    Retries once on JSON/parse failure.

    Args:
        response_schema: Pydantic model class to use as Gemini's response_schema.
                         Defaults to GeminiResponseDraft when None.

    Returns:
        (GeminiResponseDraft, latency_ms)

    Raises:
        RuntimeError on persistent failure.
    """
    import json
    from google.genai import types  # type: ignore[import-untyped]
    from src.utils.gemini_client import get_gemini_client

    schema = response_schema if response_schema is not None else GeminiResponseDraft
    client = get_gemini_client()
    last_error: Optional[Exception] = None

    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        try:
            from src.utils.resilience import call_with_retry
            # Timeouts, rate limits and server errors are retried with a wait; a bad answer format is not (the loop here handles that).
            response = call_with_retry(lambda: client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    response_schema=schema,
                    # Deterministic as far as the model allows (it used to run at the default
                    # sampling temperature, so the same question gave different answers).
                    temperature=cfg.RAG_TEMPERATURE,
                    seed=cfg.RAG_SEED,
                    http_options=types.HttpOptions(timeout=cfg.GENERATION_TIMEOUT_MS),
                    **thinking_kwargs(),
                ),
            ), stage="generate")
            latency_ms = (time.perf_counter() - t0) * 1000.0
            raw = response.text
            parsed = json.loads(raw)
            # For base GeminiResponseDraft path, validate with pydantic model
            if schema is GeminiResponseDraft:
                draft = GeminiResponseDraft(**parsed)
                return draft, latency_ms
            # For content-type schemas, return raw dict (caller handles it)
            return parsed, latency_ms  # type: ignore[return-value]

        except Exception as exc:  # noqa: BLE001
            last_error = exc
            latency_ms = (time.perf_counter() - t0) * 1000.0
            print(
                f"[grounded_generation_pipeline] Gemini call attempt {attempt + 1} "
                f"failed: {type(exc).__name__}: {exc}"
            )
            # A failure that was already retried (or cannot be helped by trying again) is not tried a second time here.
            if getattr(exc, "failure_kind", "") in ("timeout", "rate_limit", "unavailable", "auth", "bad_request"):
                break

    raise RuntimeError(
        f"Gemini call failed after {max_retries + 1} attempt(s): {last_error}"
    ) from last_error


# ── Structured output call — content_type path (Node 4) ───────────────────────

def _call_gemini_structured(
    system_prompt: str,
    user_prompt: str,
    model_name: str,
    content_type: str,
) -> tuple[Dict[str, Any], float]:
    """
    Node 4 structured call for a specific content_type.

    Pipeline:
      1. Append the content_type system-prompt addendum.
      2. Call Gemini with the content_type-specific response_schema.
      3. Run structure_guard.validate_output().
         On StructureError: inject retry message into system prompt, retry once.
         Raise if still failing after retry.

    Returns:
        (parsed_dict, total_latency_ms)

    Raises:
        RuntimeError if Gemini fails or structure validation fails on both attempts.
    """
    schema_cls = CONTENT_TYPE_SCHEMA[content_type]
    addendum   = CONTENT_TYPE_PROMPT_ADDENDA.get(content_type, "")
    full_system_prompt = system_prompt + ("\n\n" + addendum if addendum else "")

    total_latency_ms = 0.0

    for attempt in range(2):  # attempt 0 = first call, attempt 1 = retry
        parsed, latency_ms = _call_gemini(
            system_prompt=full_system_prompt,
            user_prompt=user_prompt,
            model_name=model_name,
            max_retries=0,          # inner retry disabled; outer loop handles it
            response_schema=schema_cls,
        )
        total_latency_ms += latency_ms

        # ── Structure guard ──────────────────────────────────────────────────
        try:
            validate_output(content_type, parsed)
            print(
                f"[grounded_generation_pipeline] Structure guard passed "
                f"(content_type={content_type}, attempt={attempt})"
            )
            return parsed, total_latency_ms

        except StructureError as exc:
            print(
                f"[grounded_generation_pipeline] Structure guard FAILED "
                f"(content_type={content_type}, attempt={attempt}): {exc}"
            )
            if attempt == 0:
                # Inject the error message and retry
                full_system_prompt = full_system_prompt + retry_message(exc)
                continue
            # Second failure — give up
            raise RuntimeError(
                f"Structure validation failed after 2 attempts for "
                f"content_type={content_type!r}: {exc}"
            ) from exc

    # Should be unreachable, but satisfies type-checker
    raise RuntimeError("_call_gemini_structured: unexpected exit")  # pragma: no cover


# ── Python metadata assembly (A1) ─────────────────────────────────────────────

def _assemble_metadata(
    validated_sections: List[GroundedSection],
    included_chunk_ids: List[str],
) -> tuple[List[str], dict]:
    """
    Python-side assembly of chunk_ids_used and evidence_summary.
    These are NEVER taken from Gemini output.

    chunk_ids_used = distinct chunk_ids that appear in at least one FACT or DERIVED claim.
    """
    cited_in_grounded: set[str] = set()
    counts = {EvidenceLevel.FACT: 0, EvidenceLevel.DERIVED: 0, EvidenceLevel.UNSUPPORTED: 0}

    for section in validated_sections:
        for claim in section.claims:
            counts[claim.level] = counts.get(claim.level, 0) + 1
            if claim.level in (EvidenceLevel.FACT, EvidenceLevel.DERIVED):
                for cid in claim.chunk_ids:
                    if cid in included_chunk_ids:
                        cited_in_grounded.add(cid)

    chunk_ids_used = sorted(cited_in_grounded)
    total = sum(counts.values())
    evidence_summary = {
        "FACT":        counts[EvidenceLevel.FACT],
        "DERIVED":     counts[EvidenceLevel.DERIVED],
        "UNSUPPORTED": counts[EvidenceLevel.UNSUPPORTED],
        "total":       total,
    }
    return chunk_ids_used, evidence_summary


# ── Copy guard ────────────────────────────────────────────────────────────────

def _draft_claim_texts(draft) -> List[str]:
    return [c.text for s in draft.sections for c in s.claims]


def _backing_of(draft, evidence_package):
    """(blocked claims, mean support, measured by meaning) of a draft, verified against the evidence it cites (src/generation/claim_verifier.py)."""
    from src.generation import claim_verifier
    ids = {i.chunk_id for i in evidence_package.items}
    claims = [(c.text, [x for x in (c.chunk_ids or []) if x in ids],
               "inference" if getattr(c.level, "value", c.level) == "DERIVED" else "stated")
              for s in draft.sections for c in s.claims if claimed_as_statement(c.text)]
    # (by the numbers only: this compares a draft with its rewrite, and the answer that is kept is judged once, by the validator; a judge call for each of the two
    # drafts cost two model calls per answer)
    return claim_verifier.summarize(claim_verifier.verify_claims(claims, evidence_package.items, use_judge=False))


def claimed_as_statement(text: str) -> bool:
    from src.generation import claim_verifier
    return claim_verifier.is_statement(text)


def _is_not_worse_backed(first, rewrite, evidence_package) -> bool:
    """
    A rewrite is taken only if rewording did not cost the answer its backing: no more blocked claims than the first answer, and about the same
    support. (It used to be taken whenever it copied less, whether or not it kept the facts: a rewrite that dropped a fact or invented one passed.)
    """
    try:
        blocked1, support1, meaning1 = _backing_of(first, evidence_package)
        blocked2, support2, meaning2 = _backing_of(rewrite, evidence_package)
    except Exception as exc:  # noqa: BLE001 — if the comparison fails, the first answer stands
        print(f"[grounded_generation_pipeline] could not compare the rewrite with the first answer ({type(exc).__name__}); keeping the first.")
        return False
    keep = blocked2 <= blocked1
    if meaning1 and meaning2:            # (support by wording is not compared: it rates a faithful rewording below a copy)
        keep = keep and support2 >= support1 - cfg.COPY_REWRITE_SUPPORT_TOLERANCE
    from src.utils import stage_timing
    stage_timing.note("copy_guard", "rewrite taken" if keep else "rewrite rejected")
    print(f"[grounded_generation_pipeline] rewrite {'taken' if keep else 'rejected'}: blocked {blocked1}->{blocked2}, support {support1:.2f}->{support2:.2f}")
    return keep


def _rewrite_if_copied(draft, latency_ms, system_prompt, user_prompt, model_name, evidence_package):
    """Return (draft, latency): the original, or a rewritten draft if that copies less."""
    from src.generation.copy_guard import copy_ratio, find_copied_claims, rewrite_instruction

    min_run = cfg.COPY_MIN_RUN
    evidence_texts = [i.content or "" for i in evidence_package.items]
    claims = _draft_claim_texts(draft)
    before = copy_ratio(claims, evidence_texts, min_run)
    if before < cfg.COPY_RETRY_RATIO:
        return draft, latency_ms

    copied = find_copied_claims(claims, evidence_texts, min_run)
    print(f"[grounded_generation_pipeline] {len(copied)}/{len(claims)} claims copy the source; asking for one rewrite.")
    try:
        draft2, latency2 = _call_gemini(
            system_prompt=system_prompt + rewrite_instruction(copied, min_run),
            user_prompt=user_prompt,
            model_name=model_name,
            max_retries=0,
        )
    except RuntimeError as exc:
        print(f"[grounded_generation_pipeline] rewrite attempt failed ({exc}); keeping the first answer.")
        return draft, latency_ms

    after = copy_ratio(_draft_claim_texts(draft2), evidence_texts, min_run)
    if draft2.sections and after < before and _is_not_worse_backed(draft, draft2, evidence_package):
        return draft2, latency_ms + latency2
    return draft, latency_ms + latency2


def deliverable_ready_response(
    query: str,
    evidence_package: "EvidencePackage",
    deliverable_types: List[str],
    generation_model: str,
) -> GroundedResponse:
    """
    Stand-in for the grounded answer when every requested deliverable was generated AND validated.

    The deliverable card is what the user sees; a second full model call just to write a summary
    nobody displays cost several seconds per request. Provenance is kept: the evidence the
    deliverable was built from is listed as the sources used.
    """
    names = ", ".join(t.replace("_", " ").lower() for t in deliverable_types) or "deliverable"
    chunk_ids = [i.chunk_id for i in evidence_package.items]
    claim = CitedClaim(
        text=f"Your {names} is ready.",
        level=EvidenceLevel.DERIVED,
        chunk_ids=chunk_ids[:1],
        validation_note="Deliverable generated and validated; no separate summary was generated.",
    )
    return GroundedResponse(
        query=query,
        intent=IntentType.RECOMMENDATION.value,
        sections=[GroundedSection(label="Deliverable", claims=[claim])],
        flagged_claims=[],
        is_grounded=True,
        out_of_scope=False,
        chunk_ids_used=chunk_ids,
        evidence_summary={"FACT": 0, "DERIVED": 1, "UNSUPPORTED": 0, "total": 1},
        generation_model=generation_model,
        generation_latency_ms=0.0,
    )


# ── Main pipeline function ────────────────────────────────────────────────────

_FOLLOW_UP_BAD = re.compile(r"(\d|https?://|www\.|@|\[|\])")


def clean_follow_up(text: str) -> str:
    """
    The optional follow-up line is the one piece of model text that is not validated against
    evidence, so it is kept to what cannot carry a claim: a single short sentence with no figures,
    links or markup. Anything else is dropped.
    """
    text = " ".join((text or "").split())
    if not text or len(text.split()) > 30 or _FOLLOW_UP_BAD.search(text):
        return ""
    from src.conversation.discovery import is_generic
    if is_generic(text):           # "Would you like to know more about ...?" finds out nothing about what the user needs
        return ""
    if text.count("?") + text.count(".") + text.count("!") > 2:
        return ""
    return text


_FILLER_OPENER = re.compile(
    r"^(?:this|the)\s+(?:use case|approach|solution|capability|platform|system|initiative)\s+"
    r"(?:is designed to\s+|is intended to\s+|aims to\s+|seeks to\s+|works to\s+|involves\s+)?", re.I)


def tighten_one_liner(text: str) -> str:
    """
    "This use case improves self-service ..." becomes "Improves self-service ...": a list line starts with what the use
    case does. Asking the model for this was not reliable, so it is done here. Text without the filler is untouched.
    """
    cleaned = _FILLER_OPENER.sub("", (text or "").strip(), count=1)
    if cleaned == (text or "").strip() or not cleaned:
        return text
    return cleaned[0].upper() + cleaned[1:]


def specific_follow_up(labels: List[str]) -> str:
    """
    A question that finds out what the user needs, with choices taken from the answer itself. Used only when the model
    gave none, so a list or a set of ideas never ends without one.
    """
    names = []
    for label in labels:
        name = re.split(r"\s+[-–—:]\s+", str(label or "").strip())[0]
        name = " ".join(name.split()[:6]).rstrip(",;:.")
        if name and name.lower() not in {n.lower() for n in names} and not _FOLLOW_UP_BAD.search(name):
            names.append(name)
        if len(names) == 3:
            break
    if len(names) >= 2:
        choices = ", ".join(names[:-1]) + f" or {names[-1]}"
        return f"Which of these is closest to what you need: {choices}? Or tell me the problem you want to solve."
    return "What problem do you want to solve? Tell me, and I will point you to the closest use case."


def without_creation(intent_result, query: str, answer_mode: str = ""):
    """
    The system finds use cases and capabilities; it does not create use cases. A question the classifier read as "combine / apply /
    create / design / workflow" would have the writer COMPOSE an application for a sector the library does not cover, and the result looked
    like a real Econz use case. Outside the ideas route (which first picks real capabilities), such a question is answered only from what the
    library says: the synthesis and combination intents become an ordinary library answer. Nothing else changes.
    """
    from src.generation.intent_classifier import IntentClassification, _USE_CASE_PATTERNS

    if answer_mode in ("ideas", "refine") or intent_result.intent not in (IntentType.CROSS_DOMAIN_SYNTHESIS, IntentType.CAPABILITY_COMBINATION):
        return intent_result
    answer_as = IntentType.USE_CASE_DISCOVERY if _USE_CASE_PATTERNS.search(query or "") else IntentType.FACTUAL_LOOKUP
    print(f"[grounded_generation_pipeline] {intent_result.intent.value} answered as {answer_as.value}: the library answers, it does not compose use cases")
    return IntentClassification(
        intent=answer_as, confidence=intent_result.confidence, source="rules",
        reasoning=f"{intent_result.intent.value} is not composed: answered from what the library says.",
    )


def _intent_for_plan(plan: Any) -> "IntentType":
    """The intent family a plan's format belongs to (the rest of the pipeline is organised by intent)."""
    return {"list": IntentType.USE_CASE_DISCOVERY, "comparison": IntentType.COMPARISON,
            "recommendation": IntentType.RECOMMENDATION}.get(plan.key, IntentType.FACTUAL_LOOKUP)


def generate_grounded_response(
    query: str,
    evidence_package: "EvidencePackage",
    semantic_fallback_threshold: float = 0.70,
    knowledge_type: str = "",
    content_type: str = "",
    target_industry: str = "",
    conversation_context: str = "",
    answer_mode: str = "",
    guidance: str = "",
    evidence_judged: bool = False,
    concise: bool = False,
    answer_plan: Any = None,
    original_question: str = "",
    coverage: Optional[List[str]] = None,
) -> GroundedResponse:
    """
    Phase 6 entry point: convert a Phase 5 EvidencePackage into a GroundedResponse.

    `guidance`: what the solutions team said about answers to similar questions (see review_guidance.py).

    Args:
        query: User query string.
        evidence_package: Fully hydrated Phase 5 EvidencePackage.
        semantic_fallback_threshold: Confidence below which the LLM intent
            fallback is triggered (default 0.70).
        knowledge_type: Optional soft hint from RetrievalPlan (e.g. "sales_enablement",
            "use_cases", "technical"). Passed to intent_classifier and prompt_builder.
        content_type: One of "pitch_outline", "one_slide_summary", "email_draft".
            When set, Node 4 uses the fixed content-type schema and runs both
            structure + citation-leak guards before returning.
            When empty, the default GeminiResponseDraft schema is used (chat mode).

    Returns:
        GroundedResponse — always structured, never raises to the caller.
    """
    model_name = _get_generation_model()

    # NOTE: CHAT bypass is handled UPSTREAM in conversational_pipeline.py (Step 2a)
    # before retrieve_evidence() or generate_grounded_response() are ever called.
    # Repeating understand_query() here adds ~200-500ms latency on every query — removed.

    # ── Step 1: Validate evidence package ─────────────────────────────────────
    if evidence_package.final_count == 0:
        # For synthesis requests (cross-domain), return a qualified limitation
        # response with helpful next steps rather than a silent refusal.
        # For plain queries, return the standard OUT_OF_SCOPE response.
        _is_synthesis_ctx = (
            knowledge_type == "synthesis"
            or bool(target_industry)
        )
        if _is_synthesis_ctx:
            return _limitation_response(
                query=query,
                generation_model=model_name,
                target_industry=target_industry,
            )
        return _out_of_scope_response(
            query=query,
            generation_model=model_name,
            reason=(
                "No relevant evidence was found for this query. "
                "Try rephrasing or broadening the scope."
            ),
        )

    # ── Step 2: Intent classification ─────────────────────────────────────────
    if answer_mode == "refine":
        # The user is reworking the previous answer: no classification (it would read "explain the
        # use cases in brief" as a request to enumerate use cases). Keep the same intent family.
        from src.generation.intent_classifier import IntentClassification
        intent_result = IntentClassification(
            intent=IntentType.FACTUAL_LOOKUP, confidence=1.0, source="rules",
            reasoning="Refinement of the previous answer.",
        )
    elif answer_mode == "ideas":
        # Ideas from capabilities the library does have, for a topic it has no use case for (see
        # capability_ideas.py). The caller already chose the evidence, so there is nothing to classify.
        from src.generation.intent_classifier import IntentClassification
        intent_result = IntentClassification(
            intent=IntentType.CROSS_DOMAIN_SYNTHESIS, confidence=1.0, source="rules",
            reasoning="Ideas from existing capabilities.",
        )
    elif answer_plan is not None:
        # The understanding step already read what kind of answer is wanted (answer_plan.py): a second model call to classify the same
        # message is not made. The plan's kind picks the intent family the rest of the pipeline expects.
        from src.generation.intent_classifier import IntentClassification
        intent_result = IntentClassification(
            intent=_intent_for_plan(answer_plan), confidence=1.0, source="answer_plan",
            reasoning=f"the answer plan is '{answer_plan.key}' ({answer_plan.source})",
        )
    else:
        intent_result = classify_intent(
            query=query,
            evidence_package=evidence_package,
            semantic_fallback_threshold=semantic_fallback_threshold,
            knowledge_type=knowledge_type,
        )
    # The scope gate already read these documents and found that they cover the need: the quicker classifier, which
    # sees only the first words of each passage, does not get to refuse it.
    if evidence_judged and intent_result.intent == IntentType.OUT_OF_SCOPE:
        from src.generation.intent_classifier import IntentClassification
        intent_result = IntentClassification(
            intent=IntentType.FACTUAL_LOOKUP, confidence=intent_result.confidence, source="rules",
            reasoning="The scope gate found the library covers this.",
        )
    intent_result = without_creation(intent_result, query, answer_mode)
    print(
        f"[grounded_generation_pipeline] Intent: {intent_result.intent.value} "
        f"(confidence={intent_result.confidence:.2f}, source={intent_result.source})"
    )

    # If classifier itself says OUT_OF_SCOPE (empty package edge case)
    if intent_result.intent == IntentType.OUT_OF_SCOPE:
        return _out_of_scope_response(
            query=query,
            generation_model=model_name,
            reason=intent_result.reasoning,
        )

    # ── Step 3: Build prompt ───────────────────────────────────────────────────
    system_prompt, user_prompt, included_chunk_ids = build_prompt(
        query=query,
        evidence_package=evidence_package,
        intent=intent_result.intent,
        knowledge_type=knowledge_type,
        conversation_context=conversation_context,
        answer_mode=answer_mode,
        guidance=guidance,
        concise=concise,
        answer_plan=answer_plan,
        original_question=original_question,
        coverage=coverage,
    )

    if not included_chunk_ids:
        # Distinguish two failure modes:
        # A) Context budget exhausted — evidence was retrieved but the prompt
        #    builder could not fit any chunk within the token budget.
        #    Set recovery_hint=True so the caller can retry with a smaller,
        #    higher-relevance evidence set (compact context path).
        # B) Genuine empty evidence package — already handled above (Step 1).
        #    This branch therefore always represents case A.
        _is_synth_budget = knowledge_type == "synthesis" or bool(target_industry)
        if _is_synth_budget:
            print(
                "[grounded_generation_pipeline] Budget exhausted before any synthesis chunks "
                "could be included. Setting recovery_hint=True for caller retry."
            )
            return _limitation_response(
                query=query,
                generation_model=model_name,
                target_industry=target_industry,
                reason=(
                    "Evidence was retrieved but the context budget was exhausted before "
                    "any chunks could be included in the prompt. "
                    "A compact-context recovery pass will be attempted automatically."
                ),
                recovery_hint=True,  # signals caller to retry with a smaller evidence set
            )
        # Non-synthesis budget exhaustion: treat as out-of-scope with recovery hint
        print(
            "[grounded_generation_pipeline] Context budget exhausted (non-synthesis). "
            "Setting recovery_hint=True for caller retry."
        )
        return GroundedResponse(
            query=query,
            intent=intent_result.intent.value,
            sections=[
                GroundedSection(
                    label="Response",
                    claims=[
                        CitedClaim(
                            text=(
                                "Evidence was retrieved but the context budget was exhausted "
                                "before any chunks could be included. "
                                "Attempting compact-context recovery."
                            ),
                            level=EvidenceLevel.UNSUPPORTED,
                            chunk_ids=[],
                            validation_note="BUDGET_EXHAUSTED: recovery_hint=True.",
                        )
                    ],
                )
            ],
            is_grounded=False,
            out_of_scope=False,
            chunk_ids_used=[],
            evidence_summary={"FACT": 0, "DERIVED": 0, "UNSUPPORTED": 1, "total": 1},
            generation_model=model_name,
            generation_latency_ms=0.0,
            error="BUDGET_EXHAUSTED",
            recovery_hint=True,
        )

    # ── Step 4: Call Gemini (Node 4) ──────────────────────────────────────────
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return GroundedResponse(
            query=query,
            intent=intent_result.intent.value,
            sections=[],
            is_grounded=False,
            out_of_scope=False,
            chunk_ids_used=[],
            evidence_summary={"FACT": 0, "DERIVED": 0, "UNSUPPORTED": 0, "total": 0},
            generation_model=model_name,
            generation_latency_ms=0.0,
            error="GEMINI_API_KEY not set.",
        )

    # ── content_type path: fixed schema + structure guard + citation guard ─────
    if content_type and content_type in VALID_CONTENT_TYPES:
        print(
            f"[grounded_generation_pipeline] content_type={content_type!r} — "
            "using structured output path (Node 4)."
        )
        try:
            structured_output, latency_ms = _call_gemini_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model_name=model_name,
                content_type=content_type,
            )
        except RuntimeError as exc:
            return GroundedResponse(
                query=query,
                intent=intent_result.intent.value,
                sections=[],
                is_grounded=False,
                out_of_scope=False,
                chunk_ids_used=[],
                evidence_summary={"FACT": 0, "DERIVED": 0, "UNSUPPORTED": 0, "total": 0},
                generation_model=model_name,
                generation_latency_ms=0.0,
                error=str(exc),
            )
        # Return immediately — structured outputs bypass the GeminiResponseDraft
        # validation path (they go directly to render_output / Node 5).
        return GroundedResponse(
            query=query,
            intent=intent_result.intent.value,
            sections=[],               # structured output lives in structured_output
            flagged_claims=[],
            is_grounded=True,
            out_of_scope=False,
            chunk_ids_used=included_chunk_ids,
            evidence_summary={"FACT": 0, "DERIVED": 0, "UNSUPPORTED": 0, "total": 0},
            generation_model=model_name,
            generation_latency_ms=round(latency_ms, 2),
            structured_output=structured_output,
            content_type=content_type,
        )

    # ── Default chat/grounded path (no content_type) ──────────────────────────
    try:
        draft, latency_ms = _call_gemini(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model_name=model_name,
            max_retries=1,
        )
    except RuntimeError as exc:
        return GroundedResponse(
            query=query,
            intent=intent_result.intent.value,
            sections=[],
            is_grounded=False,
            out_of_scope=False,
            chunk_ids_used=[],
            evidence_summary={"FACT": 0, "DERIVED": 0, "UNSUPPORTED": 0, "total": 0},
            generation_model=model_name,
            generation_latency_ms=0.0,
            error=str(exc),
        )

    # ── Step 4b: copy guard ────────────────────────────────────────────────────
    # If the answer mostly reproduces the source text, ask the model ONCE to rewrite it. This costs
    # an extra call only when copying is detected (the style rules in the prompt make that rare).
    # (The natural style leaves a LIST of existing use cases, and ideas built from capabilities, as written: their lines are the library's own approved
    # wording, names and figures are protected anyway, and the rewrite cost a second full generation plus two more verification calls per answer, which put
    # these two answer kinds over the release gate's call and token budget. Prose answers keep the guard. COPY_GUARD_FOR_LISTS=true restores it everywhere.)
    from src.utils import stage_timing
    _skip_copy_guard = (cfg.ANSWER_STYLE == "natural" and not cfg.COPY_GUARD_FOR_LISTS
                        and (intent_result.intent == IntentType.USE_CASE_DISCOVERY or answer_mode == "ideas"))
    if _skip_copy_guard:
        stage_timing.note("copy_guard", "skipped (list or ideas)")
    else:
        draft, latency_ms = _rewrite_if_copied(
            draft, latency_ms, system_prompt, user_prompt, model_name, evidence_package,
        )

    # ── Step 5: Validate response ──────────────────────────────────────────────
    validated_sections, validation_result = validate_response(
        draft=draft,
        evidence_package=evidence_package,
        knowledge_type=knowledge_type,
    )
    print(
        f"[grounded_generation_pipeline] Validation: "
        f"FACT={validation_result.audit_summary.get('FACT', 0)}, "
        f"DERIVED={validation_result.audit_summary.get('DERIVED', 0)}, "
        f"UNSUPPORTED={validation_result.audit_summary.get('UNSUPPORTED', 0)}, "
        f"is_valid={validation_result.is_valid}"
    )

    # ── Step 6: Python-assembled metadata (A1) ────────────────────────────────
    chunk_ids_used, evidence_summary = _assemble_metadata(
        validated_sections=validated_sections,
        included_chunk_ids=included_chunk_ids,
    )

    # How well the claims are backed by the library text they cite, measured on the model's own wording (before the lines are relabelled or
    # reworded for readers). The guard against invented use cases and the "Generated use case" label use this, not the model's DERIVED labels.
    from src.generation.library_support import answer_support
    _library_support = answer_support(validated_sections, getattr(evidence_package, "items", []))

    _is_list = intent_result.intent == IntentType.USE_CASE_DISCOVERY
    _shaped = answer_plan is not None and not answer_plan.keep_template and answer_mode not in ("refine", "ideas")
    from src.config import cfg as _style
    _natural = _style.ANSWER_STYLE != "legacy"

    if _natural:
        # The natural style keeps what the writer wrote: no relabelling into Challenge / Solution / Outcome, no rewrite for a non-technical reader
        # (technical terms stay), no cap on sentences or sections. Repetition is the one thing removed, and only repetition: see dedupe_sections.
        from src.generation.tighten import dedupe_sections
        _removed = dedupe_sections(validated_sections)
        from src.utils import stage_timing as _timing
        _timing.note("claims", {**{k.lower(): v for k, v in validation_result.audit_summary.items() if k != "total"}, "merged_repeats": _removed})
        if _removed:
            print(f"[grounded_generation_pipeline] {_removed} repeated statement(s) merged (nothing they cited or named is lost)")
            chunk_ids_used, evidence_summary = _assemble_metadata(validated_sections, included_chunk_ids)
    else:
        from src.generation.claim_labels import label_unlabelled_claims
        if not _is_list and not _shaped:        # a list is name + one plain line; a shaped answer has its own layout: no Challenge / Solution / Outcome labels
            label_unlabelled_claims(validated_sections)     # one consistent Challenge / Solution / Outcome layout
        else:
            for _section in validated_sections:
                for _claim in _section.claims:
                    _claim.text = tighten_one_liner(_claim.text)

        # The Solution says what the customer's people get, not which tools do what. Runs on every answer: a question about one use case
        # is classed as a list but is written in the full Challenge / Solution / Outcome layout. (Only tool names count in a one-line list.)
        from src.generation.plain_language import plain_language_pass
        plain_language_pass(validated_sections, query, technical=(answer_plan.technical if answer_plan is not None else None))

        # Short answers: drop repeated and surplus lines (a complete list and a rework keep their own length). The cited
        # chunks and the counts then describe what is actually shown.
        if concise and not _is_list and answer_mode != "refine":
            from src.generation.tighten import tighten_sections
            _removed = tighten_sections(validated_sections, other_limit=(answer_plan.max_claims if _shaped and answer_plan.max_claims else None))
            if _removed:
                print(f"[grounded_generation_pipeline] {_removed} repeated or surplus line(s) removed")
                chunk_ids_used, evidence_summary = _assemble_metadata(validated_sections, included_chunk_ids)

    # A follow-up is offered when it would help. The legacy style always ended a list, ideas or a synthesis with a discovery question; the natural
    # style does that for ideas and for a list of use cases (an open request that the answer cannot yet fit to the person's goal; the release gate holds
    # that), and for nothing else.
    _follow_up = clean_follow_up(getattr(draft, "follow_up", ""))
    if answer_plan is not None and not answer_plan.follow_up:
        _follow_up = ""
    _always_ask = (answer_mode == "ideas" or _is_list) if _natural else (
        _is_list or answer_mode == "ideas" or intent_result.intent == IntentType.CROSS_DOMAIN_SYNTHESIS)
    if not _follow_up and validated_sections and _always_ask:
        _follow_up = specific_follow_up([s.label for s in validated_sections])

    _not_covered = [" ".join(str(x).split())[:200] for x in (getattr(draft, "not_covered", None) or []) if str(x).strip()][:6]
    return GroundedResponse(
        query=query,
        intent=intent_result.intent.value,
        sections=validated_sections,
        not_covered=_not_covered if (answer_plan is not None or answer_mode == "ideas") else [],
        answer_type=answer_plan.key if answer_plan is not None else "",
        flagged_claims=validation_result.flagged_claims,
        is_grounded=validation_result.is_valid,
        out_of_scope=False,
        # A1: all metadata from Python, not Gemini
        chunk_ids_used=chunk_ids_used,
        evidence_summary=evidence_summary,
        generation_model=model_name,
        generation_latency_ms=round(latency_ms, 2),
        follow_up=_follow_up,
        library_support=_library_support,
    )
