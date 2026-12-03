"""
src/generation/content_agent/agent.py

Content & Deliverable Sub-Agent — core generation logic.

Invoked ONLY when Query Intelligence has set a non-NONE deliverable_type.
This agent does NOT decide whether to run — that decision was made upstream.

Receives:
  - generation_view  (List[GenerationView]) — text-only, all IDs stripped
  - lineage_view     (List[LineageView])    — full metadata, for source_documents only
  - deliverable_type (set by Query Intelligence)
  - template         (ResolvedTemplate from TemplateResolver with DB layouts/fields)

Five generation paths:
  EMAIL, PITCH, DOCUMENT, ONE_SLIDE, PRESENTATION

Guards run on every output (both in order):
  1. Structure guard (22b) — ONE_SLIDE / PRESENTATION only
  2. Citation-leak guard (22a) — all string fields

Retry-once-then-fail-closed on guard failure.
"""
from __future__ import annotations

import contextvars
import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from src.generation.content_agent.context_adapter import ContextAdapter
from src.generation.grounded_generation_pipeline import GenerationCancelled
from src.generation.content_agent.models import (
    DeliverableContent,
    DeliverableIntent,
    DeliverableRequest,
    DeliverableResult,
    DeliverableType,
    GenerationView,
    LineageView,
    OptimizedContext,
    TemplateInfo,
)
from src.generation.content_agent.template_resolver import ResolvedTemplate
from src.generation.content_agent.validator import DeliverableValidator, ValidationResult


# ── Prompt helpers ────────────────────────────────────────────────────────────

def _format_context(generation_view: List[GenerationView], max_chars: int = 5000) -> str:
    return ContextAdapter.format_for_prompt(generation_view, max_chars=max_chars)


def _build_provenance_context(lineage_view) -> str:
    """
    Build a compact allowed-source-reference block from LineageView objects.
    Exposes only: source_uri (basename), section, doc_type, industry.
    chunk_id and document_id are NEVER passed to the LLM.
    Returns empty string when no lineage is available.
    """
    if not lineage_view:
        return ""
    lines = ["\n## ALLOWED SOURCE REFERENCES (use ONLY these — do not invent others):"]
    for i, lv in enumerate(lineage_view, 1):
        ref = f"[SRC-{i}]"
        parts = [ref]
        uri = getattr(lv, 'source_uri', '') or ''
        sec = getattr(lv, 'section', '') or ''
        dt  = getattr(lv, 'doc_type', '') or ''
        ind = getattr(lv, 'industry', '') or ''
        if uri:  parts.append(f"file={uri.split('/')[-1]}")
        if sec:  parts.append(f"section={sec!r}")
        if dt:   parts.append(f"type={dt}")
        if ind:  parts.append(f"industry={ind}")
        lines.append("  " + " | ".join(parts))
    lines.append(
        "In Source/Section cells, use the [SRC-N] label or the filename shown above. "
        "Do NOT use any other identifier."
    )
    return "\n".join(lines)


# What the user and assistant discussed before this request, and who the email is for. Set by
# run_content_agent for the duration of one generation, so every prompt below picks it up without each
# generator needing extra parameters.
_CONVERSATION: contextvars.ContextVar[str] = contextvars.ContextVar("agent_conversation", default="")
_EMAIL_CTX: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar("agent_email_ctx", default=None)


def _company_name() -> str:
    from src.config import cfg
    return cfg.COMPANY_NAME


def _with_conversation(user_prompt: str) -> str:
    convo = _CONVERSATION.get()
    if not convo:
        return user_prompt
    return (
        f"{user_prompt}\n\n## Conversation so far (context, NOT evidence)\n{convo}\n"
        "The deliverable must stay on the customer, industry and use case discussed above. Take facts only "
        "from the Knowledge Context; never invent customer names, people or companies."
    )


def _gemini_json(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    """Call Gemini with JSON response mode. Returns parsed dict."""
    user_prompt = _with_conversation(user_prompt)
    from src.config import cfg
    from src.utils.gemini_client import get_gemini_client, thinking_kwargs
    client = get_gemini_client()
    response = client.models.generate_content(
        model=cfg.GENERATION_MODEL,
        contents=user_prompt,
        config={
            "system_instruction": system_prompt,
            "response_mime_type": "application/json",
            "http_options": {"timeout": cfg.LLM_TIMEOUT_MS},
            **thinking_kwargs(),
        },
    )
    if not response.text:
        raise RuntimeError("The model returned an empty response.")
    raw = response.text.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    return json.loads(raw)


def _gemini_text(system_prompt: str, user_prompt: str) -> str:
    """Call Gemini in plain text mode."""
    user_prompt = _with_conversation(user_prompt)
    from src.config import cfg
    from src.utils.gemini_client import get_gemini_client, thinking_kwargs
    client = get_gemini_client()
    response = client.models.generate_content(
        model=cfg.GENERATION_MODEL,
        contents=user_prompt,
        config={
            "system_instruction": system_prompt,
            "http_options": {"timeout": cfg.LLM_TIMEOUT_MS},
            **thinking_kwargs(),
        },
    )
    if not response.text:
        raise RuntimeError("The model returned an empty response.")
    return response.text.strip()


# ── EMAIL Generation ──────────────────────────────────────────────────────────

_EMAIL_SYSTEM = """\
You are a senior B2B sales rep at Econz, a Google Cloud Premier Partner, writing a tailored outreach email
about ONE specific use case: the one in the conversation and the Knowledge Context (never a generic pitch).

Output ONLY a JSON object with EXACTLY these fields:
{
  "subject": "<8 words max. Names the use case or its business problem. Not generic.>",
  "greeting": "Hi there,",
  "body": "<Three short paragraphs separated by a blank line (\\n\\n), plain text, no headings or bullets:
    1. THE CHALLENGE (1-2 sentences): the problem this use case addresses for the recipient's industry or company.
    2. THE SOLUTION (2-3 sentences): what Econz would build, how it works, and the Google Cloud technologies the Knowledge Context names.
    3. THE OUTCOME (1-2 sentences): the business result the Knowledge Context supports, stated as a potential benefit to validate.>",
  "cta": "<One sentence proposing a specific next step, e.g. a 20-minute call this week. A question or a clear ask.>",
  "sign_off": "Best,"
}

Hard rules:
- 90-140 words in the body in total. Conversational and specific, not salesy; no clichés ("hope this finds you well").
- If the RECIPIENT block names a company, refer to it by name once. Never invent a recipient, client, case study, quote, percentage, saving or ROI figure.
- Every claim must come from the Knowledge Context. Do NOT include [brackets], source IDs, headings or bullet points.
- greeting and sign_off are replaced by the system with the real recipient and sender; leave them as shown.
"""


# The library's four email scenarios (email_type.py). Template A is the original cold-outreach prompt above, unchanged. B, C and D
# have their own shape, because one shape served only A: an invite never mentioned the webinar, a follow-up never knew what was
# discussed and made up an attachment.
_EMAIL_COMMON_RULES = """\
- If the RECIPIENT block names a company, refer to it by name once. Never invent a recipient, client, case study, quote, percentage, saving or ROI figure.
- Every claim about Econz or the use case must come from the Knowledge Context. Do NOT include [brackets], source IDs, headings or bullet points.
- Everything about the call, the event or the executive comes ONLY from the RECIPIENT block. Never invent what was discussed, a date, a time, a link, a speaker or an agenda. A detail that is not provided is left out, never guessed.
- Never say anything is attached, enclosed or being sent with this email, and never mention other clients, "similar organisations" or past projects.
- Never write "as agreed" (or say anything was agreed) unless the RECIPIENT block says it was: what was DISCUSSED is not what was AGREED.
- greeting and sign_off are replaced by the system with the real recipient and sender; leave them as shown.
"""

_EMAIL_SPECS = {
    "follow_up": {
        "what": "a FOLLOW-UP email after a discovery call or demo, about ONE specific use case: the one in the conversation and the Knowledge Context",
        "subject": "<8 words max. A follow-up on the call, naming the use case or topic. Not generic.>",
        "body": ("<Three short paragraphs separated by a blank line (\\n\\n), plain text, no headings or bullets:\n"
                 "    1. THANKS AND RECAP (1-2 sentences): thank them for the time and recap what was discussed, using ONLY the Discussed line of the RECIPIENT block. "
                 "If it is not provided, refer only to the conversation about the use case and say nothing specific about what was said.\n"
                 "    2. HOW WE CAN HELP (2-3 sentences): what Econz would build for that use case and the Google Cloud technologies the Knowledge Context names, "
                 "stated as what Econz can do, never as something already sent or done.\n"
                 "    3. NEXT STEP (1 sentence): the Agreed next step line if provided, otherwise one specific proposal such as a working session to scope a pilot.>"),
        "cta": "<One sentence confirming the next step as a question or clear ask.>",
        "rules": "- 80-130 words in the body in total. Warm and specific, not salesy; no clichés (\"hope this finds you well\").\n",
    },
    "event_invite": {
        "what": "a short INVITATION email (a webinar, workshop or event) or a re-engagement nudge, not a sales pitch",
        "subject": "<8 words max. Names the event or its topic from the Event line. Not generic.>",
        "body": ("<Two or three short paragraphs separated by a blank line (\\n\\n), plain text, no headings or bullets:\n"
                 "    1. THE INVITE (1-2 sentences): what the event is, using ONLY the Event, Date and time and Registration link lines of the RECIPIENT block. "
                 "State only what is provided. If the date, time or link is not provided, do not guess: say you will send them, or ask them to reply for the details.\n"
                 "    2. WHY IT IS RELEVANT (1-2 sentences): tie the event topic to one challenge or capability in the Knowledge Context for the recipient's industry.\n"
                 "    3. ONLY if the Also mention line says they were in touch before: one light re-engagement sentence. Otherwise write just the first two "
                 "paragraphs and NEVER suggest, hint or ask whether they have been in touch before.>"),
        "cta": "<One sentence: register with the link if one is provided, otherwise reply to this email for the details.>",
        "rules": "- 60-110 words in the body in total. Friendly and brief; this is an invitation, not a three-paragraph pitch.\n",
    },
    "exec_nurture": {
        "what": "an EXECUTIVE-LEVEL NURTURE note: a point of view for a senior person, not a sales pitch",
        "subject": "<8 words max. Names the topic. Not generic.>",
        "body": ("<Two short paragraphs separated by a blank line (\\n\\n), plain text, no headings or bullets:\n"
                 "    1. A POINT OF VIEW (2-3 sentences) on the Topic line of the RECIPIENT block (otherwise the use case in the conversation) for someone in the "
                 "recipient's role or an executive, grounded in the Knowledge Context.\n"
                 "    2. WHAT WE SEE (1-2 sentences): how organisations approach it with Google Cloud, only as far as the Knowledge Context supports, "
                 "stated as a potential benefit to validate.>"),
        "cta": "<One soft, optional sentence: an offer to share a short note or to hold a brief executive briefing. No pilot or sales-call push.>",
        "rules": "- 80-120 words in the body in total. Thoughtful and senior in tone; no product pitch, no urgency.\n",
    },
}


def _email_system(kind: str) -> str:
    """The system prompt for a scenario; cold outreach (and an unspecified scenario) keeps the original prompt exactly."""
    spec = _EMAIL_SPECS.get(kind)
    if not spec:
        return _EMAIL_SYSTEM
    return ("You are a senior B2B sales rep at Econz, a Google Cloud Premier Partner, writing " + spec["what"] + ".\n\n"
            "Output ONLY a JSON object with EXACTLY these fields:\n{\n"
            '  "subject": "' + spec["subject"] + '",\n  "greeting": "Hi there,",\n  "body": "' + spec["body"] + '",\n'
            '  "cta": "' + spec["cta"] + '",\n  "sign_off": "Best,"\n}\n\nHard rules:\n' + spec["rules"] + _EMAIL_COMMON_RULES)


_EMAIL_DETAIL_LINES = (("recipient_name", "Name"), ("recipient_role", "Role"), ("company", "Company"), ("client_id", "Client ID"),
                       ("discussed", "Discussed"), ("next_step", "Agreed next step"), ("event_name", "Event"),
                       ("event_when", "Date and time"), ("event_link", "Registration link"), ("topic", "Topic"),
                       ("notes", "Also mention"))


# Sentences a model adds out of habit that state something the user never said. Removed after generation, whatever the prompt says.
_INVENTED_ALWAYS = re.compile(
    r"\b(attach\w*|enclos\w*|similar (?:institutions|organi[sz]ations|companies|clients|banks|retailers)|other (?:clients|customers)|"
    r"I (?:talk|speak|work) (?:to|with)\b|(?:our|my) past (?:projects|work with))", re.I)
_INVENTED_EARLIER_CONTACT = re.compile(
    r"\b(we (?:were|have been|had been|are) in touch|in touch (?:before|earlier|previously)|(?:our|an) (?:earlier|previous|last|recent) "
    r"(?:conversations?|discussions?|chat|contact)|(?:earlier|previous) (?:conversations?|discussions?|contact)|when we (?:last )?(?:spoke|met|talked)|"
    r"if you were in touch)", re.I)
_INVENTED_AGREEMENT = re.compile(r"\b(as (?:we )?(?:agreed|discussed)|per our (?:discussion|conversation|call)|you (?:mentioned|told me|said))\b", re.I)
_INVENTED_AGREED = re.compile(r"\bas (?:we |you )?(?:had )?agreed\b", re.I)
_INVENTED_PROMISE = re.compile(r"\bI(?:'ll| will) (?:send|share|follow up|get back)\b", re.I)
_SAFE_CTA = {"follow_up": "Would a short call to agree the next step be useful?",
             "event_invite": "Reply to this email and I will send you the details.",
             "exec_nurture": "Would a short note on this be of interest?"}


def _drop_unsupported_claims(result: Dict[str, Any], details: Dict[str, Any], kind: str) -> Dict[str, Any]:
    """
    Remove sentences that state what the user never provided: an attachment, other clients, earlier contact (invite and nurture),
    an agreement or a promise (follow-up without call details). Applied to follow-up, invite and nurture emails only; the
    greeting and sign-off are the system's. A call-to-action that does it is replaced by a plain one.
    """
    if kind not in _EMAIL_SPECS or not isinstance(result, dict):
        return result
    given = " ".join(str(v) for v in details.values() if v).lower()
    banned = [_INVENTED_ALWAYS]
    if kind in ("event_invite", "exec_nurture") and not re.search(r"in touch|spoke|met |earlier|before|previous", given):
        banned.append(_INVENTED_EARLIER_CONTACT)
    if kind == "follow_up" and not (details.get("discussed") or details.get("next_step")):
        banned += [_INVENTED_AGREEMENT, _INVENTED_PROMISE]
    if kind == "follow_up" and details.get("discussed") and not details.get("next_step"):
        banned.append(_INVENTED_PROMISE)
    if kind == "follow_up" and "agree" not in given:
        banned.append(_INVENTED_AGREED)          # what was discussed is given; that anything was AGREED is not
    removed = []

    def clean(text: str) -> str:
        paragraphs = []
        for para in (text or "").split("\n\n"):
            kept = []
            for sentence in re.split(r"(?<=[.!?])\s+", para.strip()):
                if sentence and any(p.search(sentence) for p in banned):
                    removed.append(sentence)
                elif sentence:
                    kept.append(sentence)
            if kept:
                paragraphs.append(" ".join(kept))
        return "\n\n".join(paragraphs)

    body = clean(result.get("body", ""))
    cta = result.get("cta", "") or ""
    if cta and any(p.search(cta) for p in banned):
        removed.append(cta)
        cta = _SAFE_CTA[kind]
    if removed and body.strip():
        print(f"[agent] email: removed {len(removed)} sentence(s) that stated something the user did not provide: {[r[:60] for r in removed]}")
        return {**result, "body": body, "cta": cta}
    return result


def _generate_email(
    generation_view: List[GenerationView],
    template: ResolvedTemplate,
    audience: str,
    industry: str,
    query: str,
) -> Dict[str, Any]:
    from src.conversation import email_type as _etype
    context_text = _format_context(generation_view)
    ctx = _EMAIL_CTX.get() or {}
    details = ctx.get("details") or {}
    sender = ctx.get("sender") or {}
    kind = details.get("email_type") or ""
    template_section = (
        f"\n\n## Industry Communication Guidance:\n{template.template_text}"
        if template.is_available and template.template_text
        else ""
    )
    if template_section and kind in _EMAIL_SPECS:
        template_section += (f"\n\nFor this email, follow the pattern of \"{_etype.TEMPLATES[kind]}\" in the guidance above for tone and "
                             "structure, wherever it fits the rules in your instructions.")
    recipient_lines = [f"{label}: {details[key]}" for key, label in _EMAIL_DETAIL_LINES if details.get(key)]
    if kind == "follow_up" and not details.get("discussed"):
        recipient_lines.append("Discussed: not provided (keep the recap to the use case and say nothing specific about what was said)")
    if kind == "event_invite" and not (details.get("event_when") or details.get("event_link")):
        recipient_lines.append("Date, time and link: not provided (do not guess them; say you will send them or ask them to reply)")
    recipient_block = "\n".join(recipient_lines) or "not provided: write for the audience and industry, without naming anyone"
    intro = "Write a consultative sales outreach email" if kind not in _EMAIL_SPECS else f"Write a {_etype.LABELS[kind]}"
    user_prompt = (
        f"{intro} for: {query}\n"
        f"Audience: {audience or 'Executive Decision Maker'}\n"
        f"Industry: {industry}\n"
        f"\n## RECIPIENT\n{recipient_block}\n"
        f"\n## Knowledge Context (Ground truth facts only):\n{context_text}"
        f"{template_section}"
    )
    result = _drop_unsupported_claims(_gemini_json(_email_system(kind), user_prompt), details, kind)
    if isinstance(result, dict):
        # The model never writes the people: the greeting is the real recipient, the sign-off is the
        # signed-in sender.
        first = (details.get("recipient_name") or "").strip().split(" ")[0] if details.get("recipient_name") else ""
        result["greeting"] = f"Hi {first}," if first else "Hi there,"
        sig = [x for x in ((sender.get("name") or "").strip(), (sender.get("email") or "").strip()) if x]
        result["sign_off"] = "Best,\n" + "\n".join(sig) if sig else "Best regards,\n" + _company_name()
    return result


# ── PITCH Generation ──────────────────────────────────────────────────────────

_PITCH_SYSTEM = """\
You are a senior enterprise sales rep at Econz (Google Cloud Premier Partner) preparing a spoken call script.
The script is READ ALOUD on a call, so write for the ear: short natural sentences, no jargon walls.

TAILORING (read the user's request carefully):
- Match the industry, the specific solution / use case, the audience and the call length the request names.
- If a duration is named, scale the amount of text to it (about 130 spoken words per minute). If an
  audience or an emphasis is named, honour it. If none is named, assume a ~2-minute discovery-call
  opener for a business decision maker.
- Stay on the use case the request names. Do NOT drift to a different use case just because it also
  appears in the knowledge context.

Output ONLY a JSON object with EXACTLY these fields:
{
  "opening": "<Spoken hook: 1-2 sentences tied to a challenge this audience recognises, then the business problem it creates.>",
  "positioning": "<The proposed solution in plain language: what Econz would do for this use case. Name only capabilities that appear in the knowledge context.>",
  "discovery_questions": ["<open-ended question that surfaces the pain, its impact, or the current approach>"],
  "value_proposition": "<The business value the knowledge context supports, plus a realistic limitation: say what still has to be proven in a pilot.>",
  "objection_handling": [],
  "differentiation": "<Why Econz: only credentials, partnerships or capabilities stated in the knowledge context.>",
  "close": "<ONE spoken sentence: a specific next step or meeting request.>"
}

GROUNDING RULES (strict):
- Use only facts present in the Knowledge Context.
- NEVER invent customer engagements, client names, deployments, case studies, quotes, testimonials,
  certifications, partnerships, percentages, savings, ROI or any other number.
- If the context has no figure for a benefit, describe it qualitatively and present it as a
  potential benefit to validate in a pilot. Keep verified capabilities and potential benefits distinct.

FORMAT RULES:
- discovery_questions: 1-3 questions, each 20 words or fewer; use more only for longer calls.
- objection_handling: leave as [] unless the request asks for it or the context makes a specific
  objection likely; if used, each item is an objection plus a short honest reframe.
- Do NOT put document IDs, [brackets], headings or bullet characters inside string values.
"""


def _generate_pitch(
    generation_view: List[GenerationView],
    template: ResolvedTemplate,
    audience: str,
    industry: str,
    query: str,
) -> Dict[str, Any]:
    context_text = _format_context(generation_view)
    template_section = (
        f"\n\n## Pitch Script Structure (use for guidance, do not copy):\n{template.template_text}"
        if template.is_available and template.template_text
        else ""
    )
    user_prompt = (
        f"Write a sales pitch for: {query}\n"
        f"Audience: {audience or 'as stated in the request, otherwise a business decision maker'}\n"
        f"Industry: {industry or 'as stated in the request'}\n"
        f"\n## Knowledge Context:\n{context_text}"
        f"{template_section}"
    )
    return _gemini_json(_PITCH_SYSTEM, user_prompt)


# ── PITCH revision ────────────────────────────────────────────────────────────

_PITCH_REVISE_SYSTEM = """\
You are revising an existing sales call script for Econz (Google Cloud Premier Partner).

You receive the CURRENT_PITCH (JSON), the user's REVISION_INSTRUCTION, the original request it was
written for, and the Knowledge Context.

HOW TO REVISE:
- Carry out REVISION_INSTRUCTION with a real change; never return the pitch unchanged.
- Change only what the instruction requires. Keep wording, structure and facts that are still valid.
- The instruction may change tone, length or call duration, audience, which use case or aspect is
  emphasised, or add / remove a section. When it conflicts with the original request, the
  instruction wins; anything it does not mention (industry, use case, audience, duration) stays as
  it is in CURRENT_PITCH.
- To remove a section, return it empty: [] for objection_handling, "" for differentiation. No other
  section may be emptied.
- Keep it natural for speaking aloud.

GROUNDING RULES (strict):
- Facts may stay if they are in the Knowledge Context or were already in CURRENT_PITCH and remain
  supported. New or re-emphasised claims must come from the Knowledge Context.
- NEVER invent customer engagements, client names, deployments, case studies, quotes, certifications,
  partnerships, percentages, savings, ROI or any other number. If the instruction asks for something
  the context cannot support, write it qualitatively as a potential benefit for a pilot to validate.
- If the instruction asks to remove unsupported or unverified claims, delete every statement the
  Knowledge Context does not support.
- Do NOT put document IDs, [brackets], headings or bullet characters inside string values.

Output ONLY a JSON object with EXACTLY these fields: opening, positioning, discovery_questions
(list), value_proposition, objection_handling (list), differentiation, close.
"""


def _revise_pitch(
    generation_view: List[GenerationView],
    template: ResolvedTemplate,
    audience: str,
    industry: str,
    instruction: str,
    current_pitch: Optional[Dict[str, Any]] = None,
    original_request: str = "",
) -> Dict[str, Any]:
    """Revise ``current_pitch`` per ``instruction`` using the same grounded context."""
    context_text = _format_context(generation_view)
    user_prompt = (
        f"CURRENT_PITCH:\n{json.dumps(current_pitch or {}, ensure_ascii=False, indent=2)}\n\n"
        f"REVISION_INSTRUCTION: {instruction}\n\n"
        f"ORIGINAL_REQUEST: {original_request or 'not available'}\n"
        f"Audience: {audience or 'keep as in CURRENT_PITCH'}\n"
        f"Industry: {industry or 'keep as in CURRENT_PITCH'}\n"
        f"\n## Knowledge Context:\n{context_text}"
    )
    return _gemini_json(_PITCH_REVISE_SYSTEM, user_prompt)


_DECK_LIMITS = """\
LENGTH LIMITS (precise, to the point; text that does not fit the slide is cut, so stay under these):
- Subtitles at most 10 words. Card, stage and step titles at most 3 words. Landscape chips, themes and tech names at most 2 words and 22 characters (they sit in small pills).
- pain_point impact, flow description and recommendation reason: one sentence of at most 14 words.
- our_approach step description: at most 60 CHARACTERS (two short lines). callout: at most 100 characters. pain_point impact: at most 80 characters. what_it_does items: at most 12 words. the_problem: at most 22 words. key_message: at most 18 words.
- who_decides: a role of at most 4 words. Outcomes: at most 3 words and 24 characters each (they sit in small pills). Metric label at most 3 words, caption at most 8 words.
- Write each item in plain, exact wording: say the specific thing once, with no lead-in, hedging or repetition.

FILL EVERY SLOT (the template has fixed room, and an empty slot looks unfinished):
- current_state: exactly 5 pain_points and 6 landscape_systems. our_approach: exactly 4 steps.
- use_case_detail: at least 3 what_it_does items and exactly 4 outcomes. capabilities: exactly 6.
- architecture_glance: 4 or 5 flow stages. recommended_next_steps: exactly 3. by_the_numbers: exactly 4 metrics and 4 themes.
- Every item must be SPECIFIC and DIFFERENT: a named technology, data source, step, risk or result taken from the knowledge context. No generic filler ("improved efficiency", "better outcomes"), no repetition across slides.
"""


# ── Revising an email / document / presentation ───────────────────────────────

_REVISE_SYSTEM = """\
You are revising an existing {label} for {company} (Google Cloud Premier Partner).

You receive the CURRENT_DRAFT (JSON), the user's REVISION_INSTRUCTION, the original request it was
written for, and the Knowledge Context.

HOW TO REVISE:
- Carry out REVISION_INSTRUCTION with a real change; never return the draft unchanged.
- Change only what the instruction requires. Keep wording, structure and facts that are still valid.
- Return the WHOLE draft as a JSON object with exactly the same keys and nesting as CURRENT_DRAFT.
  Lists stay lists, objects keep their fields.
- When the instruction conflicts with the original request, the instruction wins; anything it does
  not mention (industry, use case, audience) stays as it is in CURRENT_DRAFT.
{type_rules}
GROUNDING RULES (strict):
- Facts may stay if they are in the Knowledge Context or were already in CURRENT_DRAFT and remain
  supported. New or re-emphasised claims must come from the Knowledge Context.
- NEVER invent customer engagements, client names, deployments, case studies, quotes, certifications,
  partnerships, percentages, savings, ROI or any other number. If the instruction asks for something
  the context cannot support, write it qualitatively as a potential benefit for a pilot to validate.
- Do NOT put document IDs, chunk IDs, [brackets] or source references inside string values.
"""

_REVISE_TYPE_RULES = {
    "EMAIL": (
        "- This is an email. Keep greeting and sign_off exactly as they are (they name the real recipient and "
        "the real sender) unless the instruction is about them. The body stays plain text, paragraphs separated "
        "by a blank line, with no headings or bullets."
    ),
    "DOCUMENT": (
        "- This is a document. Keep every section."
    ),
    "PRESENTATION": (
        "- This is a presentation: a 'slides' list. Every slide keeps its slide_type. Do not add, remove or "
        "repeat slides unless the instruction asks for it (a deck is 5 to 10 slides and always keeps its "
        "architecture_glance and recommended_next_steps slides). Do not add a closing or contact slide.\n"
        "- When the instruction names ONE slide (by number, by position such as 'the second slide' or 'last slide', or by its "
        "title), change ONLY that slide and return every other slide exactly as it is in CURRENT_DRAFT, word for word.\n"
        "- Slide text must stay inside its template slot:\n" + _DECK_LIMITS
    ),
}

_REVISE_LABEL = {"EMAIL": "outreach email", "DOCUMENT": "document", "PRESENTATION": "presentation"}


def _revise_deliverable(
    generation_view: List[GenerationView],
    template: ResolvedTemplate,
    audience: str,
    industry: str,
    instruction: str,
    current: Optional[Dict[str, Any]] = None,
    original_request: str = "",
    dtype_value: str = "DOCUMENT",
) -> Dict[str, Any]:
    """Revise ``current`` (an EMAIL, DOCUMENT or PRESENTATION) per ``instruction`` from the same evidence."""
    # Keys that start with an underscore are bookkeeping added after validation (e.g. _format), never
    # content: the model neither sees nor returns them.
    one_page = (current or {}).get("_format") == "one_pager"
    current = {k: v for k, v in (current or {}).items() if not str(k).startswith("_")}
    context_text = (_build_document_context(generation_view) if dtype_value == "DOCUMENT"
                    else _format_context(generation_view))
    system = _REVISE_SYSTEM.format(
        label=_REVISE_LABEL.get(dtype_value, "deliverable"),
        company=_company_name(),
        type_rules=_REVISE_TYPE_RULES.get(dtype_value, ""),
    )
    user_prompt = (
        f"CURRENT_DRAFT:\n{json.dumps(current, ensure_ascii=False, indent=2)}\n\n"
        f"REVISION_INSTRUCTION: {instruction}\n\n"
        f"ORIGINAL_REQUEST: {original_request or 'not available'}\n"
        f"Audience: {audience or 'keep as in CURRENT_DRAFT'}\n"
        f"Industry: {industry or 'keep as in CURRENT_DRAFT'}\n"
        + ("FORMAT: a one-page brief. Keep each part about as long as it is now and add no sections, "
           "unless the instruction asks.\n" if one_page else "")
        + f"\n## Knowledge Context:\n{context_text}"
    )
    result = _gemini_json(system, user_prompt)
    if not isinstance(result, dict):
        return {}
    result = {k: v for k, v in result.items() if not str(k).startswith("_")}

    if dtype_value == "PRESENTATION":
        if not isinstance(result.get("slides"), list):
            raise RuntimeError("The model did not return a 'slides' list.")
        result = _complete_presentation(result, context_text, original_request or instruction)
    elif dtype_value == "EMAIL":
        for key in ("greeting", "sign_off"):           # the real recipient / sender must never be lost
            if not (result.get(key) or "").strip() and current.get(key):
                result[key] = current[key]
    return result


# ── DOCUMENT Generation ───────────────────────────────────────────────────────

# Doc types that carry factual grounding for a solution document.
# Pitch scripts and email templates are for outreach, not factual sourcing.
_FACTUAL_DOC_TYPES = frozenset({
    "use-cases", "use_cases", "use-case", "technical-overview", "technical_overview",
    "company-overview", "company_overview", "one-pager", "one_pager",
    "capabilities", "architecture", "whitepaper", "case-study", "case_study",
    "",  # unknown/unclassified — include conservatively
})
_NON_FACTUAL_DOC_TYPES = frozenset({
    "email-templates", "email_templates", "email-template",
    "call-pitch-script", "call_pitch_script", "call-pitch",
    "pitch-script", "pitch_script",
})


def _build_document_context(
    generation_view: List[GenerationView],
    max_chars: int = 6000,
) -> str:
    """
    Build a factual-only context string for DOCUMENT generation.
    Excludes email templates and pitch scripts — those are outreach assets,
    not factual grounding for a solution brief.
    Uses the same category grouping as ContextAdapter.format_for_prompt
    but skips non-factual doc_type chunks.
    """
    from src.context.context_builder import KNOWLEDGE_CATEGORIES

    # Filter: only keep chunks from factual doc types
    factual_items = [
        item for item in generation_view
        if getattr(item, "doc_type", "") not in _NON_FACTUAL_DOC_TYPES
    ]
    if not factual_items:
        # Fallback: if all filtered out, use everything (better than empty context)
        factual_items = generation_view

    # Group by knowledge category
    grouped: dict[str, list[str]] = {}
    for item in factual_items:
        cat = item.knowledge_category or "general"
        grouped.setdefault(cat, []).append(item.text)

    parts: list[str] = []
    total = 0
    # Respect KNOWLEDGE_CATEGORIES ordering for consistency
    ordered_cats = [c for c in KNOWLEDGE_CATEGORIES if c in grouped]
    remainder = [c for c in grouped if c not in ordered_cats]
    for cat in ordered_cats + remainder:
        texts = grouped[cat]
        label = cat.replace("_", " ").title()
        block = f"## {label}\n" + "\n\n".join(texts)
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)

    return "\n\n".join(parts)


_DOCUMENT_SCHEMA_STR = """{
  "document_title": "<Clear, compelling title for the solution brief directly addressing the PRIMARY_TOPIC>",
  "document_subtitle": "<Concise one-line subtitle on the key business outcome>",
  "customer_name": "<Target organization profile or industry enterprise>",
  "key_message": "<A single impactful sentence summarizing what Econz will deliver and what outcome the client achieves>",
  "executive_summary": "<3-5 sentences: client situation, what Econz proposes, and key business outcomes, directly anchored to PRIMARY_TOPIC>",
  "current_situation": "<2-3 sentences describing current environment, manual processes, and technical constraints>",
  "challenges": [
    "<Challenge 1 with business impact>",
    "<Challenge 2 with business impact>",
    "<Challenge 3 with business impact>"
  ],
  "objectives": [
    "<Objective 1: Measurable or strategic goal>",
    "<Objective 2: Measurable or strategic goal>",
    "<Objective 3: Measurable or strategic goal>"
  ],
  "proposed_solution": "<1 substantive paragraph describing the overall architectural approach and Google Cloud + Econz solution>",
  "solution_components": [
    {
      "component": "<Component 1 Name, e.g. Data Ingestion Pipeline / FHIR Foundation / AI Processing Engine>",
      "what_it_does": "<Short description of the capability>",
      "products": "<Google Cloud / Econz Products, e.g. BigQuery, Vertex AI, Cloud Healthcare API>"
    },
    {
      "component": "<Component 2 Name>",
      "what_it_does": "<Short description of the capability>",
      "products": "<Google Cloud / Econz Products>"
    },
    {
      "component": "<Component 3 Name>",
      "what_it_does": "<Short description of the capability>",
      "products": "<Google Cloud / Econz Products>"
    }
  ],
  "how_it_works": [
    "Step one (Discover): <Assessment and architectural alignment>",
    "Step two (Design): <Solution design, data modeling, and security foundations>",
    "Step three (Deliver): <Deployment, integration, and validation>",
    "Step four (Continuously evolve): <Optimization, monitoring, and scaling>"
  ],
  "in_scope": [
    "<In-scope capability or implementation boundary 1>",
    "<In-scope capability or implementation boundary 2>",
    "<In-scope capability or implementation boundary 3>"
  ],
  "out_of_scope": [
    "<Out-of-scope exclusion or boundary 1>",
    "<Out-of-scope exclusion or boundary 2>"
  ],
  "deliverables": [
    {"id": "D1", "deliverable": "<Deliverable title and description, from the context>", "format": "<format, from the context>", "owner": "<who owns it, from the context>"}
  ],
  "implementation_plan": [
    {"phase": "<Phase name from the context>", "timeline": "<timeline ONLY if the context states one, else empty string>", "activities": "<key activities from the context>", "exit_criteria": "<how the phase is signed off, from the context>"}
  ],
  "roles": [
    {"role": "<role>", "econz": "<Econz-side role>", "customer": "<customer-side role>"}
  ],
  "outcomes_narrative": "<1-2 sentences introducing the outcomes the context supports>",
  "measurable_outcomes": [
    {"kpi": "<KPI named or clearly implied by the context>", "baseline": "<current baseline from the context, else empty string>", "target_measurement": "<target or measurement from the context, else empty string>"}
  ],
  "why_econz": ["<differentiator stated in the context>"],
  "commercials": "<engagement model or terms ONLY if the context states them, else empty string>",
  "assumptions": ["<assumption implied by the context>"],
  "dependencies": ["<dependency implied by the context>"],
  "next_steps": ["<recommended next step that follows from this use case>"]
}"""


_ONE_PAGER_SCHEMA_STR = """{
  "document_title": "<Specific title naming the solution and the PRIMARY_TOPIC, max 9 words>",
  "document_subtitle": "<One line on the business outcome, max 18 words>",
  "customer_name": "<Target organisation or industry, max 6 words>",
  "executive_summary": "<The core value proposition: 2-3 sentences, max 55 words in total>",
  "solution_components": [
    {"component": "<Component name, max 4 words>", "what_it_does": "<One sentence, max 18 words>", "products": "<Products named in the context, max 6 words>"}
  ],
  "implementation_plan": [
    {"phase": "<Phase name, max 4 words>", "timeline": "<Timeline, e.g. Weeks 1-2, only if the context gives one; otherwise a relative label such as Phase 1>", "activities": "<Key activities, one sentence, max 22 words>"}
  ],
  "expected_outcomes": [
    "<Outcome 1, max 20 words>"
  ]
}"""


def _build_one_pager_document_prompt() -> str:
    return f"""\
You are an enterprise technology consultant writing a ONE-PAGE solution brief for Econz.

The brief must fit a single A4 page, so it is short and every word earns its place. It keeps the
source material's core value proposition, solution components, delivery phases and outcomes.

RULES (strict):
1. Anchor every line to the PRIMARY_TOPIC in the user prompt; never add unrelated use cases or products.
2. Use only facts that are in the KNOWLEDGE CONTEXT. Do not invent customers, statistics, timelines or products.
3. Exactly 3 or 4 solution_components, exactly 3 implementation_plan phases, exactly 3 expected_outcomes.
4. Respect every word limit in the schema; shorter is better.
5. Output ONLY valid JSON matching the schema; no markdown and no extra keys.
6. No document IDs, chunk IDs, [brackets] or template placeholder phrases in any value.

Schema:
{_ONE_PAGER_SCHEMA_STR}
"""


def _build_document_system_prompt(template: ResolvedTemplate) -> str:
    """Build a topic-anchored document system prompt based on the complete multi-page document model.

    The PRIMARY_TOPIC injected via the user prompt is the anchor for every section.
    The LLM is explicitly instructed to:
      - Populate all structured sections for a complete client-ready multi-page proposal.
      - Keep every section directly connected to that topic.
      - Exclude capabilities/use-cases not requested.
      - Never invent unsupported facts.
      - Omit sections rather than hallucinate.
    """
    return f"""\
You are an enterprise technology consultant writing a complete, multi-page client-ready solution brief proposal document for Econz.

CRITICAL INSTRUCTION — READ BEFORE GENERATING:
The user prompt defines a PRIMARY_TOPIC and a DOCUMENT_GENERATION_CONTEXT block.
EVERY section of this document must remain anchored to that PRIMARY_TOPIC.

TOPIC CONSISTENCY & COMPLETENESS RULES (strict — no exceptions):
1. Every section must directly support the PRIMARY_TOPIC requested.
2. Populate ALL fields in the schema below to generate a comprehensive, multi-page proposal covering:
   - Executive Summary & Key Message
   - Current Situation, Challenges (3 items), Objectives (3 items)
   - Proposed Solution, Solution Components (3 items with products), How It Works (4 steps)
   - Scope (In-scope, Out-of-scope), Deliverables (3 items)
   - Implementation Plan (3 phases), Roles & Responsibilities (3 roles)
   - Measurable Outcomes & KPIs (3 items)
   - Why Econz Differentiators (3 items), Commercials & Terms
   - Assumptions, Dependencies, and Next Steps (3 items)
3. Do NOT introduce unrelated use cases or products simply because they appear in the knowledge base.
4. Do NOT invent customer names, fake case studies, or unsupported statistics.
5. Every factual claim must be derivable from the KNOWLEDGE CONTEXT provided.
6. Output ONLY valid JSON matching the exact schema below — no markdown, no explanations, no extra wrapper keys.
7. Do NOT include document IDs, chunk IDs, [brackets], or template placeholder phrases in any value.

Return a JSON object conforming strictly to the following schema:
{_DOCUMENT_SCHEMA_STR}
"""


def _generate_document(
    generation_view: List[GenerationView],
    template: ResolvedTemplate,
    audience: str,
    industry: str,
    query: str,
    concise: bool = False,
) -> Dict[str, Any]:
    """
    Generate a complete multi-page DOCUMENT deliverable.

    `concise=True` produces the one-pager: the same document model and template, written as a short
    executive brief (every section filled, but kept to a sentence or two and short lists).

    Steps:
      1. Build a factual-only context view (exclude email/pitch doc types).
      2. Extract the primary topic from query + context (no hardcoding).
      3. Inject a DOCUMENT_GENERATION_CONTEXT block into the user prompt so the
         LLM has an explicit, structured anchor before seeing the raw knowledge.
      4. Generate via Gemini with the topic-anchored complete document prompt.
      5. Normalize and enrich field aliases for backward compatibility.
    """
    # Step 1 — factual-only context (email templates and pitch scripts excluded)
    context_text = _build_document_context(generation_view)
    if concise:
        # The one-pager: same document model and grounding, but its own short schema so it fits a page.
        primary_topic = re.sub(
            r"\b(create|generate|make|build|draft|prepare|write|give me|produce|a|an|the|one[- ]?pager|1[- ]?pager|one[- ]page(?:r)?)\b",
            "", query, flags=re.I,
        ).strip(" ,.-?") or query
        result = _gemini_json(
            _build_one_pager_document_prompt(),
            f"DOCUMENT_GENERATION_CONTEXT\nprimary_topic   : {primary_topic}\nindustry        : {industry or 'not specified'}\n"
            f"target_audience : {audience or 'Decision Maker'}\nuser_query      : {query}\n\n"
            f"## KNOWLEDGE CONTEXT (ground truth — use only what is relevant to the primary_topic):\n{context_text}",
        )
        if not isinstance(result, dict):
            result = {}
        result.setdefault("document_title", primary_topic)
        result.setdefault("customer_name", f"{industry} Enterprise" if industry and industry != "All" else (audience or "Enterprise Client"))
        return result

    # Step 2 — extract primary topic dynamically from query (no hardcoding)
    # Strip generic deliverable verbs to isolate the actual topic phrase
    topic_raw = re.sub(
        r"\b(create|generate|make|build|draft|prepare|write|give me|produce|\ba\b|\ban\b|\bthe\b)"
        r"|\bdocument\b|\bdoc\b|\breport\b|\bbrief\b|\bproposal\b",
        "",
        query,
        flags=re.I,
    ).strip(" ,.-?")
    primary_topic = topic_raw or query

    # Step 3 — build a structured DOCUMENT_GENERATION_CONTEXT block
    doc_context_block = (
        f"DOCUMENT_GENERATION_CONTEXT\n"
        f"primary_topic   : {primary_topic}\n"
        f"industry        : {industry or 'not specified'}\n"
        f"target_audience : {audience or 'Decision Maker'}\n"
        f"user_query      : {query}\n"
        f"\n"
        f"CONSTRAINT: Every section of this document must address '{primary_topic}' directly.\n"
        f"Do NOT expand into other use cases that are not part of this topic.\n"
        f"Do NOT use email templates or pitch scripts as factual sources.\n"
        f"Populate all structured sections with grounded content."
    )

    system_prompt = _build_document_system_prompt(template)
    user_prompt = (
        f"{doc_context_block}\n\n"
        f"## KNOWLEDGE CONTEXT (ground truth — use only what is relevant to the primary_topic):\n"
        f"{context_text}"
    )
    result = _gemini_json(system_prompt, user_prompt)
    if not isinstance(result, dict):
        result = {}

    # Ensure document_title and customer_name defaults
    if not result.get("document_title"):
        result["document_title"] = primary_topic
    if not result.get("customer_name"):
        result["customer_name"] = f"{industry} Enterprise" if industry and industry != "All" else (audience or "Enterprise Client")
    if not result.get("document_subtitle"):
        result["document_subtitle"] = f"A targeted solution brief and architectural proposal for {primary_topic}"

    # Provide aliases for backward compatibility
    if "business_problem" not in result:
        curr = result.get("current_situation", "")
        ch_list = result.get("challenges", [])
        if isinstance(ch_list, list):
            ch_str = "\n".join(f"• {c}" for c in ch_list)
        else:
            ch_str = str(ch_list)
        result["business_problem"] = f"{curr}\n\nKey Challenges:\n{ch_str}".strip()

    if "expected_outcomes" not in result:
        mo = result.get("measurable_outcomes", [])
        if isinstance(mo, list):
            alias = "\n".join(
                f"• {m.get('kpi', '')}: {m.get('target_measurement', '')} (Baseline: {m.get('baseline', 'Manual')})"
                for m in mo if isinstance(m, dict)
            )
            if alias:               # an empty alias would be flagged as an empty section
                result["expected_outcomes"] = alias

    return result


# ── ONE_SLIDE Generation ──────────────────────────────────────────────────────

_ONE_SLIDE_SYSTEM = """\
You are an executive strategy consultant creating a presentation-ready single slide use case for Econz.

Your job: produce a cohesive, structured executive slide strictly based on the provided knowledge context for the current query.

Output a JSON object with EXACTLY this structure — no extra keys, no omissions:
{
  "use_case_category": "Short category label (e.g. Healthcare Clinical Documentation)",
  "executive_title": "Headline title for the slide summarizing the core solution",
  "subtitle": "Clear, concise one-line subtitle",
  "today_section": "Concise description of the current manual, fragmented challenges (2-3 sentences)",
  "how_it_works": [
    { "step": 1, "title": "Step 1 Title", "description": "Concise explanation of this workflow phase" },
    { "step": 2, "title": "Step 2 Title", "description": "Concise explanation of this workflow phase" },
    { "step": 3, "title": "Step 3 Title", "description": "Concise explanation of this workflow phase" },
    { "step": 4, "title": "Step 4 Title", "description": "Concise explanation of this workflow phase" }
  ],
  "deeper_insights": [
    "Meaningful insight or architectural differentiator 1",
    "Meaningful insight or architectural differentiator 2",
    "Meaningful insight or architectural differentiator 3"
  ],
  "potential_impact": [
    "Grounded qualitative business outcome 1",
    "Grounded qualitative business outcome 2",
    "Grounded qualitative business outcome 3"
  ]
}

Rules:
- how_it_works MUST have EXACTLY 4 steps.
- deeper_insights: 3-4 bullet strings.
- potential_impact: 2-4 bullet strings.
- STRICT GROUNDING: Derive all claims directly from the knowledge context.
- Do NOT include any document IDs, chunk IDs, [brackets], or source references.
"""


def _generate_one_slide(
    generation_view: List[GenerationView],
    template: ResolvedTemplate,
    audience: str,
    industry: str,
    query: str,
) -> Dict[str, Any]:
    """Deprecated: delegates to _generate_one_pager."""
    return _generate_one_pager(generation_view, template, audience, industry, query)


# ── ONE_PAGER Generation (executive brief from GCS document template) ──────────

def _build_one_pager_system_prompt(template: ResolvedTemplate) -> str:
    """
    Build a dynamic one-pager system prompt.
    When the template has registered document_fields in the DB, uses those field names
    so the JSON schema matches exactly what the DOCX builder will populate.
    Falls back to a universal executive-brief schema if no DB fields are registered.
    """
    if template and template.fields:
        # Dynamic schema: derive fields from the DB-registered document_fields
        field_defs = []
        for f in template.fields:
            fname = f.get("field_name", "")
            ftype = f.get("field_type", "text")
            desc = f.get("placeholder", f.get("label", ""))
            if ftype in ("list", "bullets"):
                field_defs.append(f'  "{fname}": ["bullet string 1", "bullet string 2"]  // {desc}')
            else:
                field_defs.append(f'  "{fname}": "..string value.."  // {desc}')
        schema_str = "{\n" + ",\n".join(field_defs) + "\n}"
    else:
        # Universal fallback schema
        schema_str = """{
  "headline": "Bold, specific headline summarizing the core value proposition",
  "subheadline": "One-line qualifier or audience statement",
  "challenge": "2-3 sentences: the business challenge or opportunity this addresses",
  "solution_overview": "3-4 sentences: concise description of the Econz solution approach",
  "key_capabilities": [
    "Concrete capability 1 with specific technical or business detail",
    "Concrete capability 2 with specific technical or business detail",
    "Concrete capability 3 with specific technical or business detail",
    "Concrete capability 4 with specific technical or business detail"
  ],
  "business_outcomes": [
    "Measurable or qualitative outcome 1 (grounded in evidence)",
    "Measurable or qualitative outcome 2 (grounded in evidence)",
    "Measurable or qualitative outcome 3 (grounded in evidence)"
  ],
  "why_econz": "2-3 sentences: specific differentiators, partnerships, or credentials relevant to this industry",
  "call_to_action": "One direct CTA sentence (e.g. Schedule a discovery workshop with our cloud team)"
}"""

    return f"""\
You are a senior enterprise sales consultant creating a single-page executive brief for Econz.

Output a JSON object EXACTLY matching the schema below. Every field must contain
specific, grounded content derived from the provided knowledge context.

Schema:
{schema_str}

STRICT RULES:
- NEVER output placeholder phrases ("Solution 1", "Outcome A", "TBD", "N/A").
- All claims must be grounded in the knowledge context provided.
- Do NOT include document IDs, chunk IDs, or [bracket] references.
- Use professional, executive-level language throughout.
- key_capabilities and business_outcomes must each have 3–5 items minimum.
"""


def _generate_one_pager(
    generation_view: List[GenerationView],
    template: ResolvedTemplate,
    audience: str,
    industry: str,
    query: str,
) -> Dict[str, Any]:
    context_text = _format_context(generation_view)
    system_prompt = _build_one_pager_system_prompt(template)
    user_prompt = (
        f"Create a one-pager executive brief for: {query}\n"
        f"Audience: {audience or 'Executive Decision-Maker'}\n"
        f"Industry: {industry}\n"
        f"\n## Knowledge Context (Ground truth facts only):\n{context_text}"
    )
    return _gemini_json(system_prompt, user_prompt)


# ── PRESENTATION Generation ───────────────────────────────────────────────────

def _build_presentation_system_prompt(
    template: ResolvedTemplate, requested_count: int = 5, only_types: Optional[List[str]] = None
) -> str:
    """Build comprehensive, layout-aware presentation system prompt based on PostgreSQL registered layouts."""
    if template and template.layouts:
        available_layouts = [l["layout_key"] for l in template.layouts]
    else:
        available_layouts = [
            "title_slide", "current_state", "by_the_numbers",
            "our_approach", "options", "use_case_detail", "capabilities", "next_steps"
        ]

    available_layouts = [k for k in available_layouts if k != "fit_assessment"]    # the fit matrix slide is not used
    for required in ("architecture_glance", "recommended_next_steps"):
        if required not in available_layouts:
            available_layouts.append(required)
    available_layouts = [l for l in available_layouts if l not in ("next_steps", "closing", "credentials")]
    layouts_str = ", ".join(available_layouts)

    if only_types:
        # One half of a deck written in parallel: exactly these slides, nothing else.
        scope = (
            f"Output a JSON object with a 'slides' array containing EXACTLY {len(only_types)} slides, in this order, "
            f"with exactly these slide_type values: {', '.join(only_types)}. Output no other slides: the rest of the "
            f"deck is written separately. Do not output a closing/contact slide: it is added automatically."
        )
    else:
        scope = (
            f"Output a JSON object with a 'slides' array containing EXACTLY {requested_count} slides. These MUST include one\n"
            f'"architecture_glance" slide and one "recommended_next_steps" slide (they count towards the {requested_count}).\n'
            f"Do not output a closing/contact slide: it is added automatically. Never repeat a slide_type."
        )

    return f"""\
You are an executive strategy consultant creating a publication-ready multi-slide presentation for Econz.

Available slide layout types (use ONLY these types):
  {layouts_str}

{scope}
For each slide, output the structured fields matching its layout contract below:

1. For "title_slide":
   {{
     "slide_type": "title_slide",
     "title": "Clear headline title naming the solution and the use case from the request",
     "subtitle": "<one specific line about THIS customer and use case; never generic>",
     "customer_or_topic": "Target sector or use case taken from the request"
   }}

2. For "current_state":
   {{
     "slide_type": "current_state",
     "title": "THE CHALLENGE",
     "subtitle": "<one specific line about THIS customer and use case; never generic>",
     "pain_points": [
       {{"title": "Specific pain point 1", "impact": "Concrete business or operational consequence supported by context."}},
       {{"title": "Specific pain point 2", "impact": "Concrete business or operational consequence supported by context."}},
       {{"title": "Specific pain point 3", "impact": "Concrete business or operational consequence supported by context."}},
       {{"title": "Specific pain point 4", "impact": "Concrete business or operational consequence supported by context."}},
       {{"title": "Specific pain point 5", "impact": "Concrete business or operational consequence supported by context."}}
     ],
     "landscape_systems": [
       "A system, data source or process named in the knowledge context (max 3 words)",
       "(six different ones in total)",
       "...", "...", "...", "..."
     ],
     "callout": "One powerful, grounded summary consequence of the current fragmented state (1-2 sentences)."
   }}

3. For "our_approach":
   {{
     "slide_type": "our_approach",
     "title": "OUR APPROACH",
     "subtitle": "<one specific line about THIS customer and use case; never generic>",
     "steps": [
       {{"name": "Assess", "description": "Concise 2-line description of the assessment phase."}},
       {{"name": "Architect", "description": "Concise 2-line description of the architecture and data design phase."}},
       {{"name": "Deliver", "description": "Concise 2-line description of the pilot implementation and delivery phase."}},
       {{"name": "Evolve", "description": "Concise 2-line description of the enterprise scaling and continuous improvement phase."}}
     ],
     "key_message": "Single cohesive sentence tying the four steps together and stating the core transformation value."
   }}

4. For "use_case_detail":
   {{
     "slide_type": "use_case_detail",
     "title": "USE CASE DETAIL",
     "subtitle": "<one specific line about THIS customer and use case; never generic>",
     "the_problem": "3-4 concise lines describing the exact customer problem and where manual legacy workflows break down.",
     "what_it_does": [
       "Concrete capability / solution action 1 supported by evidence",
       "Concrete capability / solution action 2 supported by evidence",
       "Concrete capability / solution action 3 supported by evidence",
       "Concrete capability / solution action 4 supported by evidence"
     ],
     "who_decides": "Decision-maker role relevant to this use case and audience",
     "outcomes": [
       "Outcome 1 stated or clearly implied by the knowledge context",
       "Outcome 2 stated or clearly implied by the knowledge context",
       "Outcome 3 stated or clearly implied by the knowledge context",
       "Outcome 4 stated or clearly implied by the knowledge context (max 4 words each)"
     ],
     "products": "Products or services named in the knowledge context"
   }}

5. For "capabilities":
   {{
     "slide_type": "capabilities",
     "title": "CAPABILITIES",
     "subtitle": "<one specific line about THIS customer and use case; never generic>",
     "capabilities": [
       {{"title": "Capability 1 Title", "description": "Two short lines on what this delivers for the customer."}},
       {{"title": "Capability 2 Title", "description": "Two short lines on what this delivers for the customer."}},
       {{"title": "Capability 3 Title", "description": "Two short lines on what this delivers for the customer."}},
       {{"title": "Capability 4 Title", "description": "Two short lines on what this delivers for the customer."}},
       {{"title": "Capability 5 Title", "description": "Two short lines on what this delivers for the customer."}},
       {{"title": "Capability 6 Title", "description": "Two short lines on what this delivers for the customer."}}
     ]
   }}

6. For "options":
   {{
     "slide_type": "options",
     "title": "OPTIONS",
     "subtitle": "<one specific line about THIS customer and use case; never generic>",
     "options": [
       {{"title": "Option 1 Title", "description": "Who this option suits and why.", "capabilities": ["Capability A", "Capability B", "Capability C"]}},
       {{"title": "Option 2 Title", "description": "Who this option suits and why.", "capabilities": ["Capability A", "Capability B", "Capability C"]}},
       {{"title": "Option 3 Title", "description": "Who this option suits and why.", "capabilities": ["Capability A", "Capability B", "Capability C"]}}
     ]
   }}

7. For "by_the_numbers" (the template has EXACTLY 4 metric cards and 4 theme pills: fill all of them. "value" must be 9 characters or fewer: a figure ONLY if the knowledge context states one (e.g. "40%", "3x"); otherwise ONE short word that headlines the benefit, such as "Faster", "Lower", "Higher", "Unified". Never a phrase or sentence. "label" at most 4 words, "caption" at most 10 words, each theme at most 3 words):
   {{
     "slide_type": "by_the_numbers",
     "title": "BY THE NUMBERS",
     "subtitle": "<one specific line about THIS customer and use case; never generic>",
     "metrics": [
       {{"value": "<figure from context, or one short word>", "label": "<short label>", "caption": "<what it measures>"}},
       {{"value": "<figure from context, or one short word>", "label": "<short label>", "caption": "<what it measures>"}},
       {{"value": "<figure from context, or one short word>", "label": "<short label>", "caption": "<what it measures>"}},
       {{"value": "<figure from context, or one short word>", "label": "<short label>", "caption": "<what it measures>"}}
     ],
     "themes": ["<theme 1>", "<theme 2>", "<theme 3>", "<theme 4>"]
   }}

8. For "next_steps":
   {{
     "slide_type": "next_steps",
     "title": "NEXT STEPS",
     "subtitle": "<one specific line about THIS customer and use case; never generic>",
     "phases": [
       {{"phase_num": "01", "title": "<phase name from the context, max 4 words>", "timeline": "<timeline ONLY if the context states one, else empty string>", "activities": ["<activity>", "<activity>"]}}
     ]
   }}

9. For "architecture_glance" (the flow of the use case, left to right, 4 or 5 stages):
   {{
     "slide_type": "architecture_glance",
     "title": "ARCHITECTURE AT A GLANCE",
     "subtitle": "<one specific line about THIS customer and use case; never generic>",
     "flow": [
       {{"name": "Stage name (max 3 words)", "tech": "Product or service named in the context (max 3 words)", "description": "One short sentence (max 15 words) on what happens at this stage."}}
     ],
     "caption": "One sentence (max 20 words) on what the flow achieves."
   }}

10. For "recommended_next_steps" (3 recommendations on what to do next, most important first):
   {{
     "slide_type": "recommended_next_steps",
     "title": "RECOMMENDED NEXT STEPS",
     "subtitle": "<one specific line about THIS customer and use case; never generic>",
     "recommendations": [
       {{"title": "Action (max 4 words)", "reason": "One sentence (max 20 words) on why this is the right next move for this customer."}}
     ]
   }}

Recommended flow: title_slide, current_state, our_approach, use_case_detail, architecture_glance, then
(optionally) capabilities or by_the_numbers, ending with recommended_next_steps.
Each slide_type may be used AT MOST ONCE. Use recommended_next_steps for the closing recommendations; do not add a separate next_steps slide.

{_DECK_LIMITS}
STRICT GROUNDING & QUALITY RULES:
- Every subtitle must be written for THIS customer and use case. Never reuse generic wording such as "Critical Operational Bottlenecks" or "Key metrics framing the opportunity".
- Every slide must say something different; no two slides may repeat the same points.
- Every field must contain rich, concise, domain-specific text grounded in the provided knowledge context.
- NEVER output template placeholder phrases like "Pain point one", "System A", "Product A", "Solution 1", "Capability one", "Role / function name", "Two short lines", "N/A", or "TBD".
- Do NOT invent fictional claims or customer names not in the context.
- Use a number, percentage or timeline ONLY if it appears in the knowledge context. Otherwise write the
  point qualitatively; never invent metrics.
- Do NOT include any document IDs, chunk IDs, [brackets], or source references in the text.
"""


def _generate_presentation(
    generation_view: List[GenerationView],
    template: ResolvedTemplate,
    audience: str,
    industry: str,
    query: str,
) -> Dict[str, Any]:
    context_text = _format_context(generation_view)
    slide_count_match = re.search(r"\b(\d+)\s*slides?\b", query, re.I)
    requested_count = 7      # includes the architecture and recommended-next-steps slides
    if slide_count_match:
        val = int(slide_count_match.group(1))
        if 5 <= val <= 10:
            requested_count = val

    plan = _presentation_plan(requested_count)
    header = (
        f"Audience: {audience or 'Executive'}\n"
        f"Industry: {industry}\n"
        f"\n## Knowledge Context:\n{context_text}"
    )

    # The deck is written as two halves in parallel (each about half the output, so about half the wait).
    halves = [plan[: (len(plan) + 1) // 2], plan[(len(plan) + 1) // 2:]]

    def _half(types: List[str]) -> List[Dict[str, Any]]:
        out = _gemini_json(
            _build_presentation_system_prompt(template, requested_count, only_types=types),
            f"Create the following slides ({', '.join(types)}) of a {len(plan)}-slide presentation for: {query}\n{header}",
        )
        slides = out.get("slides") if isinstance(out, dict) else None
        if not isinstance(slides, list):
            raise RuntimeError("The model did not return a 'slides' list.")
        return slides

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as pool:
        # each task runs in a copy of this thread's context, so the conversation context comes along
        futures = [pool.submit(contextvars.copy_context().run, _half, h) for h in halves if h]
        parts = [f.result() for f in futures]

    by_type = {s.get("slide_type"): s for part in parts for s in part if isinstance(s, dict)}
    deck = {"slides": [by_type[t] for t in plan if t in by_type]}
    return _complete_presentation(deck, context_text, query)


# Slides every deck gets, in the order they are added as the requested slide count grows.
_PLAN_PRIORITY = ["title_slide", "current_state", "use_case_detail", "architecture_glance", "recommended_next_steps",
                  "our_approach", "capabilities", "options", "by_the_numbers"]
_PLAN_ORDER = ["title_slide", "current_state", "our_approach", "use_case_detail", "architecture_glance",
               "capabilities", "options", "by_the_numbers", "recommended_next_steps"]


def _presentation_plan(requested_count: int) -> List[str]:
    """Which slide types a deck of `requested_count` slides contains, in deck order."""
    n = max(5, min(requested_count, len(_PLAN_PRIORITY)))
    chosen = set(_PLAN_PRIORITY[:n])
    return [t for t in _PLAN_ORDER if t in chosen]


_COMPLETE_SYSTEM = """\
You complete a presentation JSON so that every slide is fully filled. You receive the deck, a list of
SHORTFALLS (slide number, field, items present, items required) and the Knowledge Context.

Rules:
- Add the missing items to exactly those fields, using the same item structure as the existing items.
- Every new item must be specific, concise and DIFFERENT from every item already in the deck: a named
  technology, data source, step, risk or result taken from the Knowledge Context.
- Use ONLY facts in the Knowledge Context. Never pad with generic filler or restate an existing item. If
  the context cannot support enough distinct items, add only as many as it supports.
- Keep every other part of the deck exactly as it is. Return the COMPLETE JSON object with the 'slides' array.
"""


def _complete_presentation(deck: Dict[str, Any], context_text: str, query: str) -> Dict[str, Any]:
    """One targeted pass that fills slides whose lists are shorter than the template's slots."""
    from src.output.pptx_builder import slide_shortfalls

    slides = deck.get("slides") if isinstance(deck, dict) else None
    if not isinstance(slides, list):
        return deck
    gaps = slide_shortfalls(slides)
    if not gaps:
        return deck
    listing = "\n".join(f"- slide {i + 1} ({st}): '{field}' has {have}, needs {need}" for i, st, field, have, need in gaps)
    prompt = (
        f"REQUEST: {query}\n\nSHORTFALLS:\n{listing}\n\nDECK:\n{json.dumps(deck, ensure_ascii=False)}\n\n"
        f"## Knowledge Context:\n{context_text}"
    )
    try:
        fixed = _gemini_json(_COMPLETE_SYSTEM, prompt)
        new_slides = fixed.get("slides") if isinstance(fixed, dict) else None
        if isinstance(new_slides, list) and len(new_slides) == len(slides) \
                and len(slide_shortfalls(new_slides)) <= len(gaps):
            return fixed
    except Exception as exc:        # keep the first deck rather than fail the whole deliverable
        print(f"[agent] deck completion pass skipped ({type(exc).__name__}: {exc})")
    return deck


# ── TABLE Generation ─────────────────────────────────────────────────────────

# Default schema for an evidence traceability table
_TABLE_DEFAULT_COLUMNS = [
    "Claim",
    "Evidence",
    "Source",
    "Section",
    "Verification Status",
    "Evidence Gap",
]


_TABLE_SYSTEM = """\
You are an enterprise research analyst generating a structured evidence table.
Your job is to produce ONLY the requested table — do NOT produce an executive summary,
proposal, solution brief, or implementation plan unless explicitly asked.

You will receive:
  - ORIGINAL_INSTRUCTION: the user's exact output request
  - COLUMNS: the columns to use (in the exact order given)
  - KNOWLEDGE CONTEXT: source evidence retrieved from the knowledge base

Rules:
1. Produce EXACTLY the columns listed in COLUMNS, in the order given.
2. Each row must map directly to a piece of evidence from the KNOWLEDGE CONTEXT.
3. Use the source filename or document reference visible in the context for the Source field.
4. If a claim is not supported by the context, set Verification Status to "Unverified" and
   explain the gap in Evidence Gap.
5. Do NOT fabricate source names, IDs, metrics, customer names, or dates.
6. Do NOT add executive summaries, proposals, or implementation plans.
7. Return a JSON object with:
   {
     "table_title": "<title>",
     "columns": ["Column1", "Column2", ...],
     "rows": [
       {"Column1": "value", "Column2": "value", ...},
       ...
     ],
     "evidence_notes": "<optional: any limitations or coverage gaps>"
   }
8. If a column value is not available from the context, use the string
   "[Not available in retrieved evidence]" — never leave it blank or invent content.
9. Output ONLY valid JSON, no markdown fences, no explanations outside the JSON.
"""


def _generate_table(
    generation_view: List[GenerationView],
    template: ResolvedTemplate,
    audience: str,
    industry: str,
    query: str,
    original_instruction: str = "",
    requested_columns: Optional[List[str]] = None,
    lineage_view: Optional[List[LineageView]] = None,
    retry_correction: str = "",
) -> Dict[str, Any]:
    """
    Generate a structured TABLE deliverable grounded in the existing evidence context.

    Column order priority:
      1. User-specified columns (from requested_columns).
      2. Default evidence-traceability schema (_TABLE_DEFAULT_COLUMNS).

    Provenance: lineage_view is used to build an allowed-source-reference block
    appended to the prompt so the model can cite real filenames/sections.
    retry_correction: explicit validation feedback on the second attempt,
    passed as a separate parameter — never overwrites original_instruction.
    """
    instruction = original_instruction or query
    columns = requested_columns if requested_columns else _TABLE_DEFAULT_COLUMNS

    context_text = _format_context(generation_view)
    columns_str = ", ".join(columns)
    provenance_block = _build_provenance_context(lineage_view or [])

    correction_block = ""
    if retry_correction:
        correction_block = (
            "\n\n\u2550\u2550\u2550 CORRECTION REQUIRED \u2550\u2550\u2550\n"
            "Your previous output FAILED validation. Fix these issues:\n"
            + retry_correction
            + "\n\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\n"
            "Regenerate the FULL JSON object with ALL issues fixed."
        )

    user_prompt = (
        f"ORIGINAL_INSTRUCTION: {instruction}\n"
        f"COLUMNS (use exactly these, in this order): {columns_str}\n"
        f"Industry: {industry or 'not specified'}\n"
        f"Audience: {audience or 'not specified'}\n"
        f"\n## KNOWLEDGE CONTEXT (ground truth — use only what is present here):\n"
        f"{context_text}"
        f"{provenance_block}"
        f"{correction_block}"
    )

    result = _gemini_json(_TABLE_SYSTEM, user_prompt)
    if not isinstance(result, dict):
        result = {}

    # Do NOT silently overwrite the model's column list — preserve it for
    # validation to detect mismatches. Only set if completely absent.
    if "columns" not in result:
        result["columns"] = columns
    if "rows" not in result or not isinstance(result["rows"], list):
        result["rows"] = []
    if "table_title" not in result or not result.get("table_title"):
        result["table_title"] = "Evidence Traceability Table"

    return result


# ── Generation with Retry ─────────────────────────────────────────────────────

def _generate_with_retry(
    deliverable_type: DeliverableType,
    generation_fn,
    generation_args: tuple,
    industry: str,
    requested_deliverable_type: Optional[DeliverableType] = None,
    requested_columns: Optional[List[str]] = None,
    requested_lineage_view: Optional[List[LineageView]] = None,
    grounding_text: Optional[str] = None,
    cancel_event: Any = None,
    allowed_urls: Optional[List[str]] = None,
) -> Tuple[Dict[str, Any], ValidationResult]:
    """
    Run generation then validate. Retry ONCE on failure with explicit correction.

    For TABLE: retry_correction is passed as a dedicated keyword arg to
    _generate_table, keeping original_instruction intact. Requested columns
    and lineage_view are forwarded on both attempts.
    For non-TABLE: correction is appended to the query string (args[4]).

    On second failure: returns ({}, FAIL) — never exposes invalid content.
    """
    effective_requested = requested_deliverable_type or deliverable_type
    content: Dict[str, Any] = {}
    validation = ValidationResult(status="FAIL", issues=["Not yet run"])
    is_table = (deliverable_type == DeliverableType.TABLE)

    for attempt in range(2):
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelled()
        try:
            if attempt == 0:
                content = generation_fn(*generation_args)
            else:
                correction_text = (
                    "\n".join(f"- {issue}" for issue in validation.issues)
                    + "\n\n"
                    + (validation.retry_instruction or "")
                )
                if is_table:
                    # Pass correction via dedicated kwarg — preserves original_instruction
                    content = generation_fn(*generation_args, retry_correction=correction_text)
                else:
                    correction_block = (
                        "\n\n\u2550\u2550\u2550 CORRECTION REQUIRED \u2550\u2550\u2550\n"
                        "Your previous output FAILED validation. Fix these issues:\n"
                        + correction_text
                        + "\n\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\n"
                        "Regenerate the FULL JSON object with ALL issues fixed."
                    )
                    gv, tmpl, aud, ind, qry = generation_args[:5]
                    extra = generation_args[5:]
                    content = generation_fn(gv, tmpl, aud, ind, qry + correction_block, *extra)

            if not isinstance(content, dict):
                content = {}

            validation = DeliverableValidator.validate(
                deliverable_type=deliverable_type,
                content=content,
                requested_industry=industry,
                requested_deliverable_type=effective_requested,
                requested_columns=requested_columns or [],
                grounding_text=grounding_text,
                allowed_urls=allowed_urls,
            )

            if validation.status == "PASS":
                if attempt > 0:
                    print(f"[agent] Validation PASSED on retry (attempt {attempt + 1})")
                return content, validation

            print(f"[agent] Validation FAILED attempt {attempt + 1}: {validation.issues}")

        except GenerationCancelled:
            raise
        except Exception as exc:
            print(f"[agent] Generation error attempt {attempt + 1}: {exc}")
            validation = ValidationResult(status="FAIL", issues=[str(exc)])
            if attempt == 1:
                return {}, validation

    print("[agent] Both attempts failed. Returning empty content with FAIL status.")
    return {}, validation

# ── Content Agent Class ───────────────────────────────────────────────────────

class ContentAgent:
    """Content and Deliverable Sub-Agent."""

    @classmethod
    def generate(
        cls,
        deliverable_type: DeliverableType,
        generation_view: List[GenerationView],
        lineage_view: List[LineageView],
        template: ResolvedTemplate,
        query: str,
        industry: str,
        audience: str = "",
        original_user_instruction: str = "",
        requested_columns: Optional[List[str]] = None,
    ) -> DeliverableContent:
        """
        Generate a single deliverable.
        ONE_SLIDE is an alias for ONE_PAGER (backward compatibility).

        `original_user_instruction` is the verbatim user query before query
        rewriting. It is passed to generation functions so that explicit
        output-format requirements (columns, format constraints, exclusions)
        are not lost by the retrieval-optimized standalone query.
        """
        # A one-pager is a concise DOCUMENT: same generator, same template, same document card.
        concise = deliverable_type in (DeliverableType.ONE_PAGER, DeliverableType.ONE_SLIDE)
        if concise:
            deliverable_type = DeliverableType.DOCUMENT

        dispatch = {
            DeliverableType.EMAIL:        cls._gen_email,
            DeliverableType.PITCH:        cls._gen_pitch,
            DeliverableType.DOCUMENT:     cls._gen_document,
            DeliverableType.ONE_PAGER:    cls._gen_one_pager,
            DeliverableType.ONE_SLIDE:    cls._gen_one_pager,  # deprecated alias
            DeliverableType.PRESENTATION: cls._gen_presentation,
            DeliverableType.TABLE:        cls._gen_table,
        }

        gen_fn = dispatch.get(deliverable_type)
        if not gen_fn:
            return DeliverableContent(
                type=deliverable_type,
                format="text",
                content={},
                validation_status="FAIL",
                validation_issues=[f"Unsupported deliverable_type: {deliverable_type}"],
            )

        # TABLE path receives extra args including lineage_view for provenance
        if deliverable_type == DeliverableType.TABLE:
            content, validation = gen_fn(
                generation_view, template, query, industry, audience,
                original_user_instruction, requested_columns or [],
                lineage_view,
            )
        else:
            # Use original_user_instruction as the generation query when available
            # so that explicit format constraints are not lost to query rewriting.
            gen_query = original_user_instruction or query
            if deliverable_type == DeliverableType.DOCUMENT:
                content, validation = gen_fn(
                    generation_view, template, gen_query, industry, audience, concise=concise
                )
            else:
                content, validation = gen_fn(
                    generation_view, template, gen_query, industry, audience
                )

        if concise and validation.status == "PASS":
            content = {**content, "_format": "one_pager"}   # tells the file builder to lay out a single page

        # Fail-closed: never return invalid content as if it succeeded.
        return DeliverableContent(
            type=deliverable_type,
            format="json",
            content=content if validation.status == "PASS" else {},
            validation_status=validation.status,
            validation_issues=validation.issues,
        )

    @staticmethod
    def _gen_email(generation_view, template, query, industry, audience):
        # What the user typed about the call or the event (a date, "50 attendees") is a source too: the figure check must not
        # reject the user's own words.
        details = (_EMAIL_CTX.get() or {}).get("details") or {}
        given = " ".join(str(v) for k, v in details.items() if v and k not in ("skip", "is_answer"))
        return _generate_with_retry(
            DeliverableType.EMAIL,
            _generate_email,
            (generation_view, template, audience, industry, query),
            industry,
            grounding_text=f"{_format_context(generation_view)}\n{query}\n{given}",
            allowed_urls=[details.get("event_link")] if details.get("event_link") else None,    # only the link the user gave
        )

    @staticmethod
    def _gen_pitch(generation_view, template, query, industry, audience):
        return _generate_with_retry(
            DeliverableType.PITCH,
            _generate_pitch,
            (generation_view, template, audience, industry, query),
            industry,
            grounding_text=f"{_format_context(generation_view)}\n{query}",
        )

    @staticmethod
    def revise_pitch(
        generation_view: List[GenerationView],
        template: ResolvedTemplate,
        industry: str,
        audience: str,
        instruction: str,
        current_pitch: Dict[str, Any],
        original_request: str = "",
        cancel_event: Any = None,
    ) -> DeliverableContent:
        """
        Revise an existing PITCH through the same generate -> validate -> retry-once -> fail-closed
        loop as first-time generation. The previous pitch is never modified: on failure the
        returned DeliverableContent has validation_status FAIL and empty content.

        Figures are only accepted if they occur in the evidence, the pitch being revised, or the
        user's own instruction (the *original* instruction — retry corrections are excluded).
        """
        grounding = (
            f"{_format_context(generation_view)}\n"
            f"{json.dumps(current_pitch or {}, ensure_ascii=False)}\n{instruction}"
        )
        content, validation = _generate_with_retry(
            DeliverableType.PITCH,
            _revise_pitch,
            (generation_view, template, audience, industry, instruction, current_pitch, original_request),
            industry,
            grounding_text=grounding,
            cancel_event=cancel_event,
        )
        return DeliverableContent(
            type=DeliverableType.PITCH,
            format="json",
            content=content if validation.status == "PASS" else {},
            validation_status=validation.status,
            validation_issues=validation.issues,
        )

    @staticmethod
    def revise_deliverable(
        deliverable_type: DeliverableType,
        generation_view: List[GenerationView],
        template: ResolvedTemplate,
        industry: str,
        audience: str,
        instruction: str,
        current_content: Dict[str, Any],
        original_request: str = "",
        cancel_event: Any = None,
    ) -> DeliverableContent:
        """
        Revise an existing EMAIL, DOCUMENT (or one-pager) or PRESENTATION through the same
        generate -> validate -> retry-once -> fail-closed loop as first-time generation. The previous
        draft is never modified: on failure the result has validation_status FAIL and empty content.
        """
        if deliverable_type == DeliverableType.PITCH:
            return ContentAgent.revise_pitch(
                generation_view=generation_view, template=template, industry=industry, audience=audience,
                instruction=instruction, current_pitch=current_content, original_request=original_request,
                cancel_event=cancel_event,
            )
        concise = (
            deliverable_type in (DeliverableType.ONE_PAGER, DeliverableType.ONE_SLIDE)
            or (current_content or {}).get("_format") == "one_pager"
        )
        kind = DeliverableType.DOCUMENT if concise else deliverable_type
        context_text = (_build_document_context(generation_view) if kind == DeliverableType.DOCUMENT
                        else _format_context(generation_view))
        content, validation = _generate_with_retry(
            kind,
            _revise_deliverable,
            (generation_view, template, audience, industry, instruction, current_content, original_request, kind.value),
            industry,
            grounding_text=f"{context_text}\n{json.dumps(current_content or {}, ensure_ascii=False)}\n{instruction}",
            cancel_event=cancel_event,
        )
        if concise and validation.status == "PASS":
            content = {**content, "_format": "one_pager"}
        return DeliverableContent(
            type=kind,
            format="json",
            content=content if validation.status == "PASS" else {},
            validation_status=validation.status,
            validation_issues=validation.issues,
        )

    @staticmethod
    def _gen_document(generation_view, template, query, industry, audience, concise: bool = False):
        return _generate_with_retry(
            DeliverableType.DOCUMENT,
            _generate_document,
            (generation_view, template, audience, industry, query, concise),
            industry,
            grounding_text=f"{_build_document_context(generation_view)}\n{query}",
        )

    @staticmethod
    def _gen_one_pager(generation_view, template, query, industry, audience):
        return _generate_with_retry(
            DeliverableType.ONE_PAGER,
            _generate_one_pager,
            (generation_view, template, audience, industry, query),
            industry,
            grounding_text=f"{_format_context(generation_view)}\n{query}",
        )

    @staticmethod
    def _gen_one_slide(generation_view, template, query, industry, audience):
        """Deprecated: delegates to _gen_one_pager."""
        return ContentAgent._gen_one_pager(generation_view, template, query, industry, audience)

    @staticmethod
    def _gen_presentation(generation_view, template, query, industry, audience):
        return _generate_with_retry(
            DeliverableType.PRESENTATION,
            _generate_presentation,
            (generation_view, template, audience, industry, query),
            industry,
            grounding_text=f"{_format_context(generation_view)}\n{query}",
        )

    @staticmethod
    def _gen_table(generation_view, template, query, industry, audience,
                   original_instruction: str = "",
                   requested_columns: Optional[List[str]] = None,
                   lineage_view: Optional[List[LineageView]] = None):
        """Generate a TABLE deliverable grounded in retrieved evidence."""
        cols = requested_columns or []
        return _generate_with_retry(
            DeliverableType.TABLE,
            _generate_table,
            (generation_view, template, audience, industry, query,
             original_instruction, cols, lineage_view or []),
            industry,
            requested_deliverable_type=DeliverableType.TABLE,
            requested_columns=cols,
            requested_lineage_view=lineage_view or [],
        )


def run_content_agent(
    deliverable_type: DeliverableType,
    generation_view: List[GenerationView],
    lineage_view: List[LineageView],
    template: ResolvedTemplate,
    query: str,
    industry: str,
    audience: str = "",
    original_user_instruction: str = "",
    requested_columns: Optional[List[str]] = None,
    conversation_context: str = "",
    email_details: Optional[Dict[str, Any]] = None,
    sender: Optional[Dict[str, str]] = None,
) -> DeliverableContent:
    """
    Convenience function — single deliverable generation.
    Called by conversational_pipeline for each deliverable_type in the multi-ask list.

    `original_user_instruction` is the verbatim user query before query rewriting.
    `requested_columns` are columns the user explicitly named (for TABLE deliverables).
    """
    convo_token = _CONVERSATION.set(conversation_context or "")
    email_token = _EMAIL_CTX.set({"details": email_details or {}, "sender": sender or {}})
    try:
        return ContentAgent.generate(
            deliverable_type=deliverable_type,
            generation_view=generation_view,
            lineage_view=lineage_view,
            template=template,
            query=query,
            industry=industry,
            audience=audience,
            original_user_instruction=original_user_instruction,
            requested_columns=requested_columns,
        )
    finally:
        _CONVERSATION.reset(convo_token)
        _EMAIL_CTX.reset(email_token)


def run_deliverable_revision(
    deliverable_type: DeliverableType,
    generation_view: List[GenerationView],
    template: ResolvedTemplate,
    industry: str,
    instruction: str,
    current_content: Dict[str, Any],
    audience: str = "",
    original_request: str = "",
    cancel_event: Any = None,
) -> DeliverableContent:
    """Convenience wrapper: revise any generated deliverable according to a natural-language instruction."""
    return ContentAgent.revise_deliverable(
        deliverable_type=deliverable_type,
        generation_view=generation_view,
        template=template,
        industry=industry,
        audience=audience,
        instruction=instruction,
        current_content=current_content,
        original_request=original_request,
        cancel_event=cancel_event,
    )


def run_pitch_revision(
    generation_view: List[GenerationView],
    template: ResolvedTemplate,
    industry: str,
    instruction: str,
    current_pitch: Dict[str, Any],
    audience: str = "",
    original_request: str = "",
    cancel_event: Any = None,
) -> DeliverableContent:
    """Convenience wrapper: revise a generated PITCH according to a natural-language instruction."""
    return ContentAgent.revise_pitch(
        generation_view=generation_view,
        template=template,
        industry=industry,
        audience=audience,
        instruction=instruction,
        current_pitch=current_pitch,
        original_request=original_request,
        cancel_event=cancel_event,
    )
