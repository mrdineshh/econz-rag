"""
src/conversation/turn_reader.py

"Read the turn": one fast model call that says what the user is doing with their new message, taking
the conversation into account. Today that understanding is spread over regexes and three or four
separate model calls (query understanding, rewriting, retrieval planning, intent classification), which
cannot see each other's reasoning and need a new rule for every new phrasing.

This module is the single reading that could replace them. It is deliberately NOT wired into routing
yet: the pipeline can run it in shadow mode (TURN_READER_SHADOW=true) and log how often it agrees with
the routing that actually ran, and scripts/run_turn_reader_eval.py scores it against labelled
conversations (eval/understanding_gold.json). Routing only changes once the numbers say it is better.

The reader never answers anything and never touches evidence; it only classifies and rewrites.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

ACTS = ("chat", "lookup", "rework", "detail", "analysis", "deliverable", "answer", "off_topic")
DELIVERABLES = ("EMAIL", "PITCH", "PRESENTATION", "DOCUMENT", "ONE_PAGER", "TABLE")
_MISSING = ("recipient", "topic", "audience")

SYSTEM_PROMPT = """\
You read ONE new message in a conversation with a sales assistant for Econz (a Google Cloud partner)
and say what the user is doing. You do not answer it. Output ONLY JSON:

{"act": "...", "item_index": null, "standalone_query": "...", "deliverables": [], "industries": [],
 "constraints": {"length": null, "audience": null}, "missing_info": [], "clarifying_question": null,
 "confidence": 0.0}

act is exactly one of:
- "chat": greeting, thanks, small talk, or a question about the assistant itself ("who are you", "what can you do", "how can you help me").
- "lookup": a NEW question about Econz, its capabilities, an industry or use cases: it needs a knowledge-base search.
- "rework": asks to re-present the assistant's LAST answer (shorter, longer, simpler, an example, another audience, "explain that").
- "detail": asks about ONE item of the last answer ("the second one", "tell me more about the first use case"). Set item_index (1-based; -1 = last).
- "analysis": asks to choose, compare, rank or recommend among items of the last answer ("which of those is quickest").
- "deliverable": asks for an email, pitch, presentation, document, one-pager or table. List them in deliverables.
- "answer": the message replies to a question the assistant just asked (the conversation's last line says so): the details it asked for, or "skip", "no", "just draft it".
- "off_topic": unrelated to Econz or sales.

standalone_query: the message rewritten so it makes sense with no conversation (resolve "those", "the same", "that one" from the conversation; keep industry and topic). Empty for chat.
industries: only industries the user or the conversation names.
constraints.length: "short" | "long" | null.  constraints.audience: who it is for, or null.
missing_info: what is needed before it can be done well, from: recipient (an email with no named person or company), topic (ONLY when there is no subject at all: not in the message and not in the conversation), audience. Empty when nothing is missing; a message that names the subject and the recipient misses nothing.
clarifying_question: one short question to ask when missing_info is not empty, otherwise null.
confidence: 0 to 1.

Rules: use the conversation to resolve references; never invent facts, names, companies or industries."""


@dataclass
class TurnReading:
    act: str = "lookup"
    item_index: Optional[int] = None
    standalone_query: str = ""
    deliverables: List[str] = field(default_factory=list)
    industries: List[str] = field(default_factory=list)
    length: Optional[str] = None
    audience: Optional[str] = None
    missing_info: List[str] = field(default_factory=list)
    clarifying_question: Optional[str] = None
    confidence: float = 0.0
    latency_ms: float = 0.0
    error: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v not in (None, [], "", 0.0) or k in ("act", "confidence")}


def parse_reading(raw: Any) -> TurnReading:
    """Validate the model's JSON; anything out of range falls back to safe values, never raises."""
    data = raw if isinstance(raw, dict) else {}
    act = str(data.get("act", "")).strip().lower()
    reading = TurnReading(act=act if act in ACTS else "lookup")
    idx = data.get("item_index")
    reading.item_index = idx if isinstance(idx, int) and not isinstance(idx, bool) and idx != 0 else None
    if reading.act != "detail":
        reading.item_index = None
    reading.standalone_query = " ".join(str(data.get("standalone_query") or "").split())[:400]
    reading.deliverables = [d for d in (re.sub(r"[\s\-]+", "_", str(x).strip().upper()) for x in (data.get("deliverables") or [])) if d in DELIVERABLES]
    reading.industries = [str(x).strip()[:40] for x in (data.get("industries") or []) if str(x).strip()][:4]
    cons = data.get("constraints") if isinstance(data.get("constraints"), dict) else {}
    length = str(cons.get("length") or "").lower()
    reading.length = length if length in ("short", "long") else None
    reading.audience = (str(cons.get("audience")).strip()[:60] or None) if cons.get("audience") else None
    reading.missing_info = [m for m in (str(x).lower() for x in (data.get("missing_info") or [])) if m in _MISSING]
    q = data.get("clarifying_question")
    reading.clarifying_question = " ".join(str(q).split())[:240] if q and reading.missing_info else None
    try:
        reading.confidence = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
    except (TypeError, ValueError):
        reading.confidence = 0.0
    if reading.act == "deliverable" and not reading.deliverables:
        reading.act = "lookup" if reading.confidence < 0.5 else reading.act
    return reading


def conversation_digest(state: Any, max_turns: int = 3, answer_chars: int = 380) -> str:
    """What the reader needs from the conversation: recent messages, a gist of each answer, its item names."""
    from src.conversation.followup import assistant_text_of

    lines: List[str] = []
    turns = list(getattr(state, "turns", []) or [])[-max_turns:]
    for t in turns:
        lines.append(f"USER: {(t.user_query or '').strip()[:300]}")
        g = getattr(t, "grounded_response", None)
        if g is None:
            lines.append("ASSISTANT: (asked the user a question before it could continue)")
            continue
        sections = [s for s in (getattr(g, "sections", None) or []) if getattr(s, "claims", None)]
        if getattr(g, "intent", "") == "CHAT":
            lines.append(f"ASSISTANT: {assistant_text_of(t, 160)}")
            continue
        labels = [s.label for s in sections if s.label]
        gist = assistant_text_of(t, answer_chars)
        item_note = f" [items: {'; '.join(f'{i}. {l}' for i, l in enumerate(labels, 1))}]" if len(labels) > 1 else ""
        lines.append(f"ASSISTANT: {gist}{item_note}")
    if getattr(state, "pending_email", None):
        lines.append("ASSISTANT: (just asked who the email is for: recipient name, company, role)")
    from src.config import cfg
    if cfg.CONVERSATION_MEMORY and lines:      # the facts the recent turns alone cannot show (the first request, the use case in focus)
        from src.conversation.memory import pinned_facts
        facts = pinned_facts(state)
        if facts:
            lines.insert(0, "PINNED: " + " | ".join(facts))
    return "\n".join(lines)


def read_turn(message: str, digest: str = "", timeout_ms: int = 12000) -> TurnReading:
    """Read one message in context. Always returns a reading (error set on failure), never raises."""
    t0 = time.perf_counter()
    try:
        from src.config import cfg
        from src.utils.gemini_client import get_gemini_client, thinking_kwargs

        prompt = (f"CONVERSATION SO FAR:\n{digest}\n\n" if digest else "CONVERSATION SO FAR: (none, this is the first message)\n\n") + f"NEW MESSAGE:\n{message}"
        resp = get_gemini_client().models.generate_content(
            model=cfg.GENERATION_MODEL,
            contents=prompt,
            config={"system_instruction": SYSTEM_PROMPT, "response_mime_type": "application/json", "temperature": 0.0,
                    "http_options": {"timeout": timeout_ms}, **thinking_kwargs()},
        )
        raw = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", (resp.text or "").strip()))
        reading = parse_reading(raw)
    except Exception as exc:
        reading = TurnReading(error=f"{type(exc).__name__}: {str(exc)[:80]}")
    reading.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return reading


# What the pipeline actually did, in the same vocabulary, so the two can be compared.
_ROUTE_FOR_ACT = {
    "chat": "chat", "lookup": "lookup", "rework": "rework", "detail": "detail", "analysis": "analysis",
    "deliverable": "deliverable", "answer": "answer", "off_topic": "lookup",   # off-topic questions are looked up, then dead-ended
}


def route_of(response: Any) -> str:
    """The route a finished turn took: chat | clarify | deliverable | rework | detail | analysis | lookup."""
    if getattr(response, "route", ""):
        return response.route
    if getattr(response, "clarification_needed", False):
        return "clarify"
    if getattr(response, "deliverables", None):
        return "deliverable"
    g = getattr(response, "grounded_response", None)
    if g is not None and getattr(g, "intent", "") == "CHAT":
        return "chat"
    return "lookup"


def agrees(reading: TurnReading, route: str) -> bool:
    """Does the reading match the route that ran? A deliverable that stopped to ask a question still agrees."""
    if reading.error:
        return False
    if route == "clarify":
        return reading.act in ("deliverable", "lookup") and bool(reading.missing_info or reading.act == "lookup" or reading.clarifying_question)
    if reading.act == "answer":
        return route in ("deliverable", "answer", "lookup", "clarify")   # the reply to a question the assistant asked
    return _ROUTE_FOR_ACT.get(reading.act) == route
