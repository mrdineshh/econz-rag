"""
src/storage/chat_title.py

The one-line name a conversation gets in the sidebar: a few words about what it is, not the whole first message. The browser applies the same rule
(frontend/src/lib/chatTitle.js) so the name does not change when the list is reloaded. Deterministic and instant: no model call.

  "Can you give me some use cases for HRM?"            -> "Use cases for HRM"
  "make a presentation on remote patient monitoring"   -> "Presentation on remote patient monitoring"
  "go through this document and tell me which industry it aligns with" -> "Which industry it aligns with"
"""
from __future__ import annotations

import re

MAX_WORDS = 7
MAX_CHARS = 42

# Greetings, politeness and request verbs at the start say nothing about the subject.
_LEAD_INS = [
    r"^(?:hi|hello|hey|hii|good (?:morning|afternoon|evening))\b[\s,!.:-]*",
    r"^(?:please|kindly|ok(?:ay)?|so|and|also)\b[\s,:-]*",
    r"^(?:can|could|would|will)\s+(?:you|i|we)\s+(?:please\s+)?(?:(?:get|have|see|know)\s+(?:(?:a|an|the|some|any)\b\s*)?)?",
    r"^(?:i|we)\s+(?:would like|want|need|wish|am looking|are looking|'d like)\s+(?:to\s+|for\s+)?(?:know\s+|see\s+|get\s+|have\s+)?",
    r"^(?:i'd like|i’d like)\s+(?:to\s+)?(?:know\s+|see\s+|get\s+|have\s+)?",
    r"^(?:go through|look at|read|review|summari[sz]e|analy[sz]e)\s+(?:this|the|my|these)\s+(?:document|file|pdf|doc|deck|brief|attachment|material|text)\s+(?:and\s+)?(?:tell me\s+|let me know\s+|say\s+|explain\s+)?",
    r"^(?:give|show|tell|provide|share|send|get|find|list|explain|describe)\s+(?:me|us)\s+(?:(?:a|an|the|some|all|any|few)\b\s*)?",
    r"^(?:draft|create|make|prepare|write|build|generate|produce)\s+(?:me|us)?\s*(?:(?:a|an|the|some)\b\s*)?",
    r"^(?:what|which|who|how|why|when|where)\s+(?:are|is|do|does|did|can|could|would|should|to)\s+(?:(?:the|a|an|your|our|you)\b\s*)?",
    r"^(?:tell me|let me know|may i know|i want to know|do you know)\s+(?:about\s+|what\s+|which\s+|how\s+)?(?:(?:the|a|an)\b\s*)?",
    r"^(?:is there|are there|do you have|have you got)\s+(?:(?:any|a|an|the)\b\s*)?",
    r"^(?:about|regarding|on)\s+(?:(?:the|a|an)\b\s*)?",              # what is left after "tell me" / "give me"
]
_LEADS = [re.compile(p, re.I) for p in _LEAD_INS]
_TAIL = re.compile(r"[\s?.!,;:]+$")
_GREETING_ONLY = re.compile(r"^(?:hi|hello|hey|hii)\b[\s,!.]*(?:\w+\s*){0,2}[\s?.!]*$", re.I)
_WHAT_HAVE = re.compile(r"^what\s+(.+?)\s+(?:does|do)\s+(?:econz|you|your team|the team)\s+have\b[,\s]*(.*)$", re.I)


def short_title(query: str, fallback: str = "New Conversation") -> str:
    """A few words about the message, at most MAX_WORDS words and MAX_CHARS characters, first letter capital."""
    text = " ".join(str(query or "").split())
    text = re.sub(r"^\[\s*(?:qa|test)\s*\]\s*", "", text, flags=re.I)
    if not text:
        return fallback
    if _GREETING_ONLY.match(text):                       # "hi", "hi team": nothing else to name it by
        plain = _TAIL.sub("", text)
        return plain[:1].upper() + plain[1:]
    m = _WHAT_HAVE.match(text)
    if m:                                                # "what use cases does Econz have, by industry?" -> "use cases by industry"
        text = " ".join(x for x in (m.group(1), m.group(2)) if x)
    stripped = text
    for _ in range(3):                                   # "hi, can you please give me ..." takes a few passes
        before = stripped
        for lead in _LEADS:
            stripped = lead.sub("", stripped, count=1).lstrip()
        if stripped == before:
            break
    stripped = _TAIL.sub("", stripped)
    if len(stripped) < 3:                                # the whole message was lead-in ("give me some"): use the message itself
        stripped = _TAIL.sub("", text)
    words = stripped.split()
    cut = len(words) > MAX_WORDS
    title = " ".join(words[:MAX_WORDS])
    if len(title) > MAX_CHARS:
        title = title[:MAX_CHARS].rsplit(" ", 1)[0] if " " in title[:MAX_CHARS] else title[:MAX_CHARS]
        cut = True
    title = _TAIL.sub("", title)
    title = title[:1].upper() + title[1:]
    return (title + "...") if cut else (title or fallback)

# -- A proper title from the model ------------------------------------------------------------------------------------------
# The rule above only trims the question. The model names the TOPIC instead ("Remote patient monitoring pitch"), the way ChatGPT and
# Claude do. It runs after the answer is saved, in the background, so the person never waits for it, and the rule's title stays in
# place whenever the model is unavailable, slow or gives something unusable.
AI_MAX_WORDS = 6
AI_MAX_CHARS = 48
_BAD_TITLE = re.compile(r"^(?:new )?(?:conversation|chat|title|untitled)\b", re.I)


def clean_ai_title(raw: str) -> str:
    """The model's reply cut down to a safe one-line title, or '' if it is not usable."""
    text = str(raw or "").strip().splitlines()[0] if str(raw or "").strip() else ""
    text = re.sub(r"^(?:title|name)\s*[:\-]\s*", "", text, flags=re.I)
    text = _TAIL.sub("", text.strip())
    text = text.strip("\"'`*#_ ").strip()
    text = _TAIL.sub("", text)
    words = text.split()
    if not words or len(words) > AI_MAX_WORDS + 2 or _BAD_TITLE.match(text):
        return ""
    title = " ".join(words[:AI_MAX_WORDS])
    if len(title) > AI_MAX_CHARS:
        title = title[:AI_MAX_CHARS].rsplit(" ", 1)[0]
    title = _TAIL.sub("", title)
    # One style for every name: sentence case. "Rural Healthcare Use Cases" -> "Rural healthcare use cases"; acronyms and names ("HRM", "SAP") stay.
    parts = title.split()
    parts = [parts[0]] + [w.lower() if len(w) > 1 and w[0].isupper() and w[1:].islower() else w for w in parts[1:]]
    title = " ".join(parts)
    return title[:1].upper() + title[1:] if len(title) >= 3 else ""


def ai_title(query: str, answer: str = "") -> str:
    """Ask the small utility model for a 2-6 word topic title. Returns '' on any failure (the caller keeps the rule's title)."""
    import os
    if os.environ.get("AI_CHAT_TITLES", "1").strip().lower() in ("0", "false", "no", "off") or os.environ.get("PYTEST_CURRENT_TEST"):
        return ""
    text = " ".join(str(query or "").split())[:400]
    if not text or _GREETING_ONLY.match(text):          # "hi": nothing to name, so no invented topic
        return ""
    try:
        from google.genai import types
        from src.config import cfg
        from src.utils.gemini_client import get_gemini_client, thinking_kwargs
        model = cfg.UTILITY_MODEL
        gist = " ".join(str(answer or "").split())[:300]
        prompt = f"First message: {text}\n" + (f"Start of the answer: {gist}\n" if gist else "") + "Title:"
        resp = get_gemini_client().models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You name chats in a sales-enablement app. Reply with ONLY a title of 2 to 6 words that says what the conversation is about "
                    "(the topic and, if clear, the kind of material: use cases, pitch, email, deck). Do not copy the question. No quotes, no full stop, "
                    "no words like 'Conversation' or 'Chat'. Use the person's language. Examples: 'Remote patient monitoring pitch', "
                    "'Fraud detection use cases', 'HR automation ideas', 'Customer brief review'."
                ),
                temperature=0.2,
                max_output_tokens=64,
                **thinking_kwargs(model),
            ),
        )
        return clean_ai_title(getattr(resp, "text", "") or "")
    except Exception as exc:
        print(f"[chat_title] model title not made ({type(exc).__name__}: {str(exc)[:80]})")
        return ""
