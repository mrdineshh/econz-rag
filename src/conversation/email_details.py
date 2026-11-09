"""
src/conversation/email_details.py

Who is the email for? An outreach email needs a recipient, a company and (ideally) a role. Instead of
letting the model invent "Sarah at Acme", the assistant asks for what is missing, then drafts with the
answers. This module extracts those details from free text (the request, or the user's reply to the
follow-up questions) and builds the follow-up message.

The extraction is one small JSON call; if the model is unavailable a rule-based fallback still picks
up an email address and the "skip" intent, so the flow degrades to asking again instead of failing.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List

FIELDS = ("recipient_name", "recipient_role", "company", "client_id", "notes")

_SKIP_RE = re.compile(
    r"^\s*(skip|no|none|nope|n/?a|not now|don'?t know|just (draft|write|do) it|go ahead|draft it|generic|"
    r"no details|you decide)\b[\s.!]*$",
    re.I,
)

_SYSTEM = """\
You extract details for an outreach email from a message. Output ONLY JSON:
{"recipient_name": "", "recipient_role": "", "company": "", "client_id": "", "notes": "", "is_answer": true, "skip": false}

- recipient_name: the person the email is addressed to (full name if given). Empty if not stated.
- recipient_role: their job title. Empty if not stated.
- company: the recipient's organisation. Empty if not stated.
- client_id: any client / account / reference ID. Empty if not stated.
- notes: anything else the sender wants mentioned (a topic, a pain point, a meeting reference). Empty if none.
- skip: true only if the message says to go ahead without details (e.g. "skip", "no", "just draft it").
- is_answer: when MODE is "reply", true if the message supplies details or says skip; false if it is
  clearly a different, unrelated request. In MODE "request" always true.
NEVER invent a name, role, company or ID. If it is not in the message or the conversation, leave it empty.
"""


def _empty() -> Dict[str, Any]:
    return {**{f: "" for f in FIELDS}, "skip": False, "is_answer": True}


def _fallback(text: str) -> Dict[str, Any]:
    d = _empty()
    if _SKIP_RE.match(text or ""):
        d["skip"] = True
    m = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text or "")
    if m:
        d["notes"] = f"Recipient email: {m.group(0)}"
    return d


def extract_email_details(text: str, conversation_context: str = "", mode: str = "request") -> Dict[str, Any]:
    """Details found in `text` (the conversation is only there to resolve 'the client we discussed')."""
    text = (text or "").strip()
    if not text:
        return _empty()
    if mode == "reply" and _SKIP_RE.match(text):
        return {**_empty(), "skip": True}
    try:
        from src.config import cfg
        from src.utils.gemini_client import get_gemini_client, thinking_kwargs

        prompt = f"MODE: {mode}\n"
        if conversation_context:
            prompt += f"\nConversation so far (context only):\n{conversation_context}\n"
        prompt += f"\nMessage:\n{text}"
        resp = get_gemini_client().models.generate_content(
            model=cfg.GENERATION_MODEL,
            contents=prompt,
            config={
                "system_instruction": _SYSTEM,
                "response_mime_type": "application/json",
                "temperature": 0.0,
                "http_options": {"timeout": 30000},
                **thinking_kwargs(),
            },
        )
        data = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", (resp.text or "").strip()))
        out = _empty()
        for f in FIELDS:
            out[f] = " ".join(str(data.get(f) or "").split())[:200]
        out["skip"] = bool(data.get("skip"))
        out["is_answer"] = bool(data.get("is_answer", True))
        return out
    except Exception as exc:     # never block the user on the helper model
        print(f"[email_details] extraction failed ({type(exc).__name__}); using fallback")
        return _fallback(text)


def merge(base: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """New non-empty values win; skip is sticky."""
    out = dict(base or _empty())
    for f in FIELDS:
        if (new or {}).get(f):
            out[f] = new[f]
    out["skip"] = bool(out.get("skip") or (new or {}).get("skip"))
    return out


def missing(details: Dict[str, Any]) -> List[str]:
    """Which of the essentials are still unknown."""
    gaps = []
    if not details.get("recipient_name"):
        gaps.append("recipient_name")
    if not details.get("company"):
        gaps.append("company")
    if not details.get("recipient_role"):
        gaps.append("recipient_role")
    return gaps


def needs_followup(details: Dict[str, Any]) -> bool:
    """Ask unless the user waved it off or already gave the recipient AND the company."""
    if details.get("skip"):
        return False
    return bool(set(missing(details)) & {"recipient_name", "company"})


_QUESTIONS = {
    "recipient_name": "**Recipient's name** (and a client ID, if you track one)",
    "company": "**Company** the email is going to",
    "recipient_role": "**Their role / title**",
}


def followup_message(details: Dict[str, Any]) -> str:
    gaps = missing(details)
    lines = [f"{i}. {_QUESTIONS[g]}" for i, g in enumerate(gaps, start=1)]
    known = [f"{label}: {details[key]}" for key, label in
             (("recipient_name", "Name"), ("company", "Company"), ("recipient_role", "Role")) if details.get(key)]
    intro = "Before I draft this email, I need a few details so it is properly addressed"
    if known:
        intro += f" (so far I have {', '.join(known)})"
    return (
        f"{intro}:\n\n" + "\n".join(lines) +
        "\n\nAnything specific you want mentioned is welcome too. Reply with what you have, "
        "or say **skip** and I will draft it without."
    )


def first_name(details: Dict[str, Any]) -> str:
    name = (details or {}).get("recipient_name", "").strip()
    return name.split()[0] if name else ""
