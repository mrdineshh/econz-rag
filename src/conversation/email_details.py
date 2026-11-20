"""
src/conversation/email_details.py

Who is the email for, and what is it about? An outreach email needs a recipient, a company and (ideally) a role. Instead of
letting the model invent "Sarah at Acme", the assistant asks for what is missing, then drafts with the answers.

The questions depend on which of the library's four email scenarios is wanted (see email_type.py):
  * follow-up after a call or demo: what was discussed (and the agreed next step), so the recap is not made up
  * event / webinar invite: the event, when it is and where to register, so the invite is not made up
  * executive nurture: what the executive cares about
  * cold outreach: the recipient only, as before
Every question can be skipped ("skip"): the email is then written without that detail, never with an invented one.

This module extracts the details from free text (the request, or the user's reply to the follow-up questions) and builds the
follow-up message. The extraction is one small JSON call; if the model is unavailable a rule-based fallback still picks up an
email address, the email type and the "skip" intent, so the flow degrades to asking again instead of failing.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from src.conversation import email_type as etype

FIELDS = ("recipient_name", "recipient_role", "company", "client_id", "notes",
          "email_type", "discussed", "next_step", "event_name", "event_when", "event_link", "topic")

_SKIP_RE = re.compile(
    r"^\s*(skip|no|none|nope|n/?a|not now|don'?t know|just (draft|write|do) it|go ahead|draft it|generic|"
    r"no details|you decide)\b[\s.!]*$",
    re.I,
)

_SYSTEM = """\
You extract details for an outreach email from a message. Output ONLY JSON:
{"recipient_name": "", "recipient_role": "", "company": "", "client_id": "", "notes": "", "discussed": "", "next_step": "",
 "event_name": "", "event_when": "", "event_link": "", "topic": "", "is_answer": true, "skip": false}

- recipient_name: the person the email is addressed to (full name if given). Empty if not stated.
- recipient_role: their job title only (CIO, Head of Operations). A description such as "a prospect" or "a retail lead" is not a title: empty.
- company: the recipient's organisation, by NAME. A generic description such as "a bank", "a retail prospect" or "the client" is not a name: empty.
- client_id: any client / account / reference ID. Empty if not stated.
- discussed: what was covered in an earlier call, demo or meeting, if stated. Merely saying that a call happened is not content: empty.
- next_step: the next step that was agreed or the sender wants to propose, if stated.
- event_name: the name or topic of an event or webinar the email invites to, if stated.
- event_when: its date and time, if stated. event_link: its registration or joining link, if stated.
- topic: the subject or priority the email should speak to (what the executive cares about), if stated.
- notes: anything else the sender wants mentioned (a pain point, a meeting reference). Empty if none.
- skip: true only if the message says to go ahead without details (e.g. "skip", "no", "just draft it").
- is_answer: when MODE is "reply", true if the message supplies details or says skip; false if it is
  clearly a different, unrelated request. In MODE "request" always true.
NEVER invent a name, role, company, date, link or ID. If it is not in the message or the conversation, leave it empty.
"""


def _empty() -> Dict[str, Any]:
    return {**{f: "" for f in FIELDS}, "skip": False, "is_answer": True}


# Words that say what WAS said on a call ("we discussed ...", "they asked about ...", "agreed to ..."). The topic of the email
# ("a follow-up after our discovery call about fraud detection") is not what was said, and a model that reads it as the discussion
# makes the recap up.
_DISCUSSION_CUE_RE = re.compile(
    r"\b(discuss\w*|talk(?:ed|ing) (?:about|through)|covered|went through|walked through|agree\w*|asked|raised|mention\w*|"
    r"concern\w*|interested in|wanted to|said|told|next step|they (?:need|want|have)|he (?:needs|wants|has)|she (?:needs|wants|has))\b", re.I)


def _with_type(out: Dict[str, Any], text: str, mode: str = "request") -> Dict[str, Any]:
    """The scenario is read from the user's own words by rule; a message that names none leaves it unchanged."""
    kind, explicit = etype.detect(text)
    if explicit:
        out["email_type"] = kind
    # In the first message, call details count only when the words describe the discussion, not merely its topic.
    if mode == "request" and not _DISCUSSION_CUE_RE.search(text or ""):
        out["discussed"] = out["next_step"] = ""
    return out


def _fallback(text: str, mode: str = "request") -> Dict[str, Any]:
    d = _empty()
    if _SKIP_RE.match(text or ""):
        d["skip"] = True
    m = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text or "")
    if m:
        d["notes"] = f"Recipient email: {m.group(0)}"
    link = re.search(r"https?://\S+", text or "")
    if link:
        d["event_link"] = link.group(0).rstrip(".,)")
    return _with_type(d, text, mode)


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
            if f != "email_type":
                out[f] = " ".join(str(data.get(f) or "").split())[:200]
        out["skip"] = bool(data.get("skip"))
        out["is_answer"] = bool(data.get("is_answer", True))
        return _with_type(out, text, mode)
    except Exception as exc:     # never block the user on the helper model
        print(f"[email_details] extraction failed ({type(exc).__name__}); using fallback")
        return _fallback(text, mode)


def merge(base: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """New non-empty values win; skip is sticky."""
    out = dict(base or _empty())
    for f in FIELDS:
        if (new or {}).get(f):
            out[f] = new[f]
    out["skip"] = bool(out.get("skip") or (new or {}).get("skip"))
    return out


def missing(details: Dict[str, Any]) -> List[str]:
    """Which details are still unknown, in the order they are asked (some are required, see needs_followup)."""
    d = details or {}
    kind = d.get("email_type") or ""
    gaps = []
    if not d.get("recipient_name"):
        gaps.append("recipient_name")
    if not d.get("company"):
        gaps.append("company")
    if not d.get("recipient_role"):
        gaps.append("recipient_role")
    if kind == etype.FOLLOW_UP and not d.get("discussed"):
        gaps.append("discussed")
    if kind == etype.EVENT_INVITE:
        if not d.get("event_name"):
            gaps.append("event_name")
        elif not (d.get("event_when") or d.get("event_link")):
            gaps.append("event_when")
    if kind == etype.EXEC_NURTURE and not d.get("topic"):
        gaps.append("topic")
    return gaps


# What must be known before drafting (the rest is asked only when the form is shown anyway).
_REQUIRED = {"": {"recipient_name", "company"}, etype.COLD_OUTREACH: {"recipient_name", "company"},
             etype.FOLLOW_UP: {"recipient_name", "company", "discussed"},
             etype.EVENT_INVITE: {"recipient_name", "company", "event_name"},
             etype.EXEC_NURTURE: {"recipient_name", "company"}}


def needs_followup(details: Dict[str, Any]) -> bool:
    """Ask unless the user waved it off or already gave what this kind of email cannot be written without."""
    if (details or {}).get("skip"):
        return False
    return bool(set(missing(details)) & _REQUIRED.get((details or {}).get("email_type") or "", _REQUIRED[""]))


_QUESTIONS = {
    "recipient_name": "**Recipient's name** (and a client ID, if you track one)",
    "company": "**Company** the email is going to",
    "recipient_role": "**Their role / title**",
    "discussed": "**What you discussed** on the call or demo, and the agreed next step if there is one",
    "event_name": "**The event**: its name or topic, the date and time, and the registration link if you have one",
    "event_when": "**The date and time** of the event, and the registration link if you have one",
    "topic": "**What the executive cares about**: the topic or priority the note should speak to",
}
_TYPE_QUESTION = ("**Kind of email**: cold outreach, follow-up after a call, event invite, or executive nurture "
                  "(I will write a cold outreach if you skip this)")

_IF_SKIPPED = {
    etype.FOLLOW_UP: " If you skip the call details, I will keep the recap general and will not make up what was discussed.",
    etype.EVENT_INVITE: " If you skip the event details, I will write the invite without a date or link and ask them to reply for the details.",
}


def followup_message(details: Dict[str, Any]) -> str:
    kind = (details or {}).get("email_type") or ""
    gaps = missing(details)
    questions = [_QUESTIONS[g] for g in gaps]
    if not kind and questions:
        questions.append(_TYPE_QUESTION)                  # the words named no scenario: ask which one (optional)
    lines = [f"{i}. {q}" for i, q in enumerate(questions, start=1)]
    known = [f"{label}: {details[key]}" for key, label in
             (("recipient_name", "Name"), ("company", "Company"), ("recipient_role", "Role")) if details.get(key)]
    intro = f"Before I draft this {etype.LABELS.get(kind, 'email')}, I need a few details so it is properly addressed"
    if known:
        intro += f" (so far I have {', '.join(known)})"
    return (
        f"{intro}:\n\n" + "\n".join(lines) +
        "\n\nAnything specific you want mentioned is welcome too. Reply with what you have, "
        "or say **skip** and I will draft it without." + _IF_SKIPPED.get(kind, "")
    )


def first_name(details: Dict[str, Any]) -> str:
    name = (details or {}).get("recipient_name", "").strip()
    return name.split()[0] if name else ""
