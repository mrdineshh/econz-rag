"""
src/conversation/email_type.py

Which of the library's four email scenarios is the user asking for? The industry email-template documents hold Template A (cold
outreach / prospecting), B (follow-up after a discovery call or demo), C (event or webinar invite or re-engagement nudge) and D
(executive-level nurture). Until now every email was written in one shape, the cold-outreach one: an invite never mentioned the
webinar, and a follow-up never asked what was discussed.

The type is read from the user's own words by rule (no model call). When the words name none, the type is "" (unspecified): the
email is written as a cold outreach, and the details form may ask which kind is wanted.
"""
from __future__ import annotations

import re
from typing import Tuple

COLD_OUTREACH, FOLLOW_UP, EVENT_INVITE, EXEC_NURTURE = "cold_outreach", "follow_up", "event_invite", "exec_nurture"
TYPES = (COLD_OUTREACH, FOLLOW_UP, EVENT_INVITE, EXEC_NURTURE)

LABELS = {COLD_OUTREACH: "cold outreach email", FOLLOW_UP: "follow-up email", EVENT_INVITE: "event invite email",
          EXEC_NURTURE: "executive nurture email", "": "email"}
TEMPLATES = {COLD_OUTREACH: "Template A: Cold Outreach / Prospecting", FOLLOW_UP: "Template B: Follow-Up After Discovery Call or Demo",
             EVENT_INVITE: "Template C: Event/Webinar Invite or Re-Engagement Nudge", EXEC_NURTURE: "Template D: Executive-Level Nurture Email"}

# An invitation or a nudge to come back: the strongest signal, even when the message also says "follow-up".
_INVITE_RE = re.compile(r"\b(invit\w*|join us|register|registration|save the date|re-?engag\w*|nudge|reconnect)\b", re.I)
_NURTURE_RE = re.compile(
    r"\b(nurtur\w*|thought[- ]leadership|point of view|executive[- ](?:briefing|note|perspective|update|insight|level|nurture)|"
    r"exec[- ](?:note|briefing|nurture)|c-?suite (?:note|email))\b", re.I)
_FOLLOW_UP_RE = re.compile(
    r"\b(follow[- ]?ups?|following up|post[- ](?:call|demo|meeting|session)|"
    r"after (?:our|the|a|my|last)\s+(?:\w+\s+)?(?:call|demo|meeting|conversation|discussion|workshop|session|chat)|"
    r"thank(?:s| you) for (?:the|our|your)\s+(?:\w+\s+)?(?:call|time|meeting|demo|session))\b", re.I)
_EVENT_RE = re.compile(r"\b(webinar|workshop|event|conference|summit|roundtable|meetup|masterclass)\b", re.I)
_COLD_RE = re.compile(r"\b(cold (?:outreach|email|mail)|prospecting|first[- ]touch|introduc\w+|intro email|first email)\b", re.I)


def detect(text: str) -> Tuple[str, bool]:
    """(type, explicit): the scenario the words name, and whether they named one. ("", False) when they name none."""
    t = text or ""
    if _INVITE_RE.search(t):
        return EVENT_INVITE, True
    if _NURTURE_RE.search(t):
        return EXEC_NURTURE, True
    if _FOLLOW_UP_RE.search(t):
        return FOLLOW_UP, True
    if _EVENT_RE.search(t):
        return EVENT_INVITE, True
    if _COLD_RE.search(t):
        return COLD_OUTREACH, True
    return "", False
