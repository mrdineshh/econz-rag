"""
src/conversation/small_talk.py

A bare greeting, thanks or goodbye ("hi", "thanks, that helps", "bye") needs no model: reading it costs a ~3,000-token
understanding prompt plus a second call to write a reply, for an answer that never varies in substance. This answers
exactly those messages from a fixed reply, and ONLY those.

It is deliberately strict. Anything with a question mark, any content words, or more than a few words is not small talk
and goes to the model as before: "hi, tell me about banking" and "thanks, now give me retail use cases" must never be
swallowed. Words that might be an answer to a question the assistant just asked ("ok", "yes", "sure", "got it") are not
included for the same reason.
"""
from __future__ import annotations

import re
from typing import Optional

_GREETING = r"(?:hi+|hello+|hey+|hiya|howdy|greetings|good\s+(?:morning|afternoon|evening|day))"
_THANKS = (r"(?:thanks|thank\s+you|thankyou|thx|cheers)(?:\s+(?:so|very)\s+much|\s+a\s+lot)?"
           r"(?:[\s,]+(?:that|this|it)(?:\s+(?:really|very))?\s+(?:helps|helped|was\s+helpful|is\s+helpful|was\s+great|is\s+great))?")
_BYE = r"(?:bye+|goodbye|good\s+bye|see\s+you(?:\s+later)?|take\s+care)"
_ADDRESS = r"(?:there|team|all|everyone|folks|again|econz)"

_RE = {
    "greeting": re.compile(rf"^\s*{_GREETING}(?:[\s,]+{_ADDRESS})?[\s!.]*$", re.I),
    "thanks": re.compile(rf"^\s*{_THANKS}(?:[\s,]+{_ADDRESS})?[\s!.]*$", re.I),
    "goodbye": re.compile(rf"^\s*{_BYE}(?:[\s,]+{_ADDRESS})?[\s!.]*$", re.I),
}

_MAX_WORDS = 7

REPLIES = {
    "greeting": ("Hello! I'm Econz Intelligence. Ask me for use cases in an industry, what Econz can do for a customer, "
                 "or ask me to draft a pitch, an email or a deck."),
    "thanks": "You're welcome! Tell me if you want more detail on any use case, or a pitch, an email or a deck from it.",
    "goodbye": "Goodbye! Come back any time you need use cases, a pitch, an email or a deck.",
}


def kind_of(message: str) -> Optional[str]:
    """'greeting', 'thanks' or 'goodbye' when the WHOLE message is that and nothing else; otherwise None."""
    text = message or ""
    if "?" in text or len(text.split()) > _MAX_WORDS or not text.strip():
        return None
    for kind, pattern in _RE.items():
        if pattern.match(text):
            return kind
    return None


def reply_for(message: str) -> Optional[str]:
    kind = kind_of(message)
    return REPLIES[kind] if kind else None
