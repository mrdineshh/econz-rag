"""
src/conversation/capability_question.py

"What are the different types of mail that can be written?", "what kind of documents can you make?", "what can you do?"
ask what the assistant CAN produce. They are not requests to produce it: reading "mail" as "draft an email" sent the user a
form asking for a recipient, and the reply "skip" then drafted nothing and was refused.

How each is answered:
  * a kind of material the LIBRARY holds (emails, pitch scripts, one-pagers): looked up in the library, so the answer names the
    real templates and scripts (e.g. the email Templates A to D per industry) with their sources, not a generic list
  * a kind the assistant only GENERATES (a deck, a document): a fixed answer specific to that kind
  * a general "what can you do": a fixed overview

It is strict: a message that also asks for the thing ("draft an email to ...", "write me a deck on ...") is never treated as a
question about it.
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

_KINDS = (r"(?:e-?mails?|mails?|messages?|letters?|pitch(?:es)?|decks?|presentations?|slides?|ppts?|documents?|docs?|reports?|"
          r"proposals?|one[\s-]?pagers?|tables?|content|material|materials|deliverables?|outputs?|formats?)")
_MAKE = r"(?:written|drafted|created|made|generated|produced|prepared|composed|built)"

_PATTERNS = (
    # "what are the different types of mail that can be written"
    re.compile(rf"\b(?:what|which)\b.{{0,40}}\b(?:types?|kinds?|sorts?|forms?|formats?|variants?|options?)\b.{{0,25}}\b{_KINDS}\b", re.I),
    # "what kinds of emails can you write" / "what documents can you make"
    re.compile(rf"\b(?:what|which)\b(?:\s+\w+){{0,3}}\s+{_KINDS}\s+(?:can|could|do|does)\s+(?:you|i|we|this|the\s+assistant)\b", re.I),
    # "what can you write / draft / create / make / produce / generate for me"
    re.compile(r"\bwhat\s+(?:all\s+)?(?:can|could)\s+(?:you|i|we)\s+(?:write|draft|create|make|generate|produce|prepare|build|do)\b", re.I),
    # "what can be written / created"
    re.compile(rf"\bwhat\s+(?:all\s+)?(?:can|could)\s+be\s+{_MAKE}\b", re.I),
    # "what are you able to do". ("What do you offer / provide" asks about Econz's offerings: that is answered from the library.)
    re.compile(r"\bwhat\s+are\s+you\s+(?:able|capable)\s+(?:to|of)\b", re.I),
    re.compile(r"\bwhat\s+(?:kind|type|sort)s?\s+of\s+(?:things|work|help|output|content|deliverables?)\s+(?:can|do)\s+you\b", re.I),
)

# A real request to make the thing: never a capability question.
_REQUEST_RE = re.compile(
    r"\b(?:draft|write|compose|create|generate|prepare|make|send|build|give\s+me|i\s+(?:need|want))\s+(?:me\s+)?(?:an?\s+|the\s+|some\s+)?"
    r"(?:\w+\s+){0,3}" + _KINDS + r"\b(?:\s+(?:to|for|on|about|regarding)\b)", re.I)

REPLY = (
    "Here is what I can do:\n\n"
    "- **Find use cases** in the Econz library by industry or problem, with one line on each and the source it comes from.\n"
    "- **Give details** on any use case you pick, taken from the library.\n"
    "- **Suggest ideas** from capabilities Econz already has when a topic is not in the library. These are labelled as ideas, "
    "not existing use cases.\n"
    "- **Draft written material** from a use case: an outreach email, a sales pitch or call script, a one-page brief, a longer "
    "document or proposal, a table, or a slide presentation.\n"
    "- **Change what I wrote**: shorter, simpler, a different tone, one slide or one section reworded.\n"
    "- **Work from your own material**: attach a file or paste text and I will use it.\n\n"
    "Tell me the industry or use case and which of these you want, and I will start."
)

# Kinds the library itself holds: the question is looked up in the library so the answer names what is really there.
# (The email types are the library's own: Templates A to D in every industry's email document, and the three playbooks.)
LIBRARY_LOOKUPS = {
    "EMAIL": ("the types of email template in the library: Template A cold outreach / prospecting, Template B follow-up after a "
              "discovery call or demo, Template C event or webinar invite or re-engagement nudge, Template D executive-level nurture "
              "email, the persona-based email templates, the follow-up and solution emails, and the industry and pain-point "
              "outreach templates"),
    "PITCH": ("the parts of the call pitch scripts in the library: the 15-second opener, the one-line positioning statement, the "
              "discovery questions, the value proposition talk track, the objection handling, the competitive differentiation "
              "talking points, and the closing next step ask"),
    "ONE_PAGER": ("the parts of the one-pagers in the library: the headline value proposition, the key pillars, the top use cases, "
                  "why Econz, and the call to action"),
}

# Kinds the assistant only generates (nothing in the library describes them): an answer specific to the kind.
KIND_REPLIES = {
    "PRESENTATION": (
        "I can build a slide presentation from a use case: 5 to 10 slides, with a title slide, the problem, the solution and "
        "benefits, an architecture overview, and a closing slide of recommended next steps. It is built from what the library says "
        "about that use case; for an idea that is not in the library it is marked as a proposal.\n\n"
        "You can then change it: a different audience (for example a plant manager or a CFO), shorter or longer, or one slide "
        "reworded (\"change slide 3 to ...\").\n\nWhich use case, and for which audience, should I build it for?"
    ),
    "DOCUMENT": (
        "I can write a structured, multi-section document or proposal from a use case, built from what the library says about it "
        "(and marked as a proposal when the idea is not in the library). I can also make a one-page brief, or a table with the "
        "columns you name (for example an evidence table or a comparison table).\n\nYou can then ask for it shorter, simpler, or "
        "for a different audience.\n\nWhich use case should the document be about?"
    ),
}


def _named_kind(message: str) -> Optional[str]:
    """The one kind of material the question names (EMAIL, PITCH, PRESENTATION, ...), or None when it names none or several."""
    from src.conversation import deliverable_vocabulary as vocabulary
    kinds = vocabulary.detect_types(message or "")
    if not kinds and re.search(r"\b(?:one|1)[\s-]?pagers\b", message or "", re.I):      # the vocabulary has the singular only
        kinds = ["ONE_PAGER"]
    return kinds[0] if len(kinds) == 1 else None


def is_capability_question(message: str) -> bool:
    text = (message or "").strip()
    if not text or len(text.split()) > 30:
        return False
    if _REQUEST_RE.search(text):
        return False
    return any(p.search(text) for p in _PATTERNS)


def route_for(message: str) -> Optional[Tuple[str, str]]:
    """
    None when the message is not a capability question. Otherwise ("library", what to look up) for a kind the library holds, or
    ("reply", the answer) for everything else.
    """
    if not is_capability_question(message):
        return None
    kind = _named_kind(message)
    if kind in LIBRARY_LOOKUPS:
        from src.retrieval import library_catalog
        catalog = library_catalog.answer_for(kind)         # the library's own section headings: complete and the same every time
        if catalog:
            return ("reply", catalog)
        return ("library", LIBRARY_LOOKUPS[kind])           # the library could not be read: an ordinary lookup instead
    if kind in KIND_REPLIES:
        return ("reply", KIND_REPLIES[kind])
    return ("reply", REPLY)


def reply_for(message: str) -> Optional[str]:
    """The fixed answer, when this question has one (it has none when the answer comes from the library)."""
    route = route_for(message)
    return route[1] if route and route[0] == "reply" else None
