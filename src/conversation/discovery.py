"""
src/conversation/discovery.py

A follow-up that finds out what the user is really after, the way a good consultant would, instead of "Would you like to know more?".

The language model writes the follow-up with the answer (it can offer choices taken from that very answer). This module covers the
cases where it wrote nothing or only a filler line: it asks ONE short discovery question, a different one each time, and never one
that was already asked in this conversation:

    goal       what the customer is trying to achieve      (choices from the answer when it shows several items)
    situation  how they handle it today, where it hurts
    scope      which team or department would use it first

A question is not a claim, so nothing here states a fact about the library or the customer. It runs only on answers that benefit from a
question (a library answer, a list, ideas), never on a rework, a greeting, a refusal, a draft or a deliverable.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, List, Tuple

DIMENSIONS = ("goal", "situation", "scope")

# The answer ends with a question, so the model's "Would you like to know more?" kind of line is the weakest possible one.
GENERIC_RE = re.compile(
    r"\b(would you like (to )?(know|learn|hear|explore|see)|do you want (to )?(know|learn|hear|see)|want to (know|learn|hear) more|"
    r"let me know if|feel free to|is there anything else|anything else (you|i)|more (information|details|info) (about|on)|"
    r"if you('d| would) like (to )?(know|learn|hear))\b", re.I)

ELIGIBLE_INTENTS = {"FACTUAL_LOOKUP", "COMPARISON", "RECOMMENDATION", "USE_CASE_DISCOVERY", "CAPABILITY_IDEAS"}


def is_generic(text: str) -> bool:
    return bool(GENERIC_RE.search(text or ""))


def eligible(grounded: Any, *, source: str = "", has_deliverables: bool = False, has_attachments: bool = False) -> bool:
    """Only a real library answer (or ideas) is followed by a question."""
    if grounded is None or getattr(grounded, "error", None) or getattr(grounded, "out_of_scope", False):
        return False
    if not getattr(grounded, "sections", None) or getattr(grounded, "generated", None) is not None:
        return False
    if has_deliverables or has_attachments or source == "capability_question_library":
        return False
    return str(getattr(grounded, "intent", "")) in ELIGIBLE_INTENTS


def asked_so_far(state: Any) -> List[str]:
    ctx = (getattr(state, "metadata", None) or {}).get("context")
    asked = ctx.get("asked") if isinstance(ctx, dict) else None
    return [a for a in (asked or []) if a in DIMENSIONS]


def _short_name(label: str, words: int = 6) -> str:
    name = re.split(r"\s+[-–—:]\s+", str(label or "").strip())[0]
    return " ".join(name.split()[:words]).rstrip(",;:.")


def question(dim: str, labels: Iterable[str]) -> str:
    names: List[str] = []
    for label in labels:
        name = _short_name(label)
        if name and name.lower() not in {n.lower() for n in names} and not re.search(r"[\d@\[\]]|https?://", name):
            names.append(name)
    if dim == "goal":
        if len(names) >= 2:
            top = names[:3]
            return f"Which of these is closest to what your customer needs: {', '.join(top[:-1])} or {top[-1]}? Or tell me the problem they want to solve."
        return "What is your customer trying to achieve? Tell me, and I will point you to the closest fit."
    if dim == "situation":
        return "How does your customer handle this today, and where does it hurt most?"
    return "Which team or department would use this first?"


def next_question(state: Any, grounded: Any) -> Tuple[str, str]:
    """(dimension, question) for the next unasked dimension, or ("", "") when all were asked or the answer is not eligible."""
    done = set(asked_so_far(state))
    for dim in DIMENSIONS:
        if dim not in done:
            labels = [s.label for s in (getattr(grounded, "sections", None) or []) if getattr(s, "claims", None) and s.label]
            return dim, question(dim, labels)
    return "", ""


def remember_asked(state: Any, dim: str) -> None:
    """Note, inside the conversation's context, that `dim` was asked (a new topic starts a new context, so it asks afresh)."""
    if not dim:
        return
    ctx = (getattr(state, "metadata", None) or {}).get("context")
    if isinstance(ctx, dict):
        ctx["asked"] = list(dict.fromkeys(asked_so_far(state) + [dim]))
