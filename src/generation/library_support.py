"""
src/generation/library_support.py

Whether an answer is FOUND in the library or COMPOSED from it.

The guard against inventing use cases used to count the share of claims the model labelled DERIVED. That label is the model's own judgement and
moves from run to run: the same healthcare list came back with more than half its claims "derived" in about 3 runs in 10, and was refused as
if it were an invented use case. Measured instead by what the answer actually says, a list of real library use cases and an invented one are
far apart:

    support of a claim  = the share of its words (ignoring filler) that appear in the library text it cites
    support of an answer = the average over its claims (a claim that cites nothing counts as 0)

    real library lists, whichever way the model labelled them      0.66 - 0.73, every claim cited
    an invented use case (stitched from capabilities)              0.14 - 0.15, half the claims cite nothing

The answer's support is measured on the text the model wrote, before it is reworded for readers, and stored on the response. An answer whose
support is below LIBRARY_SUPPORT_MIN counts as composed. Pure text arithmetic: no model call.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Optional

_STOP = frozenset(
    "the a an and or of for to in on at by with from as is are be it its this that these those their they can will help helps use using used "
    "into than then also such more most each per via".split())
# Lines that recommend or hedge rather than state what the library says: not part of the measurement.
_NOT_A_STATEMENT = re.compile(r"^\s*(Next step|To validate|Note)\s*:", re.I)
_LABEL = re.compile(r"^\s*(Challenge|Solution|Outcome|Capability|How it works|What it takes|In practice|Goal|Need|Idea)\s*:\s*", re.I)


def _stem(word: str) -> str:
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)]
    return word


def _words(text: str) -> set:
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in _STOP and len(w) > 2}


def claim_support(text: str, cited_text: str) -> float:
    """The share of the claim's content words found in the text it cites (0.0 when it cites nothing or says nothing)."""
    mine = _words(_LABEL.sub("", text or "", count=1))
    if not mine or not (cited_text or "").strip():
        return 0.0
    return len(mine & _words(cited_text)) / len(mine)


def answer_support(sections: Iterable[Any], evidence_items: Iterable[Any]) -> Optional[float]:
    """The average support of an answer's claims, or None when there is nothing to measure."""
    by_id = {getattr(i, "chunk_id", None): i for i in (evidence_items or [])}
    scores = []
    for section in sections or []:
        for claim in getattr(section, "claims", []) or []:
            text = getattr(claim, "text", "") or ""
            if not text.strip() or _NOT_A_STATEMENT.match(text):
                continue
            cited = " ".join(
                (getattr(by_id[c], "content", "") or "") for c in (getattr(claim, "chunk_ids", None) or []) if c in by_id)
            scores.append(claim_support(text, cited))
    return round(sum(scores) / len(scores), 3) if scores else None
