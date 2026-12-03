"""
src/generation/library_support.py

Whether an answer is FOUND in the library or COMPOSED from it.

The guard against inventing use cases used to count the share of claims the model labelled DERIVED. That label is the model's own judgement and
moves from run to run: the same healthcare list came back with more than half its claims "derived" in about 3 runs in 10, and was refused as
if it were an invented use case. So it is measured from what the answer actually says:

    support of a claim  = how well the library text it cites backs it (src/generation/claim_verifier.py)
    support of an answer = the average over its claims (a claim that cites nothing, or states a figure or name its source lacks, counts as 0)

How a claim is judged is the verifier's: by MEANING, against all the chunks the claim cites, with figures and names checked exactly. It used to
be the share of the claim's words found in its source, which pulled against the copy guard (the more faithfully the writer put the source in its own
words, the lower the score, and a good answer was refused as composed). The word measure remains only as the fallback for when meaning cannot be
measured (`claim_support`), calibrated as before:

    real library lists, whichever way the model labelled them      0.66 - 0.73 by wording; measured by meaning: see tests/test_claim_verification.py
    an invented use case (stitched from capabilities)              0.14 - 0.15 by wording

The answer's support is measured on the text the model wrote, before it is reworded for readers, and stored on the response. An answer whose
support is below LIBRARY_SUPPORT_MIN counts as composed. No model call of its own: the validator has usually measured every claim already.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Iterable, List, Optional

from src.generation import claim_verifier


def _stem(word: str) -> str:
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)]
    return word


def _words(text: str) -> set:
    stop = claim_verifier._stopwords()
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in stop and len(w) > 2}


def claim_support(text: str, cited_text: str) -> float:
    """
    The WORDING measure: the share of the claim's content words found in the text it cites (0.0 when it cites nothing or says nothing). Used
    only when meaning cannot be measured; a faithful paraphrase scores low on it.
    """
    mine = _words(claim_verifier.strip_label(text or ""))
    if not mine or not (cited_text or "").strip():
        return 0.0
    return len(mine & _words(cited_text)) / len(mine)


def answer_support(sections: Iterable[Any], evidence_items: Iterable[Any], embedder: Optional[Callable] = None,
                   judge: Optional[Callable] = None) -> Optional[float]:
    """
    The average support of an answer's claims, or None when there is nothing to measure. A claim the validator already measured (it carries
    `support`) is not measured again; the others are verified together, in one pass.
    """
    evidence_items = list(evidence_items or [])
    scores: List[Optional[float]] = []
    blocked: List[bool] = []
    pending: List[tuple] = []
    for section in sections or []:
        for claim in getattr(section, "claims", []) or []:
            text = getattr(claim, "text", "") or ""
            if not text.strip() or not claim_verifier.is_statement(text):
                continue
            known = getattr(claim, "support", None)
            if known is not None:
                scores.append(float(known))
                blocked.append(getattr(getattr(claim, "level", None), "value", getattr(claim, "level", None)) == "UNSUPPORTED")
            else:
                scores.append(None)
                blocked.append(False)
                pending.append((len(scores) - 1, text, list(getattr(claim, "chunk_ids", None) or [])))
    if pending:
        verdicts = claim_verifier.verify_claims([(t, ids) for _, t, ids in pending], evidence_items, embedder=embedder, judge=judge)
        for (slot, _, _), verdict in zip(pending, verdicts):
            scores[slot], blocked[slot] = verdict.support, verdict.blocked
    if not scores:
        return None
    # A claim that was blocked is not shown when the answer has backed content (render_markdown drops it), so it does not weigh on the lines that
    # are shown: one embellished sentence must not make a real answer count as composed. When MOST of what the writer said was blocked, the
    # answer is mostly not from the library, and the blocked claims count (as zero).
    from src.config import cfg
    kept = [s for s, b in zip(scores, blocked) if not b]
    if not kept:
        return 0.0
    counted = scores if (len(scores) - len(kept)) / len(scores) >= cfg.LIBRARY_BLOCKED_SHARE_MAX else kept
    return round(sum(counted) / len(counted), 3)
