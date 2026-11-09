"""
src/generation/copy_guard.py

Detects answers that copy the source text instead of explaining it.

A claim "copies" a source when it contains a run of `min_run` or more consecutive words that appear,
in the same order, in a retrieved evidence chunk. Deterministic (no model call), case- and
punctuation-insensitive. Used by the grounded-generation pipeline to ask the model, once, to rewrite
copied claims in its own words.
"""
from __future__ import annotations

import re
from typing import Iterable, List, Set, Tuple

_WORD = re.compile(r"[a-z0-9]+(?:['’][a-z]+)?")


def tokenize(text: str) -> List[str]:
    """Lower-cased word tokens; punctuation, markdown and whitespace are ignored."""
    return _WORD.findall((text or "").lower().replace("’", "'"))


def _ngrams(tokens: List[str], n: int) -> Iterable[Tuple[str, ...]]:
    for i in range(len(tokens) - n + 1):
        yield tuple(tokens[i:i + n])


def build_source_index(evidence_texts: Iterable[str], min_run: int) -> Set[Tuple[str, ...]]:
    """All `min_run`-word sequences that occur in the evidence."""
    index: Set[Tuple[str, ...]] = set()
    for text in evidence_texts:
        index.update(_ngrams(tokenize(text), min_run))
    return index


def longest_copied_run(claim: str, index: Set[Tuple[str, ...]], min_run: int) -> int:
    """
    Length (in words) of the longest stretch of `claim` copied from the evidence, or 0 when there is
    none of at least `min_run` words.
    """
    tokens = tokenize(claim)
    if len(tokens) < min_run:
        return 0
    best = 0
    run = 0
    for i in range(len(tokens) - min_run + 1):
        if tuple(tokens[i:i + min_run]) in index:
            # consecutive matching windows form one longer copied run
            run = run + 1 if run else min_run
            best = max(best, run)
        else:
            run = 0
    return best


def find_copied_claims(claims: Iterable[str], evidence_texts: Iterable[str], min_run: int = 8) -> List[str]:
    """The claims that reproduce `min_run`+ consecutive words of the evidence."""
    claims = list(claims)
    index = build_source_index(evidence_texts, min_run)
    if not index:
        return []
    return [c for c in claims if longest_copied_run(c, index, min_run) > 0]


def copy_ratio(claims: Iterable[str], evidence_texts: Iterable[str], min_run: int = 8) -> float:
    """Share of claims (0..1) that copy the evidence."""
    claims = [c for c in claims if (c or "").strip()]
    if not claims:
        return 0.0
    return len(find_copied_claims(claims, evidence_texts, min_run)) / len(claims)


def rewrite_instruction(copied_claims: List[str], min_run: int) -> str:
    """Correction appended to the system prompt for the single rewrite attempt."""
    shown = "\n".join(f"- {c[:220]}" for c in copied_claims[:8])
    return (
        "\n\n## REWRITE REQUIRED — YOUR LAST ANSWER COPIED THE SOURCE\n"
        "These claims reproduce the source wording almost word for word:\n"
        f"{shown}\n"
        "Rewrite the WHOLE answer in your own words: explain the idea, combine facts across sources, "
        "and change the sentence structure. Keep every fact, product name and figure exactly as stated, "
        f"and keep the citations. Do not reuse any run of {min_run} or more consecutive words from the evidence."
    )
