"""
src/generation/copy_guard.py

Detects answers that copy the source text instead of explaining it.

A claim "copies" a source when it contains a run of `min_run` or more consecutive words that appear,
in the same order, in a retrieved evidence chunk. Deterministic (no model call), case- and
punctuation-insensitive. Used by the grounded-generation pipeline to ask the model, once, to rewrite
copied claims in its own words.

Product and company names, technical identifiers and figures are NOT prose: the writer must keep them exactly as the evidence has them, so they
never count toward a copied run (and break it). Whether a rewrite is better than the first answer is not decided by how little it copies
alone: the pipeline also compares how well each is backed (src/generation/claim_verifier.py), so a rewrite that loses a fact or brings in an
invented one is not taken. Backing is judged by meaning, so rewording costs nothing there.
"""
from __future__ import annotations

import re
from typing import Iterable, List, Optional, Set, Tuple

_WORD = re.compile(r"[a-z0-9]+(?:['’][a-z]+)?")
_PROTECTED = "\0"           # stands in for a name or figure: it matches nothing, so it ends a run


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


def _prose_tokens(claim: str, protect: bool) -> List[str]:
    """The claim's words, with its product / company names, identifiers and figures replaced by a marker that ends any run."""
    tokens = tokenize(claim)
    if not protect or not tokens:
        return tokens
    from src.generation import claim_verifier
    spec = claim_verifier.specifics(claim)
    names = {t for n in spec.names for t in tokenize(n)}
    figures = {core for core, _ in spec.numbers}
    return [_PROTECTED if (t in names or t in figures) else t for t in tokens]


def longest_copied_run(claim: str, index: Set[Tuple[str, ...]], min_run: int, protect: bool = False) -> int:
    """
    Length (in words) of the longest stretch of `claim` copied from the evidence, or 0 when there is
    none of at least `min_run` words. With `protect`, names and figures are not prose and break a run.
    """
    tokens = _prose_tokens(claim, protect)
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


def find_copied_claims(claims: Iterable[str], evidence_texts: Iterable[str], min_run: int = 8, protect: bool = True) -> List[str]:
    """The claims that reproduce `min_run`+ consecutive words of the evidence (names and figures do not count: they must be kept as written)."""
    claims = list(claims)
    index = build_source_index(evidence_texts, min_run)
    if not index:
        return []
    return [c for c in claims if longest_copied_run(c, index, min_run, protect) > 0]


def copy_ratio(claims: Iterable[str], evidence_texts: Iterable[str], min_run: int = 8, protect: bool = True) -> float:
    """Share of claims (0..1) that copy the evidence."""
    claims = [c for c in claims if (c or "").strip()]
    if not claims:
        return 0.0
    return len(find_copied_claims(claims, evidence_texts, min_run, protect)) / len(claims)


def rewrite_instruction(copied_claims: List[str], min_run: int) -> str:
    """Correction appended to the system prompt for the single rewrite attempt."""
    shown = "\n".join(f"- {c[:220]}" for c in copied_claims[:8])
    return (
        "\n\n## REWRITE REQUIRED — YOUR LAST ANSWER COPIED THE SOURCE\n"
        "These claims reproduce the source wording almost word for word:\n"
        f"{shown}\n"
        "Rewrite the WHOLE answer in your own words: explain the idea, combine facts across sources, "
        "and change the sentence structure. Product and company names, technical terms and figures stay exactly as the evidence has them "
        "(they may repeat; they are not copying). Add no fact, figure, name, benefit or capability the evidence does not state, and drop none "
        "that it does: only the wording changes, never the meaning. Keep each citation on the claim that the cited chunk supports. "
        f"Do not reuse any run of {min_run} or more consecutive words of ordinary prose from the evidence."
    )
