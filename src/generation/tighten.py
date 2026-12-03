"""
src/generation/tighten.py

Keeps a smart-retrieval answer short: no line that repeats another, and only a few sentences under each label (the
screen joins the sentences of one label into one block, so eight "Solution" sentences read as a wall of text).

Only whole claims are removed. No wording, evidence level or citation is changed, so what remains is exactly what was
validated. No model call.

Two functions. `tighten_sections` (the legacy style) also caps the sentences kept under each label. `dedupe_sections` (the natural style) removes
repetition only: a statement is dropped when it is a repeat of an earlier one AND adds no figure or name AND cites nothing the earlier one does not.
A parallel statement backed by another document is evidence, not repetition, and stays; and the cap on sentences and sections does not exist.
"""
from __future__ import annotations

import re
from typing import Any, List

# (the most sentences kept under each label, when a line counts as a repeat, and the filler words are settings and language data:
#  ANSWER_MAX_CHALLENGE / SOLUTION / OUTCOME / OTHER, ANSWER_REPEAT_SHARE, ANSWER_MIN_WORDS_TO_COMPARE, answer_filler_words)
from src.config import cfg
from src.utils import language_data

_LABEL = re.compile(r"^\s*([A-Z][A-Za-z ]{1,28}):\s+")
_SMALL = language_data.words("answer_filler_words")


def _split(text: str) -> tuple:
    found = _LABEL.match(text or "")
    return (found.group(1).strip().lower(), text[found.end():]) if found else ("", text or "")


def _stem(word: str) -> str:
    for ending in ("ing", "ed", "es", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word[:-len(ending)]
    return word


def _words(text: str) -> set:
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _SMALL and len(w) > 1}


def _repeats(words: set, kept: List[set]) -> bool:
    if len(words) < cfg.ANSWER_MIN_WORDS_TO_COMPARE:
        return any(words == other for other in kept)
    return any(len(words & other) / min(len(words), len(other)) >= cfg.ANSWER_REPEAT_SHARE
               for other in kept if len(other) >= cfg.ANSWER_MIN_WORDS_TO_COMPARE)


def _limit(label: str, other_limit: "int | None" = None) -> int:
    """The most sentences kept under this label. `other_limit` is the cap for a section without the three labels (an answer plan's own)."""
    if not label and other_limit:
        return other_limit
    return {"challenge": cfg.ANSWER_MAX_CHALLENGE, "solution": cfg.ANSWER_MAX_SOLUTION, "outcome": cfg.ANSWER_MAX_OUTCOME}.get(label, other_limit or cfg.ANSWER_MAX_OTHER)


def tighten_sections(sections: List[Any], other_limit: "int | None" = None) -> int:
    """Removes repeated and surplus claims from `sections` (in place). Returns how many were removed."""
    kept_words: List[set] = []
    removed = 0
    for section in sections:
        used: dict = {}
        kept = []
        for claim in section.claims:
            label, body = _split(claim.text)
            words = _words(body)
            if used.get(label, 0) >= _limit(label, other_limit) or (words and _repeats(words, kept_words)):
                removed += 1
                continue
            used[label] = used.get(label, 0) + 1
            kept_words.append(words)
            kept.append(claim)
        section.claims = kept
    sections[:] = [s for s in sections if s.claims]
    return removed


def _specifics(text: str) -> set:
    """The figures and names a statement uses (see claim_verifier.specifics): a repeat may not carry one the earlier statement lacks."""
    from src.generation import claim_verifier
    found = claim_verifier.specifics(text)
    return {f"{core}{suffix}" for core, suffix in found.numbers} | {n.lower() for n in found.names} | {a.lower() for a in found.acronyms}


def _is_repeat_of(words: set, specifics: set, ids: set, earlier: tuple) -> bool:
    other_words, other_specifics, other_ids = earlier
    if not words or not ids <= other_ids or not specifics <= other_specifics:
        return False                                  # it cites something else, or names something new: it is not a repeat
    if len(words) < cfg.ANSWER_MIN_WORDS_TO_COMPARE:
        return words == other_words
    return len(words - other_words) / len(words) <= 1.0 - cfg.ANSWER_DUPLICATE_SHARE


def dedupe_sections(sections: List[Any]) -> int:
    """
    Remove statements that only repeat an earlier one (in place), keeping everything that adds something: a new fact, figure, name or caveat, or
    support from another document. Returns how many were removed. Citations are never lost: a removed statement's sources were already cited by
    the one that stays.
    """
    kept: List[tuple] = []
    removed = 0
    for section in sections:
        survivors = []
        for claim in section.claims:
            _, body = _split(claim.text)
            words, specifics, ids = _words(body), _specifics(body), set(getattr(claim, "chunk_ids", None) or [])
            if any(_is_repeat_of(words, specifics, ids, earlier) for earlier in kept):
                removed += 1
                continue
            kept.append((words, specifics, ids))
            survivors.append(claim)
        section.claims = survivors
    sections[:] = [s for s in sections if s.claims]
    return removed
