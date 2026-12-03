"""
src/quality/answer_checks.py

Deterministic checks for an end-to-end answer, used by scripts/run_answer_eval.py and unit-tested
without any model or network. A case in eval/answer_gold.json says what a good answer to a question
looks like; check_answer() turns one real answer into a list of pass/fail results.

An "outcome" is the plain summary of one assistant turn:
    {"text": rendered answer (or the deliverable's text), "intent": str, "clarification": bool,
     "deliverables": [{"type": "EMAIL", "status": "PASS", "content": {...}}], "latency_ms": float}
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

# Openers and markers that make an answer read like a template, not a colleague.
CANNED = (
    "here's what the econz knowledge base has",
    "here is what the econz knowledge base has",
    "great question",
    "i'd be happy to help",
    "as an ai",
    "not verified against the knowledge base",
)
_CITATION_TAG = re.compile(r"\[(?:doc|chunk|src|fin|hc|mfg)[\w\-]*\]", re.I)
_USE_CASE_LABELS = ("challenge", "solution", "outcome")


def words(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def _has_term(text: str, term: str) -> bool:
    return term.lower() in (text or "").lower()


def _deliverable_text(outcome: Dict[str, Any]) -> str:
    parts: List[str] = []
    for d in outcome.get("deliverables") or []:
        parts.append(json.dumps(d.get("content") or {}, ensure_ascii=False))
    return " ".join(parts)


def _use_case_format(text: str) -> Tuple[bool, str]:
    """Every section is a headed Challenge / Solution / Outcome list, in that order."""
    parts = re.split(r"(?m)^###\s+", text)
    sections = parts[1:]                    # parts[0] is whatever comes before the first heading
    if not sections:
        return False, "no '### <use case>' headings"
    for sec in sections:
        order = [m.group(1).lower() for m in re.finditer(r"\*\*(Challenge|Solution|Outcome):\*\*", sec)]
        if "challenge" not in order or "solution" not in order or "outcome" not in order:
            continue                       # headings like "Also in the knowledge base" are not use cases
        if order != sorted(order, key=_USE_CASE_LABELS.index):
            return False, f"labels out of order: {order}"
        return True, ""
    return False, "no section has Challenge, Solution and Outcome"


def _headed_items(text: str) -> Tuple[bool, str]:
    """A list of use cases (natural style): each item has its own '### <name>' heading and a description under it. No fixed labels are required."""
    sections = re.split(r"(?m)^###\s+", text)[1:]
    if not sections:
        return False, "no '### <use case>' headings"
    for sec in sections:
        heading, _, body = sec.partition("\n")
        if words(heading) == 0 or words(body) < 5:
            return False, f"an item has no description: {heading.strip()[:50]!r}"
    return True, ""


def check_answer(case: Dict[str, Any], outcome: Dict[str, Any]) -> List[Tuple[str, bool, str]]:
    """Return [(check name, passed, detail)] for one case."""
    expect = case.get("expect", {})
    text = outcome.get("text") or ""
    full = f"{text} {_deliverable_text(outcome)}"
    results: List[Tuple[str, bool, str]] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, bool(ok), "" if ok else detail))

    fmt = expect.get("format", "any")
    deliverables = outcome.get("deliverables") or []

    if fmt == "clarify":
        add("asks a clarifying question", outcome.get("clarification"), "answered instead of asking")
    elif fmt.startswith("deliverable:"):
        want = fmt.split(":", 1)[1].upper()
        got = [d for d in deliverables if str(d.get("type", "")).upper() == want and d.get("status") == "PASS"]
        add(f"produces a valid {want}", got, f"got {[(d.get('type'), d.get('status')) for d in deliverables] or 'none'}")
    elif fmt == "chat":
        add("is a conversational reply", outcome.get("intent") == "CHAT", f"intent={outcome.get('intent')}")
    elif fmt == "use_case_list":
        from src.config import cfg
        if cfg.ANSWER_STYLE == "legacy":
            ok, why = _use_case_format(text)
            add("use cases as Challenge / Solution / Outcome", ok, why)
        else:
            ok, why = _headed_items(text)
            add("use cases as headed items, each described", ok, why)
    elif fmt == "prose":
        add("reads as prose (no headings)", "###" not in text, "has headings")
        add("at least two sentences", len(re.findall(r"[.!?](?:\s|$)", text)) >= 2, "too short")
    elif fmt == "bullets":
        add("uses a list", bool(re.search(r"(?m)^\s*[-*]\s+", text)), "no list items")

    if fmt not in ("clarify",) and not fmt.startswith("deliverable:"):
        add("not empty", words(text) >= 5, "empty answer")

    for i, group in enumerate(expect.get("any_of", [])):
        terms = group if isinstance(group, list) else [group]
        add(f"mentions one of {terms}", any(_has_term(full, t) for t in terms), "none present")
    for term in expect.get("all_of", []):
        add(f"mentions '{term}'", _has_term(full, term), "missing")
    for term in expect.get("none_of", []):
        add(f"does not mention '{term}'", not _has_term(full, term), "present")

    if "max_words" in expect:
        add(f"at most {expect['max_words']} words", words(text) <= expect["max_words"], f"{words(text)} words")
    if "min_words" in expect:
        add(f"at least {expect['min_words']} words", words(text) >= expect["min_words"], f"{words(text)} words")

    if expect.get("slides_include"):
        slides = [s.get("slide_type") for d in deliverables for s in (d.get("content") or {}).get("slides", [])]
        for t in expect["slides_include"]:
            add(f"deck has a '{t}' slide", t in slides, f"slides={slides}")
    for t in expect.get("slides_exclude", []):
        slides = [s.get("slide_type") for d in deliverables for s in (d.get("content") or {}).get("slides", [])]
        add(f"deck has no '{t}' slide", t not in slides, "present")

    # Hygiene that applies to every answer.
    if not fmt.startswith("deliverable:") and fmt != "clarify":
        low = text.lower()
        add("no template opener", not any(c in low for c in CANNED), "canned phrase found")
    add("no raw citation tags", not _CITATION_TAG.search(full), "citation tag leaked")
    return results


def score(results: List[Tuple[str, bool, str]]) -> float:
    return sum(1 for _, ok, _ in results if ok) / len(results) if results else 0.0
