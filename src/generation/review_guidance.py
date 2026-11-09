"""
src/generation/review_guidance.py

The system learns from the solutions team's reviews without any model training. When a question like a reviewed one
comes up:

  1. guidance: what the reviewers said is put in front of the model
       a correction ("wrong, and it should have said ...")   tells it what not to repeat
       a confirmation ("correct")                            shows the structure and detail that worked
  2. verify and revise: the finished answer is checked against each applicable correction, and an answer that does not
       follow one is rewritten once with that correction marked mandatory. (Guidance alone is not enough: the usual answer
       layout can crowd out a correction such as "finish with the recommended first step".)

Guidance never replaces the evidence: every fact must still come from, and be cited to, the library. All of it is a
bonus, so any problem here simply means no guidance, never a failed answer.
"""
from __future__ import annotations

from typing import Any, Dict, List

from src.config import cfg

MAX_GUIDANCE_CHARS = 2000
_QUESTION_CHARS = 150
_ANSWER_CHARS = 500
_NOTE_CHARS = 500


def applicable_lessons(query: str) -> List[Dict[str, Any]]:
    """The reviewed answers that apply to a new question (best match first), or [] when none do or it is switched off."""
    if not cfg.REVIEW_GUIDANCE:
        return []
    try:
        from src.storage.review_store import lessons_for
        return list(lessons_for(query))
    except Exception as exc:
        print(f"[review_guidance] no lessons ({type(exc).__name__}: {exc})")
        return []


def corrections_of(lessons: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The lessons that are corrections (an answer marked wrong, with what it should have said)."""
    return [l for l in lessons if l.get("verdict") == "wrong" and (l.get("note") or "").strip()]


def build_guidance(lessons: List[Dict[str, Any]]) -> str:
    """One line per lesson, worded for the model; '' when there are none."""
    lines = []
    for lesson in lessons:
        question = " ".join((lesson["question"] or "").split())[:_QUESTION_CHARS]
        if lesson["verdict"] == "wrong":
            note = " ".join(lesson["note"].split())[:_NOTE_CHARS]
            lines.append(
                f'- For a question like "{question}", an earlier answer was marked WRONG by the solutions team. '
                f"Correction: {note} Do not repeat that mistake."
            )
        else:
            answer = " ".join((lesson["answer"] or "").split())[:_ANSWER_CHARS]
            lines.append(
                f'- For a question like "{question}", the solutions team confirmed this answer as CORRECT '
                f"(a guide to the structure and level of detail only, never a source of facts): {answer}"
            )
    return "\n".join(lines)[:MAX_GUIDANCE_CHARS]


def guidance_for(query: str) -> str:
    """The guidance for a new question, or '' when there is none."""
    return build_guidance(applicable_lessons(query))


def mandatory_guidance(corrections: List[Dict[str, Any]], reasons: List[str]) -> str:
    """
    The guidance for a rewrite: the corrections a first attempt did not follow, marked mandatory and allowed to take
    precedence over the usual answer layout.
    """
    lines = ["MANDATORY. A first attempt did not follow the solutions team's correction(s) below. This time follow each one; "
             "it takes precedence over the usual answer layout (add it as its own bullet, labelled \"Next step:\" or with a "
             "fitting label, if the layout has no place for it):"]
    for correction, reason in zip(corrections, reasons):
        note = " ".join(correction["note"].split())[:_NOTE_CHARS]
        lines.append(f"- Correction: {note}" + (f" (What was missing: {reason})" if reason else ""))
    return "\n".join(lines)[:MAX_GUIDANCE_CHARS]
