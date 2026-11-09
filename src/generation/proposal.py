"""
src/generation/proposal.py

A deliverable (deck, document, email ...) built on a generated answer, a set of ideas or the user's own file is a
PROPOSAL, not a delivered Econz offering. It must say so, and must not add specifics the evidence does not hold.
"""
from __future__ import annotations

from typing import Any

PROPOSAL_BANNER = (
    "This is a proposal concept built from existing capabilities (or your own material), not a delivered Econz "
    "solution. Validate it with the solutions team before presenting it to a client."
)

PROPOSAL_DELIVERABLE_RULES = (
    "IMPORTANT - THIS IS A PROPOSAL CONCEPT, NOT A DELIVERED OFFERING. Use ONLY what the evidence says. Do not invent "
    "customers, job titles or decision makers, figures, percentages, outcomes, delivery phases, tools, systems or "
    "timelines that the evidence does not state; where the evidence is silent, describe the step as something to be "
    "confirmed (for example 'to be confirmed with the customer'). Present it as a proposal to be validated, never as "
    "work Econz has already delivered."
)

_TITLE_TAG = "Proposal concept - "


def mark_as_proposal(deliverable: Any) -> None:
    """Put the proposal marker inside the file itself (a deck is shared on its own, without the chat around it)."""
    content = getattr(deliverable, "content", None)
    if not isinstance(content, dict):
        return
    try:
        for slide in content.get("slides") or []:
            if isinstance(slide, dict) and slide.get("slide_type") == "title_slide":
                subtitle = str(slide.get("subtitle") or "").strip()
                if not subtitle.lower().startswith(_TITLE_TAG.lower()):
                    slide["subtitle"] = _TITLE_TAG + subtitle if subtitle else _TITLE_TAG + "to be validated"
                return
    except Exception as exc:        # a marker problem must never lose the deliverable
        print(f"[proposal] could not mark the deliverable ({type(exc).__name__}: {exc})")
