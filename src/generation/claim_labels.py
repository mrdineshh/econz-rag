"""
src/generation/claim_labels.py

Every answer shows its bullets as "Challenge: ..", "Solution: ..", "Outcome: ..". The answer model
usually writes them that way; when it does not, the unlabelled claims are classified here with one small
call and the label is prefixed. Only a prefix is added: the claim text, its evidence level and its cited
chunk ids are never touched, so validation results stay valid.
"""
from __future__ import annotations

import json
import re
from typing import Any, List

LABELS = ("Challenge", "Solution", "Outcome")
# (the idea labels belong to "ideas from existing capabilities" answers: they must not be relabelled)
_HAS_LABEL = re.compile(r"^(Challenge|Solution|Outcome|Note|Goal|Need|Capability|Idea|Next step|To validate)\s*:", re.I)

_SYSTEM = (
    "You label sentences from a description of a business solution. For each numbered sentence answer "
    "with exactly one of: Challenge (the problem, pain or need), Solution (what is built or proposed, how "
    "it works, technologies), Outcome (the result, benefit or value), or Detail (anything else). "
    'Output ONLY JSON: {"labels": ["Challenge", "Solution", ...]} with one entry per sentence, in order.'
)


def _unlabelled(sections: List[Any]) -> List[Any]:
    return [c for s in sections for c in s.claims if not _HAS_LABEL.match((c.text or "").strip())]


def label_unlabelled_claims(sections: List[Any]) -> bool:
    """Prefix a label on claims that lack one. Returns True when anything was changed. Never raises."""
    todo = _unlabelled(sections)
    total = sum(len(s.claims) for s in sections)
    if not todo or total == 0 or len(todo) > 40:
        return False
    from src.config import cfg as _switch
    if not _switch.LLM_CLAIM_LABELS:           # switched off: leave the writer's wording as it is (no model call)
        return False
    try:
        from src.config import cfg
        from src.utils.gemini_client import get_gemini_client, thinking_kwargs

        numbered = "\n".join(f"{i + 1}. {c.text.strip()}" for i, c in enumerate(todo))
        resp = get_gemini_client().models.generate_content(
            model=cfg.UTILITY_MODEL,
            contents=numbered,
            config={
                "system_instruction": _SYSTEM,
                "response_mime_type": "application/json",
                "temperature": 0.0,
                "http_options": {"timeout": 20000},
                **thinking_kwargs(cfg.UTILITY_MODEL),
            },
        )
        labels = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", (resp.text or "").strip())).get("labels", [])
    except Exception as exc:
        print(f"[claim_labels] labelling skipped ({type(exc).__name__}: {exc})")
        return False
    changed = False
    for claim, label in zip(todo, labels):
        label = str(label).strip().capitalize()
        if label in LABELS:
            claim.text = f"{label}: {claim.text.strip()}"
            changed = True
    return changed
