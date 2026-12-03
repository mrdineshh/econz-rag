"""
src/generation/answer_plan.py

What shape the answer should take, decided from what the question MEANS.

The understanding step has already read the message: the kind of answer wanted (a direct answer, a list, a comparison, steps...), the
intent, the separate parts, and whether it asks for something to be written. This turns that reading into an AnswerPlan that the prompt builder
follows. It does not look for words: "what does the healthcare one pager cover" and "write me a one pager" contain the same words and are
different requests, and only the reading of the whole message can tell them apart.

The formats (their instructions, how technical an answer may be) are in answer_formats.json, edited without touching code. With ANSWER_STYLE
natural (the default) they describe what each kind of answer needs and set no length limits and no required labels; the legacy set (with the
Challenge / Solution / Outcome layout for use-case detail) is used when ANSWER_STYLE is legacy. If the plan cannot be made the old layout is used: a plan only ever adds shape.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

_DEFAULT_PATH = Path(__file__).resolve().parent / "answer_formats.json"
_lock = threading.Lock()
_cache: Dict[str, Any] = {}


def _path() -> Path:
    return Path(os.environ.get("ANSWER_FORMATS_PATH") or _DEFAULT_PATH)


def formats() -> Dict[str, Any]:
    """The formats file, read again when it changes. A broken file is an error: guessing the shapes of answers would be worse."""
    path = _path()
    try:
        stamp = (str(path), path.stat().st_mtime_ns)
    except OSError as exc:
        raise RuntimeError(f"answer formats could not be read from {path}: {exc}") from exc
    with _lock:
        if _cache.get("stamp") != stamp:
            try:
                _cache.update(stamp=stamp, data=json.loads(path.read_text(encoding="utf-8-sig")))
            except ValueError as exc:
                raise RuntimeError(f"answer formats could not be read from {path}: {exc}") from exc
        return _cache["data"]


@dataclass
class AnswerPlan:
    key: str                                   # the format used (a key of answer_formats.json "formats")
    label: str                                 # what the answer is, in words
    instruction: str = ""                      # the shape to follow (empty when the long-standing layout applies)
    labels: bool = False                       # whether the Challenge / Solution / Outcome layout applies
    technical: bool = False                    # whether a technical answer is wanted (the plain-language rewrite is then not applied)
    keep_template: bool = False                # the prompt builder's own layout (list of use cases, one use case) stays in charge
    follow_up: bool = True
    max_claims: int = 0                        # most bullets per section (0 = no limit from the plan)
    parts: List[str] = field(default_factory=list)
    common_rules: str = ""
    source: str = ""                           # why this format: "rule", "answer_type", "intent" or "default"

    def as_dict(self) -> Dict[str, Any]:
        return {"key": self.key, "source": self.source, "labels": self.labels, "technical": self.technical,
                "keep_template": self.keep_template, "parts": self.parts, "max_claims": self.max_claims}


def _matches(when: Dict[str, Any], answer_type: str, intent: str, parts: int) -> bool:
    for key, want in when.items():
        if key == "answer_type" and answer_type != want:
            return False
        if key == "intent" and intent != want:
            return False
        if key == "parts_at_least" and parts < int(want):
            return False
    return True


def choose_format(answer_type: str, intent: str, parts: int, data: Optional[Dict[str, Any]] = None) -> tuple:
    """(format key, why) for what the understanding step read. Rules first (the combinations that need one), then the answer type, then the intent."""
    data = data or formats()
    answer_type, intent = (answer_type or "").strip().lower(), (intent or "").strip().lower()
    for rule in data.get("rules", []):
        if _matches(rule.get("when", {}), answer_type, intent, parts):
            return rule["use"], "rule"
    if answer_type in data.get("answer_type_to_format", {}):
        return data["answer_type_to_format"][answer_type], "answer_type"
    if intent in data.get("intent_to_format", {}):
        return data["intent_to_format"][intent], "intent"
    return data.get("default_format", "options"), "default"


def plan_answer(understanding: Any = None, need: Any = None, answer_type: str = "", intent: str = "", parts: Optional[List[str]] = None,
                max_sections: Optional[int] = None) -> Optional[AnswerPlan]:
    """
    The plan for this question, or None when it cannot be made (the caller then uses the long-standing layout).
    `understanding` is the understanding step's result (its answer_type and intent are used); `parts` the separate things asked.
    """
    try:
        from src.config import cfg
        data = formats()
        answer_type = answer_type or getattr(understanding, "answer_type", "") or ""
        intent = intent or getattr(understanding, "intent", "") or ""
        # Parts are the separate things ASKED. The capabilities one wanted solution needs are one question, not several.
        parts = list(parts if parts is not None else (getattr(need, "asks", None) or []))
        parts = parts if len(parts) >= 2 else []
        key, why = choose_format(answer_type, intent, len(parts), data)
        natural = cfg.ANSWER_STYLE != "legacy" and "natural_formats" in data
        table = data["natural_formats" if natural else "formats"]
        spec = table.get(key) or table[data.get("default_format", "options")]
        limit = int(spec.get("max_claims_per_section") or 0)
        sections = max_sections or cfg.ANSWER_MAX_SECTIONS
        instruction = (spec.get("instruction") or "").format(
            max_claims=limit or cfg.ANSWER_MAX_OTHER, max_sections=sections, parts="; ".join(parts) if parts else "the parts of the question")
        return AnswerPlan(key=key, label=spec.get("label", key), instruction=instruction, labels=bool(spec.get("labels")),
                          technical=bool(spec.get("technical")), keep_template=bool(spec.get("keep_template")),
                          follow_up=bool(spec.get("follow_up", True)), max_claims=limit, parts=parts,
                          common_rules=data.get("natural_common_rules" if natural else "common_rules", ""), source=why)
    except Exception as exc:
        print(f"[answer_plan] no plan ({type(exc).__name__}: {str(exc)[:120]}); the standard layout is used")
        return None


def coverage_notes(selection: Optional[Dict[str, Any]], degraded: Optional[List[str]] = None) -> List[str]:
    """What the writer is told about how well the library covers the question, from the relevance selection (no model call)."""
    notes: List[str] = []
    selection = selection or {}
    if selection.get("insufficient"):
        notes.append("The library holds little that is directly relevant to this question. Say what it does hold that is closest, and state "
                     "clearly what is missing. Do not fill the gap.")
    uncovered = selection.get("uncovered_parts") or []
    if uncovered:
        notes.append("No relevant evidence was found for: " + "; ".join(uncovered) + ". Say so plainly for each; do not answer them from general knowledge.")
    for item in degraded or []:
        notes.append(item)
    return notes
