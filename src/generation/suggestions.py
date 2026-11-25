"""
src/generation/suggestions.py

Context-aware "what next?" suggestions shown under an answer.

Deterministic and instant (no model call): built from what the turn actually produced — the topic,
the sections of the answer, the industries in the knowledge base, the deliverables already created.
Every prompt is self-contained (it names its topic), so it still works if the user edits it or sends
it later.

Replaces a fixed set of three buttons that never reflected the conversation.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

MAX_SUGGESTIONS = 4

# Section headings that say nothing about the content, so they make poor "go deeper" targets.
_GENERIC_LABELS = {
    "response", "overview", "summary", "deliverable", "limitation notice", "key capabilities",
    "also in the knowledge base", "introduction", "conclusion", "next steps",
    "what this is", "industry alignment", "about this document", "about the document",
}

# Next steps for an answer about a customer's own file: they act on that file, never on library topics or industries.
_MATERIAL_OFFERS = [
    ("EMAIL", "Draft an outreach email", "mail", "Draft a tailored outreach email based on this material"),
    ("PRESENTATION", "Create a presentation", "deck", "Create a presentation from this material"),
    ("PITCH", "Prepare a sales pitch", "mic", "Prepare a sales pitch for this material"),
]

# Order in which industries are offered; only those that exist in the knowledge base are used.
_PREFERRED_INDUSTRIES = [
    "Manufacturing", "Healthcare", "BFSI", "Retail & E-commerce",
    "Pharmaceuticals & Life Sciences", "IT/ITES", "NBFC", "Digital Native",
]

_DELIVERABLE_OFFERS = [
    # (type, label, prompt template). {topic} is filled in.
    ("PITCH", "Prepare a sales pitch", "Prepare a sales pitch for {topic}"),
    ("PRESENTATION", "Create a presentation", "Create a presentation on {topic}"),
    ("EMAIL", "Draft an outreach email", "Draft a tailored outreach email about {topic}"),
    ("DOCUMENT", "Write a solution document", "Create a document on {topic}"),
]


_OFFER_ICONS = {"PITCH": "mic", "PRESENTATION": "deck", "EMAIL": "mail", "DOCUMENT": "file"}


def kb_industries() -> List[str]:
    """Industries known to the knowledge base, in the preferred display order."""
    try:
        from src.retrieval.qdrant_retriever import INDUSTRY_SYNONYMS
        known = set(INDUSTRY_SYNONYMS)
    except Exception:
        known = set(_PREFERRED_INDUSTRIES)
    return [i for i in _PREFERRED_INDUSTRIES if i in known]


def _short(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# "give me the use cases on X" / "what is X" -> X. A raw user sentence must never be pasted into a
# suggestion ("Prepare a sales pitch for give me the use cases on ...").
_LEAD_IN = re.compile(
    r"^\s*(please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(give|show|tell|list|explain|describe|share|provide|what|which|how|why|who)\b"
    r"[^,.?!]*?\b(about|on|for|of|in|is|are|does|do|to)\b\s+(the\s+)?",
    re.I,
)


def _topic_phrase(topic: str, industries: List[str]) -> str:
    """A short noun phrase to put inside a prompt: "Manufacturing use cases", "Econz's capabilities"."""
    if industries:
        return f"{industries[0]} use cases"
    topic = (topic or "").strip().rstrip("?.!")
    if topic.lower().startswith("econz company overview"):
        return "Econz's capabilities"
    cleaned = _LEAD_IN.sub("", topic, count=1).strip()
    if len(cleaned) >= 4:
        return _short(cleaned, 70)
    return _short(topic, 70) if topic and not _LEAD_IN.match(topic) else "this topic"


def _industry_chips(industries: Iterable[str], limit: int) -> List[Dict[str, str]]:
    return [
        {"label": f"{ind} use cases", "icon": "search", "prompt": f"Show me the use cases for {ind}"}
        for ind in list(industries)[:limit]
    ]


def build_suggestions(
    kind: str,
    topic: str = "",
    section_labels: Optional[Iterable[str]] = None,
    target_industries: Optional[Iterable[str]] = None,
    evidence_industries: Optional[Iterable[str]] = None,
    generated_types: Optional[Iterable[str]] = None,
    history_types: Optional[Iterable[str]] = None,
    has_material: bool = False,
) -> List[Dict[str, str]]:
    """
    kind:
      "chat"         greeting / small talk       -> good starting points
      "dead_end"     nothing relevant was found  -> the industries that do have content
      "deliverable"  a deliverable was produced  -> the OTHER deliverables for the same topic
      "answer"       a knowledge-base answer     -> go deeper + turn it into something usable

    Suggestions are PROGRESSIVE: `history_types` is everything already produced anywhere in this
    conversation, and only the next steps not yet taken are offered (pitch -> presentation -> email ->
    document), so the same chip never comes back and each step moves the conversation forward.
    """
    available = kb_industries()
    targets = [t for t in (target_industries or []) if t]
    generated = {g.upper() for g in (generated_types or [])} | {g.upper() for g in (history_types or [])}
    offers = [
        o for o in _DELIVERABLE_OFFERS
        if o[0] not in generated and not (o[0] == "PRESENTATION" and "ONE_PAGER" in generated)
    ]
    phrase = _topic_phrase(topic, targets)
    chips: List[Dict[str, str]] = []

    if kind == "chat":
        chips.append({"label": "What does Econz do?", "icon": "building", "prompt": "What does Econz do?"})
        chips += _industry_chips(available, 3)

    elif kind == "dead_end":
        chips.append({"label": "What does Econz do?", "icon": "building", "prompt": "What does Econz do?"})
        chips += _industry_chips(available, 3)

    elif kind == "deliverable":
        for dtype, label, template in offers[:3]:
            chips.append({"label": label, "icon": _OFFER_ICONS.get(dtype, "file"), "prompt": template.format(topic=phrase)})
        chips.append({"label": "Explore another industry", "icon": "search", "prompt": "What other industries does Econz have use cases for?"})

    elif has_material:  # an answer about the user's own file: what to make from it, nothing about the library's topics or industries
        for dtype, label, icon, prompt in _MATERIAL_OFFERS:
            if dtype not in generated:
                chips.append({"label": label, "icon": icon, "prompt": prompt})

    else:  # "answer"
        seen = set()
        for label in section_labels or []:
            key = (label or "").strip().lower()
            if not key or key in _GENERIC_LABELS or key in seen:
                continue
            seen.add(key)
            where = f" in {targets[0]}" if targets else ""
            chips.append({"label": f"More on {_short(label, 34)}", "icon": "search", "prompt": f"Tell me more about {_short(label, 80)}{where}"})
            if len(chips) >= 2:
                break

        # Company-wide answers: offer the industries that appear in the sources.
        if not targets:
            ev = [i for i in dict.fromkeys(evidence_industries or []) if i in available]
            chips += _industry_chips(ev or available, max(1, 2 - len(chips)))
        else:
            others = [i for i in available if i not in targets]
            if others and len(chips) < 3:
                chips.append({
                    "label": f"Compare with {others[0]}",
                    "icon": "scale",
                    "prompt": f"Compare {targets[0]} and {others[0]} use cases",
                })

        for dtype, label, template in offers[:2]:       # only the next step(s), not every option every time
            chips.append({"label": label, "icon": _OFFER_ICONS.get(dtype, "file"), "prompt": template.format(topic=phrase)})

    # de-duplicate by prompt, keep order, cap
    out, prompts = [], set()
    for chip in chips:
        if chip["prompt"] not in prompts:
            prompts.add(chip["prompt"])
            out.append(chip)
    return out[:MAX_SUGGESTIONS]


def dead_end_message(base_text: str = "") -> str:
    """Helpful text for a question the knowledge base cannot answer (instead of a bare refusal)."""
    industries = kb_industries()
    shown = ", ".join(industries[:6])
    lead = (base_text or "I couldn't find anything about that in the Econz knowledge base.").strip()
    return (
        f"{lead}\n\n"
        f"Here's what I can help with: company capabilities, and use cases for {shown}. "
        "Try one of the suggestions below, or rephrase your question with an industry or a specific use case."
    )
