"""
src/generation/render_markdown.py

Chat-style markdown for a validated grounded answer (no network, no server imports).
"""
from __future__ import annotations

import re

_LEAD_LABEL_RE = re.compile(r"^([A-Z][A-Za-z/&' -]{1,28}):(?=\s)")

# A use case is always described the same way, in this order.
_USE_CASE_LABELS = ("challenge", "solution", "outcome")
_LABEL_ALIASES = {"problem": "challenge", "challenges": "challenge", "solutions": "solution",
                  "outcomes": "outcome", "impact": "outcome", "result": "outcome", "results": "outcome"}


def _use_case_label(text: str) -> str:
    m = _LEAD_LABEL_RE.match(text.strip())
    if not m:
        return ""
    label = m.group(1).strip().lower()
    label = _LABEL_ALIASES.get(label, label)
    return label if label in _USE_CASE_LABELS else ""


_ORDER = {"challenge": 0, "solution": 1, "how it works": 2, "what it takes": 3, "outcome": 4, "in practice": 5}


def _label_rank(text: str) -> int:
    m = _LEAD_LABEL_RE.match(text)
    return _ORDER.get(m.group(1).strip().lower(), 3) if m else 3


_PACKED_LABEL_RE = re.compile(r"(?<=[.!?])\s+(?=(?:How it works|What it takes|In practice):\s)")


_DOUBLE_LABEL_RE = re.compile(r"^(?:Challenge|Solution|Outcome):\s+(?=(?:How it works|What it takes|In practice):\s)")


def _split_packed(text: str):
    """
    A model sometimes packs 'How it works: ... What it takes: ...' into one claim, or writes
    'Solution: How it works: ...'. Show each part as its own bullet under its own label.
    """
    text = _DOUBLE_LABEL_RE.sub("", text)
    return [_DOUBLE_LABEL_RE.sub("", p.strip()) for p in _PACKED_LABEL_RE.split(text) if p.strip()]


def render_sections_markdown(grounded) -> str:
    """
    Every answer is shown in one layout: a bold heading per section (the use case or topic) over
    bullet points, with Challenge, Solution (then How it works, What it takes), Outcome (then In
    practice) in that order.

    The text itself carries no markers. What a reader needs to know is said once, in words:
      * a generated use case opens with its own notice (see generated_use_case_notice);
      * an answer that explains beyond its documents ends with one short note;
      * statements the validator could not tie to a document are left out when the answer has
        supported content (and shown plainly when nothing else is left, e.g. an explanation of what
        is missing).
    """
    from src.config import cfg

    generated = is_generated_use_case(grounded)
    sections = [s for s in grounded.sections if s.claims]
    all_levels = [getattr(c.level, "value", c.level) for s in sections for c in s.claims]
    drop_unsupported = (not generated) and any(l != "UNSUPPORTED" for l in all_levels)
    shows_reasoning = False

    blocks = []
    for sec in sections:
        expanded = []   # (text, level)
        for cl in sec.claims:
            level = getattr(cl.level, "value", cl.level)
            if level == "UNSUPPORTED" and drop_unsupported:
                continue
            parts = _split_packed(cl.text.strip())
            for part in (parts or [cl.text.strip()]):
                part_level = "FACT" if (level == "DERIVED" and len(parts) > 1 and not part.startswith("In practice")) else level
                expanded.append((part, part_level))
        if not expanded:
            continue
        ordered = sorted(enumerate(expanded), key=lambda ic: (_label_rank(ic[1][0]), ic[0]))
        merged: list = []          # [label_or_None, [texts], shown_label]
        for _, (text, level) in ordered:
            m = _LEAD_LABEL_RE.match(text)
            label = m.group(1).strip().lower() if m else None
            body_text = _LEAD_LABEL_RE.sub("", text, count=1).strip() if m else text
            shows_reasoning = shows_reasoning or level == "DERIVED"
            if label and merged and merged[-1][0] == label:
                merged[-1][1].append(body_text)
            else:
                merged.append([label, [body_text], m.group(1) if m else ""])
        lines = []
        for label, texts, shown in merged:
            joined = " ".join(texts)
            lines.append(f"- **{shown}:** {joined}" if label else f"- {joined}")
        body = "\n".join(lines)
        blocks.append(f"### {sec.label}\n{body}" if sec.label else body)
    if blocks and shows_reasoning and not generated:
        blocks.append(f"*{cfg.EXPLANATORY_NOTE}*")
    follow_up = (getattr(grounded, "follow_up", "") or "").strip()
    if follow_up and blocks:
        blocks.append(follow_up)
    return "\n\n".join(blocks).strip()


# An answer is a GENERATED use case when the system composed it rather than found it: the planner chose a
# synthesis / capability-combination intent, or most of its claims are reasoned (DERIVED) instead of stated.
_GENERATED_INTENTS = {"CROSS_DOMAIN_SYNTHESIS", "CAPABILITY_COMBINATION", "CAPABILITY_IDEAS"}


def is_generated_use_case(grounded) -> bool:
    if getattr(grounded, "out_of_scope", False) or getattr(grounded, "intent", "") == "CHAT":
        return False
    # A rework ("tell me more", "make it shorter") keeps the status of the answer it reworks. Elaborating a
    # use case from the library is mostly explanation, so judging it by its share of reasoned points would turn
    # every "more details" into a "generated use case".
    inherited = getattr(grounded, "generated", None)
    if inherited is not None:
        return bool(inherited)
    if getattr(grounded, "intent", "") in _GENERATED_INTENTS:
        return True
    # Found or composed is judged by how well the claims are backed by the library text they cite (measured when the answer was written, see
    # src/generation/library_support.py), NOT by the model's own DERIVED labels: those move from run to run, and the same real list of library
    # use cases was refused as "composed" in about 3 runs in 10 because of them.
    support = getattr(grounded, "library_support", None)
    if support is not None:
        from src.config import cfg
        return support < cfg.LIBRARY_SUPPORT_MIN
    # An answer with no measurement (stored before it existed) falls back to the old rule.
    levels = [getattr(c.level, "value", c.level) for s in (grounded.sections or []) for c in s.claims]
    return bool(levels) and levels.count("DERIVED") / len(levels) >= 0.5


def _related_block(related) -> str:
    """The existing library cases an idea was related to, each with its industry and the job it would do for the new need."""
    lines = []
    for r in related or []:
        title, industry, job = (r.get("title") or "").strip(), (r.get("industry") or "").strip(), (r.get("job") or "").strip()
        if not title:
            continue                                  # the document a case comes from is never shown
        lines.append(f"> - **{title}**" + (f" ({industry})" if industry else "") + (f": {job}" if job else ""))
    return ("> **Related existing use cases:**\n" + "\n".join(lines)) if lines else ""


def generated_use_case_notice(grounded, evidence_items, cited_chunk_ids, label: str, notice: str) -> str:
    """
    The quoted notice for the top of a generated answer: what it is, what it was built from or related to, and the tag that it is
    not in the library (so the reader knows to contact the administrator to have it added).
    """
    from src.config import cfg

    tag = (cfg.NOT_IN_LIBRARY_TAG or "").strip()
    tag_block = f"\n>\n> {tag}" if tag else ""

    if getattr(grounded, "intent", "") == "CAPABILITY_IDEAS":
        from src.generation.capability_ideas import related_from_evidence
        # the ideas rest on existing cases: name them (with the job each does for the new need, when the judge said it). Never the
        # document they come from.
        related = _related_block(getattr(grounded, "related_cases", None) or related_from_evidence(evidence_items, cited_chunk_ids))
        if related:
            return f"> **{label}.** {notice}\n>\n{related}{tag_block}"
        return f"> **{label}.** {notice}{tag_block}"

    names, attached = [], []
    for item in evidence_items:
        if item.chunk_id in cited_chunk_ids:
            if getattr(item, "doc_type", "") == "user-attachment":
                title = (item.document_title or "").strip()
                if title and title not in attached:
                    attached.append(title)
                continue
            name = (item.section_heading_original or item.section or "").strip() or (item.document_title or "").strip()
            if name and name not in names:
                names.append(name)
    if attached:
        notice = cfg.ATTACHMENT_USE_CASE_NOTICE
    built_from = f" Built from: {'; '.join(names[:4])}." if names else ""
    from_files = f" Based on your attachment{'s' if len(attached) > 1 else ''}: {'; '.join(attached[:5])}." if attached else ""
    return f"> **{label}.** {notice}{from_files}{built_from}{tag_block}"
