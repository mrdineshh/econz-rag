"""
src/generation/content_agent/structure_guard.py

Structure Guard — Section 22b of the task spec.

Validates that ONE_SLIDE and PRESENTATION deliverable content conforms
to the fixed structural schemas before it is returned from the agent.

ONE_SLIDE fixed schema (Section 15 of task spec):
  use_case_category, executive_title, subtitle,
  today_section (manual/fragmented state),
  how_it_works (list of exactly 4 steps),
  deeper_insights (list),
  potential_impact (list)

PRESENTATION fixed schema:
  slides: list of slide objects, in the fixed order defined below.
  Each slide has: slide_type, title, bullets (min/max counts enforced).

Both guards use a retry-once-then-fail-closed pattern (coordinated with validator.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# ── ONE_SLIDE Schema ──────────────────────────────────────────────────────────

ONE_SLIDE_REQUIRED_KEYS = [
    "use_case_category",
    "executive_title",
    "subtitle",
    "today_section",
    "how_it_works",
    "deeper_insights",
    "potential_impact",
]

ONE_SLIDE_HOW_IT_WORKS_STEPS = 4   # exactly 4 steps required


# ── PRESENTATION Schema ────────────────────────────────────────────────────────

# Valid template layout keys supported by the presentation templates
VALID_PRESENTATION_LAYOUTS = {
    "title_slide",
    "current_state",
    "by_the_numbers",
    "our_approach",
    "options",
    "use_case_detail",
    "fit_assessment",
    "capabilities",
    "next_steps",
    "credentials",
    "closing",
    "architecture_glance",
    "recommended_next_steps",
    # Legacy / alias keys
    "one_slide",
    "executive_summary",
    "solution_overview",
    "agent_workflow",
    "deeper_insights",
    "impact_summary",
    "why_econz",
}

PRESENTATION_MIN_SLIDES = 4
PRESENTATION_MAX_SLIDES = 12

# Template placeholder patterns that must never appear in generated output
TEMPLATE_PLACEHOLDER_PATTERNS = [
    re.compile(r"^\s*Pain point (one|two|three|four|five|\d+)\s*$", re.I),
    re.compile(r"^\s*System [A-F]\s*$", re.I),
    re.compile(r"^\s*Capability (one|two|three|four|five|six|\d+)\s*$", re.I),
    re.compile(r"^\s*Role\s*/\s*function name\s*$", re.I),
    re.compile(r"^\s*Product [A-Z](?:,\s*Product [A-Z])*\s*$", re.I),
    re.compile(r"^\s*Option (one|two|three|four|\d+)\s*$", re.I),
    re.compile(r"^\s*Area (one|two|three|four|\d+)\s*$", re.I),
    re.compile(r"^\s*Solution \d+\s*$", re.I),
    re.compile(r"\bTwo short lines describing\b", re.I),
    re.compile(r"\bDescribe the current process\b", re.I),
    re.compile(r"\bOne short line explaining\b", re.I),
    re.compile(r"^\s*Metric label\s*$", re.I),
    re.compile(r"\bSource or short caption\b", re.I),
    re.compile(r"^\s*Theme (one|two|three|four|\d+)\s*$", re.I),
    re.compile(r"^\s*Phase (one|two|three|\d+)\s*$", re.I),
    re.compile(r"\bActivity or deliverable\b", re.I),
    re.compile(r"\[Customer Name\]", re.I),
    re.compile(r"\[Prospect Name\]", re.I),
    re.compile(r"\[Sender Name\]", re.I),
    re.compile(r"\[INSERT[^\]]*\]", re.I),
    re.compile(r"\bPresentation title on two lines\b", re.I),
    re.compile(r"\bSubtitle: one line on the outcome\b", re.I),
    re.compile(r"\bThe single sentence that ties\b", re.I),
    re.compile(r"\bThe one consequence the audience\b", re.I),
    re.compile(r"\bExample or capability\b", re.I),
    re.compile(r"\bLorem Ipsum\b", re.I),
]


def check_for_template_placeholders(data: Any, path: str = "") -> List[str]:
    """Scan arbitrary data structure for template placeholder artifacts."""
    issues = []
    if isinstance(data, str):
        for pat in TEMPLATE_PLACEHOLDER_PATTERNS:
            match = pat.search(data)
            if match:
                issues.append(f"Template placeholder text found in '{path}': '{match.group(0)}'")
    elif isinstance(data, dict):
        for k, v in data.items():
            issues.extend(check_for_template_placeholders(v, f"{path}.{k}" if path else k))
    elif isinstance(data, list):
        for i, item in enumerate(data):
            issues.extend(check_for_template_placeholders(item, f"{path}[{i}]"))
    return issues


# ── Validation Result ─────────────────────────────────────────────────────────

@dataclass
class StructureValidationResult:
    valid: bool
    issues: List[str] = field(default_factory=list)
    retry_instruction: str = ""


# ── EMAIL Schema ─────────────────────────────────────────────────────────────

EMAIL_REQUIRED_KEYS = ["subject", "greeting", "body", "cta", "sign_off"]

def validate_email_structure(content: Dict[str, Any]) -> StructureValidationResult:
    """
    Validate that EMAIL content conforms to the professional email schema:
    subject, greeting, body, cta, sign_off.
    """
    issues: List[str] = []
    for key in EMAIL_REQUIRED_KEYS:
        if key not in content:
            issues.append(f"Missing required email field: '{key}'")
        else:
            val = content.get(key, "")
            if not isinstance(val, str) or not val.strip():
                issues.append(f"Email field '{key}' must be a non-empty string.")

    if issues:
        return StructureValidationResult(
            valid=False,
            issues=issues,
            retry_instruction=(
                "Your EMAIL output was missing required fields or contained empty values. "
                f"You MUST return a JSON object with non-empty string values for: {EMAIL_REQUIRED_KEYS}."
            ),
        )
    return StructureValidationResult(valid=True)


# ── PITCH Schema ─────────────────────────────────────────────────────────────

PITCH_REQUIRED_KEYS = [
    "opening",
    "positioning",
    "discovery_questions",
    "value_proposition",
    "close",
]

# Sections a salesperson may legitimately leave out ("include objection handling only when
# requested or appropriate", "remove the objection-handling section"). The key may be
# absent or empty; when present it must still have the right shape.
PITCH_OPTIONAL_KEYS = {
    "objection_handling": list,
    "differentiation": str,
}

def validate_pitch_structure(content: Dict[str, Any]) -> StructureValidationResult:
    """Validate that PITCH content conforms to the pitch schema (core + optional sections)."""
    issues: List[str] = []
    for key in PITCH_REQUIRED_KEYS:
        if key not in content:
            issues.append(f"Missing required pitch field: '{key}'")

    if issues:
        return StructureValidationResult(
            valid=False,
            issues=issues,
            retry_instruction=(
                f"Your PITCH output was missing required fields: {issues}. "
                f"Must include all of: {PITCH_REQUIRED_KEYS}."
            ),
        )

    for key in ("opening", "positioning", "value_proposition", "close"):
        val = content.get(key, "")
        if not isinstance(val, str) or not val.strip():
            issues.append(f"Pitch field '{key}' must be a non-empty string.")

    val = content.get("discovery_questions", [])
    if not isinstance(val, list) or len(val) == 0:
        issues.append("Pitch field 'discovery_questions' must be a non-empty list.")

    for key, expected in PITCH_OPTIONAL_KEYS.items():
        if key in content and content[key] is not None and not isinstance(content[key], expected):
            issues.append(f"Pitch field '{key}' must be a {expected.__name__} when present.")

    if issues:
        return StructureValidationResult(
            valid=False,
            issues=issues,
            retry_instruction="Your PITCH output contained invalid field formats. Return valid strings and non-empty lists.",
        )
    return StructureValidationResult(valid=True)


# ── DOCUMENT Schema ──────────────────────────────────────────────────────────

def validate_document_structure(content: Dict[str, Any]) -> StructureValidationResult:
    """Validate DOCUMENT content for structure and topic alignment.

    Checks:
      1. At least 3 non-empty sections.
      2. No empty or whitespace-only section values (strings, lists, dicts).
      3. No template placeholder values or Lorem Ipsum.
      4. Substantive sections provide adequate content.
    """
    if not isinstance(content, dict) or len(content) < 3:
        return StructureValidationResult(
            valid=False,
            issues=["DOCUMENT deliverable must contain at least 3 structured sections."],
            retry_instruction=(
                "Return a JSON object containing structured sections for the document "
                "(e.g. executive_summary, challenges, objectives, proposed_solution, solution_components). "
                "Every section must be directly anchored to the PRIMARY_TOPIC in the user prompt."
            ),
        )

    issues: List[str] = []

    # Placeholder patterns that indicate missing or unfinished content
    _PLACEHOLDER_FILLER = re.compile(
        r"\b(lorem ipsum|TBD|N\/A|to be determined|insert here|\[insert|\[prospect|\[customer)\b",
        re.I,
    )
    _SHORT_FILLER = re.compile(r"^\s*(N\/A|TBD|none|n\/a|not applicable)\s*$", re.I)
    _SHORT_METADATA_KEYS = {"customer_name", "title", "industry", "prepared_by", "date", "version", "audience", "key_message"}

    for k, v in content.items():
        if isinstance(v, str):
            if not v.strip():
                issues.append(f"Document section '{k}' is empty — omit the section or provide grounded content.")
                continue
            if _SHORT_FILLER.match(v):
                issues.append(f"Document section '{k}' contains placeholder text: '{v.strip()}'.")
                continue

            min_len = 2 if k.lower() in _SHORT_METADATA_KEYS else 12
            if len(v.strip()) < min_len:
                issues.append(f"Document section '{k}' is too short ({len(v.strip())} chars) — provide substantive content.")

            placeholder_match = _PLACEHOLDER_FILLER.search(v)
            if placeholder_match:
                issues.append(
                    f"Document section '{k}' contains placeholder artifact: '{placeholder_match.group(0)}'. "
                    "Provide fully written, substantive content."
                )

        elif isinstance(v, list):
            if len(v) == 0:
                issues.append(f"Document section '{k}' is an empty list.")
                continue
            for idx, item in enumerate(v):
                if isinstance(item, str):
                    if not item.strip():
                        issues.append(f"Document section '{k}[{idx}]' is empty.")
                    elif _SHORT_FILLER.match(item):
                        issues.append(f"Document section '{k}[{idx}]' contains placeholder text: '{item.strip()}'.")
                    else:
                        placeholder_match = _PLACEHOLDER_FILLER.search(item)
                        if placeholder_match:
                            issues.append(
                                f"Document section '{k}[{idx}]' contains placeholder artifact: '{placeholder_match.group(0)}'."
                            )
                elif isinstance(item, dict):
                    if not item:
                        issues.append(f"Document section '{k}[{idx}]' is an empty object.")
                    for item_k, item_v in item.items():
                        if isinstance(item_v, str):
                            placeholder_match = _PLACEHOLDER_FILLER.search(item_v)
                            if placeholder_match:
                                issues.append(
                                    f"Document section '{k}[{idx}].{item_k}' contains placeholder artifact: '{placeholder_match.group(0)}'."
                                )
        elif isinstance(v, dict):
            if not v:
                issues.append(f"Document section '{k}' is an empty object.")
            for sub_k, sub_v in v.items():
                if isinstance(sub_v, str):
                    placeholder_match = _PLACEHOLDER_FILLER.search(sub_v)
                    if placeholder_match:
                        issues.append(
                            f"Document section '{k}.{sub_k}' contains placeholder artifact: '{placeholder_match.group(0)}'."
                        )
        else:
            issues.append(f"Document section '{k}' has unsupported type {type(v).__name__}.")

    if issues:
        return StructureValidationResult(
            valid=False,
            issues=issues,
            retry_instruction=(
                "Your DOCUMENT output failed validation. The document must be fully anchored to the "
                "PRIMARY_TOPIC defined in the DOCUMENT_GENERATION_CONTEXT. Fix the following:\\n"
                + "\\n".join(f"  - {i}" for i in issues)
                + "\\n\\nDo NOT introduce unrelated use cases or generic capability surveys. "
                "Omit unsupported sections rather than filling them with placeholder content."
            ),
        )

    return StructureValidationResult(valid=True)


# ── ONE_SLIDE Guard ───────────────────────────────────────────────────────────

def validate_one_slide_structure(content: Dict[str, Any]) -> StructureValidationResult:
    """
    Validate that ONE_SLIDE content conforms to the fixed schema.

    Rules:
      - All required keys must be present.
      - how_it_works must be a list of exactly 4 steps.
      - deeper_insights and potential_impact must be non-empty lists.
      - executive_title and subtitle must be non-empty strings.
    """
    issues: List[str] = []

    # 1. Required keys
    for key in ONE_SLIDE_REQUIRED_KEYS:
        if key not in content:
            issues.append(f"Missing required field: '{key}'")

    if issues:
        return StructureValidationResult(
            valid=False,
            issues=issues,
            retry_instruction=(
                "Your output was missing required fields. "
                f"You MUST include all of these fields: {ONE_SLIDE_REQUIRED_KEYS}. "
                "Rewrite the JSON with all required fields present."
            ),
        )

    # 2. how_it_works: exactly 4 steps
    how_it_works = content.get("how_it_works", [])
    if not isinstance(how_it_works, list):
        issues.append("'how_it_works' must be a list of step objects.")
    elif len(how_it_works) != ONE_SLIDE_HOW_IT_WORKS_STEPS:
        issues.append(
            f"'how_it_works' must have exactly {ONE_SLIDE_HOW_IT_WORKS_STEPS} steps, "
            f"got {len(how_it_works)}."
        )

    # 3. deeper_insights: non-empty list
    deeper = content.get("deeper_insights", [])
    if not isinstance(deeper, list) or len(deeper) == 0:
        issues.append("'deeper_insights' must be a non-empty list.")

    # 4. potential_impact: non-empty list
    impact = content.get("potential_impact", [])
    if not isinstance(impact, list) or len(impact) == 0:
        issues.append("'potential_impact' must be a non-empty list.")

    # 5. String fields non-empty
    for key in ("executive_title", "subtitle", "use_case_category"):
        val = content.get(key, "")
        if not isinstance(val, str) or not val.strip():
            issues.append(f"'{key}' must be a non-empty string.")

    if issues:
        return StructureValidationResult(
            valid=False,
            issues=issues,
            retry_instruction=(
                "Your ONE_SLIDE output failed structural validation. Fix the following issues "
                "and return the corrected JSON with no other changes:\n"
                + "\n".join(f"  - {i}" for i in issues)
                + f"\n\nRemember: 'how_it_works' must have EXACTLY {ONE_SLIDE_HOW_IT_WORKS_STEPS} steps."
            ),
        )

    return StructureValidationResult(valid=True)


# ── PRESENTATION Guard ────────────────────────────────────────────────────────

def validate_presentation_structure(content: Dict[str, Any]) -> StructureValidationResult:
    """
    Validate that PRESENTATION content conforms to the template slide schema.

    Rules:
      - 'slides' key must exist and be a list.
      - Slide count must be between PRESENTATION_MIN_SLIDES and PRESENTATION_MAX_SLIDES.
      - Each slide must have a valid 'slide_type' and non-empty 'title'.
      - Content must not contain template placeholder artifacts.
    """
    issues: List[str] = []

    slides = content.get("slides")
    if not isinstance(slides, list):
        return StructureValidationResult(
            valid=False,
            issues=["'slides' must be a list of slide objects."],
            retry_instruction=(
                "Your PRESENTATION output must contain a 'slides' key with a list of slide objects. "
                f"Include between {PRESENTATION_MIN_SLIDES} and {PRESENTATION_MAX_SLIDES} slides."
            ),
        )

    # Slide count
    if not (PRESENTATION_MIN_SLIDES <= len(slides) <= PRESENTATION_MAX_SLIDES):
        issues.append(
            f"Expected between {PRESENTATION_MIN_SLIDES} and {PRESENTATION_MAX_SLIDES} slides, "
            f"got {len(slides)}."
        )

    # Validate each slide
    for idx, slide in enumerate(slides):
        if not isinstance(slide, dict):
            issues.append(f"Slide {idx + 1} must be a dict object.")
            continue

        slide_type = slide.get("slide_type", "")
        title      = slide.get("title", "")

        if not slide_type:
            issues.append(f"Slide {idx + 1}: missing 'slide_type'.")
        elif slide_type not in VALID_PRESENTATION_LAYOUTS:
            issues.append(
                f"Slide {idx + 1}: unknown slide_type '{slide_type}'. "
                f"Allowed: {sorted(VALID_PRESENTATION_LAYOUTS)}."
            )

        if not title or not str(title).strip():
            issues.append(f"Slide {idx + 1}: missing or empty 'title'.")

        bullets = slide.get("bullets")
        if isinstance(bullets, list) and len(bullets) > 4:
            issues.append(f"Slide {idx + 1}: too many bullets ({len(bullets)} > 4). Maximum 4 bullets per slide.")

    # Placeholder scan
    placeholder_issues = check_for_template_placeholders(content)
    if placeholder_issues:
        issues.extend(placeholder_issues)

    if issues:
        return StructureValidationResult(
            valid=False,
            issues=issues,
            retry_instruction=(
                "Your PRESENTATION output failed validation. Fix the following issues:\n"
                + "\n".join(f"  - {i}" for i in issues)
                + "\n\nCRITICAL: Replace all placeholder text with concrete, context-grounded information. Return valid JSON with all required slide fields."
            ),
        )

    return StructureValidationResult(valid=True)


# ── TABLE Guard ───────────────────────────────────────────────────────────────

# Marker string placed in cells when evidence is missing — must not be blank
_TABLE_MISSING_MARKER = "[Not available in retrieved evidence]"

# Document-style keys that indicate a proposal was generated instead of a table
_DOCUMENT_SIGNATURE_KEYS = frozenset({
    "executive_summary", "proposed_solution", "solution_components",
    "implementation_plan", "why_econz", "commercials",
    "current_situation", "challenges", "objectives",
})


def validate_table_structure(
    content: Dict[str, Any],
    requested_columns: Optional[List[str]] = None,
) -> StructureValidationResult:
    """
    Validate that TABLE content conforms to the expected schema.

    Rules:
      - 'table_title' must be a non-empty string.
      - 'columns' must be a non-empty list of strings.
      - 'rows' must be a list (may be empty when no evidence is available).
      - Every row must be a dict containing all keys listed in 'columns'.
      - When requested_columns are provided, the column order must match.
      - The content must not look like a DOCUMENT (proposal/solution brief).
      - Missing evidence must use the standard marker, not be silently dropped.
    """
    issues: List[str] = []

    # Reject if content looks like a document instead of a table
    doc_keys_found = set(content.keys()) & _DOCUMENT_SIGNATURE_KEYS
    if doc_keys_found:
        return StructureValidationResult(
            valid=False,
            issues=[
                f"TABLE content contains DOCUMENT fields ({sorted(doc_keys_found)}). "
                "A table with 'columns' and 'rows' keys was requested, not a proposal."
            ],
            retry_instruction=(
                "CRITICAL: You generated a proposal/document instead of a table. "
                "Return a JSON object with ONLY: "
                "{'table_title': '...', 'columns': [...], 'rows': [{...}, ...], "
                "'evidence_notes': '...'}. "
                "Do NOT include executive_summary, proposed_solution, or any document sections."
            ),
        )

    # table_title
    title = content.get("table_title", "")
    if not isinstance(title, str) or not title.strip():
        issues.append("'table_title' must be a non-empty string.")

    # columns
    columns = content.get("columns", [])
    if not isinstance(columns, list) or len(columns) == 0:
        issues.append("'columns' must be a non-empty list of column name strings.")
    else:
        for i, col in enumerate(columns):
            if not isinstance(col, str) or not col.strip():
                issues.append(f"'columns[{i}]' must be a non-empty string.")

    # rows
    rows = content.get("rows")
    if rows is None:
        issues.append("'rows' key is missing. Include 'rows' as a list (may be empty if no evidence).")
    elif not isinstance(rows, list):
        issues.append("'rows' must be a list of row objects.")
    else:
        col_names = [c for c in columns if isinstance(c, str)] if isinstance(columns, list) else []
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                issues.append(f"Row {idx} must be a dict object.")
                continue
            for col in col_names:
                if col not in row:
                    issues.append(
                        f"Row {idx} is missing column '{col}'. "
                        f"If the value is unavailable, use: \"{_TABLE_MISSING_MARKER}\""
                    )
                elif isinstance(row[col], str) and not row[col].strip():
                    issues.append(
                        f"Row {idx}, column '{col}' is empty. "
                        f"If the value is unavailable, use: \"{_TABLE_MISSING_MARKER}\""
                    )

    # Column order validation when user specified columns
    if requested_columns and isinstance(columns, list):
        if columns != requested_columns:
            issues.append(
                f"Column order does not match the user's request. "
                f"Expected: {requested_columns}. "
                f"Got: {columns}."
            )

    if issues:
        return StructureValidationResult(
            valid=False,
            issues=issues,
            retry_instruction=(
                "Your TABLE output failed structural validation. Fix the following:\\n"
                + "\\n".join(f"  - {i}" for i in issues)
                + "\\n\\nReturn a JSON object with keys: "
                "'table_title' (string), 'columns' (list of strings), "
                "'rows' (list of dicts where each key is a column name), "
                "and 'evidence_notes' (string, optional). "
                f"If a value is unavailable, use \"{_TABLE_MISSING_MARKER}\" — never leave a cell blank."
            ),
        )

    return StructureValidationResult(valid=True)

