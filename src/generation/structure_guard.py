"""
src/generation/structure_guard.py

Post-Node-4 structural validation layer.

Validates Node 4 output against the rules that Gemini's response_schema
(minItems/maxItems + field presence) cannot reliably enforce:
  - Exact slide order for pitch_outline
  - Empty bullets array on the title slide
  - Exactly 3 bullets for one_slide_summary
  - Subject line ≤ 60 characters for email_draft
  - Body word count 50-90 words for email_draft (concise 3-sentence cold email)

Usage (in Node 4 handler, after receiving Gemini JSON):
    from src.generation.structure_guard import validate_output, StructureError
    try:
        validate_output(content_type, response_dict)
    except StructureError as exc:
        # retry once with error message appended to system prompt
        ...

Both structure validation (this module) and citation-leak validation run on
every Node 4 output before it reaches Node 4.5.
Run order: structure check first (cheaper, catches format issues), then
citation-leak check.
"""

from __future__ import annotations

from typing import Any


# ── Exception ─────────────────────────────────────────────────────────────────

class StructureError(ValueError):
    """
    Raised when Node 4's JSON output violates the fixed content structure.

    The error message is human-readable so it can be appended verbatim to the
    Gemini retry prompt:

        "Your previous output violated this structure rule: {error}. Fix it
         and return valid JSON matching the required structure exactly."
    """


# ── Slide order constant ──────────────────────────────────────────────────────

REQUIRED_PITCH_LAYOUT_ORDER: list[str] = [
    "title",
    "snapshot",
    "problem",
    "capability",
    "proof",
    "cta",
]


# ── Per-schema validators ──────────────────────────────────────────────────────

def validate_pitch_outline(data: dict[str, Any]) -> None:
    """
    Validate a pitch_outline JSON dict.

    Checks:
      1. Exactly 6 slides present.
      2. layout_type sequence matches REQUIRED_PITCH_LAYOUT_ORDER exactly.
      3. Title slide (index 0) has an empty bullets array.

    Raises:
        StructureError with a descriptive message on any violation.
    """
    slides = data.get("slides", [])

    if len(slides) != 6:
        raise StructureError(
            f"Expected exactly 6 slides, got {len(slides)}. "
            "Do not add, remove, or merge slides."
        )

    actual_order = [s.get("layout_type", "<missing>") for s in slides]
    if actual_order != REQUIRED_PITCH_LAYOUT_ORDER:
        raise StructureError(
            f"Slide layout_type order is wrong. "
            f"Expected {REQUIRED_PITCH_LAYOUT_ORDER}, got {actual_order}. "
            "Keep slides in the fixed canonical order."
        )

    title_bullets = slides[0].get("bullets", None)
    if title_bullets is None:
        raise StructureError(
            "Title slide (slide 1) is missing the 'bullets' field. "
            "It must be present and set to an empty array []."
        )
    if title_bullets:
        raise StructureError(
            f"Title slide (slide 1) must have bullets = [] (empty array), "
            f"but received {title_bullets}. "
            "The title slide carries only company_name and tagline."
        )


def validate_one_slide_summary(data: dict[str, Any]) -> None:
    """
    Validate a one_slide_summary JSON dict.

    Checks:
      1. Exactly 3 bullets.

    Raises:
        StructureError with a descriptive message on any violation.
    """
    bullets = data.get("bullets", [])
    count = len(bullets)
    if count != 3:
        raise StructureError(
            f"one_slide_summary requires exactly 3 bullets, got {count}. "
            "Each bullet must cover a distinct point."
        )


def validate_email_draft(data: dict[str, Any]) -> None:
    """
    Validate an email_draft JSON dict.

    Supports both:
      - New single string body format (30-100 words).
      - Legacy multi-paragraph body_paragraphs format (2-3 paragraphs).

    Raises:
        StructureError with a descriptive message on any violation.
    """
    subject = data.get("subject", "")
    if len(subject) > 60:
        raise StructureError(
            f"email_draft subject must be under 60 characters, "
            f"got {len(subject)} ('{subject[:70]}...'). "
            "Make it shorter and more specific to their industry pain."
        )

    if "body_paragraphs" in data:
        paragraphs = data.get("body_paragraphs")
        if not isinstance(paragraphs, list) or len(paragraphs) not in (2, 3):
            count = len(paragraphs) if isinstance(paragraphs, list) else 0
            raise StructureError(
                f"email_draft body_paragraphs requires 2 or 3 paragraphs, got {count}. "
                "Keep the cold email concise (opening, value prop, CTA)."
            )
    elif "body" in data and isinstance(data["body"], str) and data["body"].strip():
        body = data["body"]
        word_count = len(body.split())
        if word_count < 30:
            raise StructureError(
                f"email_draft body is too short ({word_count} words). "
                "Write exactly 3 meaningful sentences (50-90 words total)."
            )
        if word_count > 100:
            raise StructureError(
                f"email_draft body is too long ({word_count} words). "
                "The body MUST be exactly 3 sentences (50-90 words). Trim it down."
            )
    else:
        raise StructureError("email_draft missing body or body_paragraphs field.")


# ── Registry ──────────────────────────────────────────────────────────────────

VALIDATORS: dict[str, Any] = {
    "pitch_outline":     validate_pitch_outline,
    "one_slide_summary": validate_one_slide_summary,
    "email_draft":       validate_email_draft,
}


# ── Public entry point ────────────────────────────────────────────────────────

def validate_output(content_type: str, data: dict[str, Any]) -> None:
    """
    Run the structure validator for the given content_type.

    Args:
        content_type: One of "pitch_outline", "one_slide_summary", "email_draft".
        data:         The parsed JSON dict returned by Gemini (Node 4 output).

    Raises:
        StructureError: If any structural rule is violated.
        KeyError:       If content_type is not registered in VALIDATORS.
    """
    validator = VALIDATORS.get(content_type)
    if validator is None:
        raise KeyError(
            f"No structure validator registered for content_type={content_type!r}. "
            f"Valid types: {sorted(VALIDATORS.keys())}"
        )
    validator(data)


def retry_message(error: StructureError) -> str:
    """
    Format the retry injection message to append to the Gemini system prompt
    on a structure validation failure.

    Returns:
        A string ready to append to the system prompt for the retry call.
    """
    return (
        f"\n\n## RETRY — STRUCTURE VIOLATION (fix before responding)\n"
        f"Your previous output violated this structure rule:\n"
        f"  {error}\n"
        f"Fix it and return valid JSON matching the required structure exactly. "
        f"Do not add explanations or commentary — return only the corrected JSON."
    )
