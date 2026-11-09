"""
tests/test_structure_guard.py

Unit tests for src/generation/structure_guard.py and src/generation/output_schemas.py.

Coverage:
  pitch_outline  — slide count, layout order, title-slide empty bullets
  one_slide_summary — exact 3-bullet requirement
  email_draft    — subject length, paragraph count

All tests follow the acceptance-criteria in the Node 4 design spec.
"""

import pytest

from src.generation.structure_guard import (
    REQUIRED_PITCH_LAYOUT_ORDER,
    StructureError,
    retry_message,
    validate_email_draft,
    validate_one_slide_summary,
    validate_output,
    validate_pitch_outline,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_slides(layout_types: list[str], empty_title_bullets: bool = True) -> list[dict]:
    """Build a minimal slides list for the given layout_type sequence."""
    slides = []
    for i, lt in enumerate(layout_types):
        bullets: list[str] = [] if (lt == "title" and empty_title_bullets) else ["Point one."]
        slides.append({"layout_type": lt, "slide_number": i + 1, "bullets": bullets})
    return slides


def _good_pitch() -> dict:
    """Build a fully-valid pitch_outline dict."""
    return {
        "company_name": "Acme Corp",
        "tagline": "Smarter field operations for modern enterprise.",
        "slides": _make_slides(REQUIRED_PITCH_LAYOUT_ORDER),
    }


def _good_email() -> dict:
    """Build a fully-valid email_draft dict."""
    return {
        "subject": "Quick win for your field ops",
        "opening_hook": "Your team manages 500+ field agents — we can reduce scheduling overhead.",
        "body_paragraphs": [
            "Manual scheduling causes delays.",
            "Econz automates this with real-time GPS routing.",
        ],
        "cta": "Worth a 20-minute call next week?",
        "sign_off": "Best,",
    }


# ─────────────────────────────────────────────────────────────────────────────
# pitch_outline tests
# ─────────────────────────────────────────────────────────────────────────────

class TestValidatePitchOutline:

    def test_valid_pitch_passes(self):
        """A correctly constructed pitch outline must not raise."""
        validate_pitch_outline(_good_pitch())  # should not raise

    def test_exact_slide_count_and_order(self):
        """Acceptance criterion: correct count + order passes cleanly."""
        good = {
            "slides": [
                {"layout_type": t, "bullets": [] if t == "title" else ["x"]}
                for t in REQUIRED_PITCH_LAYOUT_ORDER
            ]
        }
        validate_pitch_outline(good)  # should not raise

    def test_too_few_slides_raises(self):
        data = {"slides": _make_slides(REQUIRED_PITCH_LAYOUT_ORDER[:4])}
        with pytest.raises(StructureError, match="6 slides"):
            validate_pitch_outline(data)

    def test_too_many_slides_raises(self):
        extra = REQUIRED_PITCH_LAYOUT_ORDER + ["cta"]
        data = {"slides": _make_slides(extra)}
        with pytest.raises(StructureError, match="6 slides"):
            validate_pitch_outline(data)

    def test_wrong_order_raises(self):
        """Acceptance criterion: reversed order must raise StructureError."""
        bad_order = REQUIRED_PITCH_LAYOUT_ORDER[::-1]
        bad = {"slides": [{"layout_type": t, "bullets": ["x"]} for t in bad_order]}
        with pytest.raises(StructureError, match="order"):
            validate_pitch_outline(bad)

    def test_swapped_two_slides_raises(self):
        """Any reordering, even a single swap, must raise."""
        swapped = list(REQUIRED_PITCH_LAYOUT_ORDER)
        swapped[1], swapped[2] = swapped[2], swapped[1]  # snapshot ↔ problem
        data = {"slides": _make_slides(swapped)}
        with pytest.raises(StructureError, match="order"):
            validate_pitch_outline(data)

    def test_title_slide_nonempty_bullets_raises(self):
        """Acceptance criterion: title slide with any bullets must raise."""
        data = _good_pitch()
        data["slides"][0]["bullets"] = ["This should be empty"]
        with pytest.raises(StructureError, match="empty"):
            validate_pitch_outline(data)

    def test_title_slide_missing_bullets_key_raises(self):
        """Title slide without a 'bullets' key at all must raise."""
        data = _good_pitch()
        del data["slides"][0]["bullets"]
        with pytest.raises(StructureError):
            validate_pitch_outline(data)

    def test_missing_slides_key_raises(self):
        with pytest.raises(StructureError, match="6 slides"):
            validate_pitch_outline({})


# ─────────────────────────────────────────────────────────────────────────────
# one_slide_summary tests
# ─────────────────────────────────────────────────────────────────────────────

class TestValidateOneSlideSummary:

    def test_exactly_three_bullets_passes(self):
        validate_one_slide_summary({"bullets": ["a", "b", "c"]})  # should not raise

    def test_two_bullets_raises(self):
        """Acceptance criterion: only 2 bullets must raise."""
        with pytest.raises(StructureError, match="3 bullets"):
            validate_one_slide_summary({"bullets": ["a", "b"]})

    def test_four_bullets_raises(self):
        with pytest.raises(StructureError, match="3 bullets"):
            validate_one_slide_summary({"bullets": ["a", "b", "c", "d"]})

    def test_empty_bullets_raises(self):
        with pytest.raises(StructureError):
            validate_one_slide_summary({"bullets": []})

    def test_missing_bullets_key_raises(self):
        with pytest.raises(StructureError):
            validate_one_slide_summary({})


# ─────────────────────────────────────────────────────────────────────────────
# email_draft tests
# ─────────────────────────────────────────────────────────────────────────────

class TestValidateEmailDraft:

    def test_valid_email_passes(self):
        validate_email_draft(_good_email())  # should not raise

    def test_subject_exactly_60_chars_passes(self):
        data = _good_email()
        data["subject"] = "x" * 60
        validate_email_draft(data)  # should not raise

    def test_subject_61_chars_raises(self):
        """Acceptance criterion: 61-char subject must raise."""
        with pytest.raises(StructureError, match="60 characters"):
            validate_email_draft({
                "subject": "x" * 61,
                "body_paragraphs": ["a", "b"],
            })

    def test_subject_empty_passes(self):
        """Empty subject is structurally valid (content validation is separate)."""
        data = _good_email()
        data["subject"] = ""
        validate_email_draft(data)

    def test_one_paragraph_raises(self):
        """Acceptance criterion: single paragraph must raise."""
        with pytest.raises(StructureError, match="paragraphs"):
            validate_email_draft({"subject": "ok", "body_paragraphs": ["only one"]})

    def test_two_paragraphs_passes(self):
        data = _good_email()
        data["body_paragraphs"] = ["para1", "para2"]
        validate_email_draft(data)  # should not raise

    def test_three_paragraphs_passes(self):
        data = _good_email()
        data["body_paragraphs"] = ["para1", "para2", "para3"]
        validate_email_draft(data)  # should not raise

    def test_four_paragraphs_raises(self):
        with pytest.raises(StructureError, match="paragraphs"):
            validate_email_draft({"subject": "ok", "body_paragraphs": ["a", "b", "c", "d"]})

    def test_missing_body_paragraphs_raises(self):
        with pytest.raises(StructureError):
            validate_email_draft({"subject": "ok"})


# ─────────────────────────────────────────────────────────────────────────────
# validate_output dispatcher tests
# ─────────────────────────────────────────────────────────────────────────────

class TestValidateOutputDispatcher:

    def test_dispatches_pitch_outline(self):
        validate_output("pitch_outline", _good_pitch())  # should not raise

    def test_dispatches_one_slide_summary(self):
        validate_output("one_slide_summary", {"bullets": ["a", "b", "c"]})

    def test_dispatches_email_draft(self):
        validate_output("email_draft", _good_email())

    def test_unknown_content_type_raises_key_error(self):
        with pytest.raises(KeyError, match="No structure validator"):
            validate_output("unknown_type", {})

    def test_invalid_pitch_routed_correctly(self):
        """Errors raised via dispatch are still StructureError instances."""
        data = _good_pitch()
        data["slides"] = []  # bad slide count
        with pytest.raises(StructureError):
            validate_output("pitch_outline", data)


# ─────────────────────────────────────────────────────────────────────────────
# retry_message tests
# ─────────────────────────────────────────────────────────────────────────────

class TestRetryMessage:

    def test_contains_error_text(self):
        err = StructureError("Expected 6 slides, got 4.")
        msg = retry_message(err)
        assert "Expected 6 slides, got 4." in msg

    def test_contains_retry_header(self):
        err = StructureError("something broke")
        msg = retry_message(err)
        assert "RETRY" in msg
        assert "STRUCTURE VIOLATION" in msg

    def test_ends_with_json_instruction(self):
        err = StructureError("anything")
        msg = retry_message(err)
        assert "JSON" in msg


# ─────────────────────────────────────────────────────────────────────────────
# output_schemas sanity tests
# ─────────────────────────────────────────────────────────────────────────────

class TestOutputSchemas:

    def test_required_layout_order_length(self):
        """Canonical layout order must always have exactly 6 entries."""
        assert len(REQUIRED_PITCH_LAYOUT_ORDER) == 6

    def test_required_layout_order_values(self):
        assert REQUIRED_PITCH_LAYOUT_ORDER == [
            "title", "snapshot", "problem", "capability", "proof", "cta"
        ]

    def test_content_type_schema_registry_complete(self):
        from src.generation.output_schemas import CONTENT_TYPE_SCHEMA, VALID_CONTENT_TYPES
        assert "pitch_outline" in CONTENT_TYPE_SCHEMA
        assert "one_slide_summary" in CONTENT_TYPE_SCHEMA
        assert "email_draft" in CONTENT_TYPE_SCHEMA
        assert VALID_CONTENT_TYPES == frozenset(CONTENT_TYPE_SCHEMA.keys())

    def test_prompt_addenda_registry_complete(self):
        from src.generation.output_schemas import CONTENT_TYPE_PROMPT_ADDENDA
        for ct in ("pitch_outline", "one_slide_summary", "email_draft"):
            assert ct in CONTENT_TYPE_PROMPT_ADDENDA
            assert len(CONTENT_TYPE_PROMPT_ADDENDA[ct]) > 0

    def test_pydantic_schema_pitch_outline(self):
        from src.generation.output_schemas import PitchOutline, PitchSlide
        slides = [
            PitchSlide(slide_number=i + 1, layout_type=lt, slide_title="Test", bullets=[] if lt == "title" else ["x"])
            for i, lt in enumerate(REQUIRED_PITCH_LAYOUT_ORDER)
        ]
        outline = PitchOutline(company_name="Acme", tagline="Great stuff.", slides=slides)
        assert len(outline.slides) == 6
        assert outline.slides[0].layout_type == "title"

    def test_pydantic_schema_one_slide_summary(self):
        from src.generation.output_schemas import OneSlideSummary
        summary = OneSlideSummary(
            title="Key Insight",
            subtitle="Why it matters",
            bullets=["First.", "Second.", "Third."],
            cta="Let's talk.",
        )
        assert len(summary.bullets) == 3

    def test_pydantic_schema_email_draft(self):
        from src.generation.output_schemas import EmailDraft
        email = EmailDraft(
            subject="Helping your logistics team",
            opening_hook="Your team struggles with manual scheduling.",
            body_paragraphs=["Problem context.", "Our solution."],
            cta="Worth a call?",
            sign_off="Best,",
        )
        assert len(email.body_paragraphs) == 2
