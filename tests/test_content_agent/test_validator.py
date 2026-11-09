"""
tests/test_content_agent/test_validator.py

Unit tests for the validator (citation-leak guard + structure guard).
No external calls.
"""
import pytest

from src.generation.content_agent.validator import (
    DeliverableValidator,
    assert_no_citation_leak,
    check_content_for_citation_leaks,
    CitationLeakError,
)
from src.generation.content_agent.structure_guard import (
    validate_one_slide_structure,
    validate_presentation_structure,
)
from src.generation.content_agent.models import DeliverableType


# ── assert_no_citation_leak ───────────────────────────────────────────────────

class TestCitationLeakGuard:

    def test_clean_text_passes(self):
        assert_no_citation_leak("Econz offers real-time analytics on Google Cloud.")

    def test_bracketed_id_raises(self):
        with pytest.raises(CitationLeakError):
            assert_no_citation_leak("See [healthcare_technical_001] for details.")

    def test_uuid_raises(self):
        with pytest.raises(CitationLeakError):
            assert_no_citation_leak("From chunk 550e8400-e29b-41d4-a716-446655440000")

    def test_source_label_raises(self):
        with pytest.raises(CitationLeakError):
            assert_no_citation_leak("The outcome was 30% faster.\nSource: healthcare_case_001")

    def test_url_raises(self):
        with pytest.raises(CitationLeakError):
            assert_no_citation_leak("More info at https://gcs.example.com/bucket/file.pdf")

    def test_short_code_raises(self):
        with pytest.raises(CitationLeakError):
            assert_no_citation_leak("Reference [FIN-003] shows the results.")


class TestCheckContentForCitationLeaks:

    def test_nested_dict_clean(self):
        content = {
            "subject": "Econz Healthcare AI — A New Era",
            "body": "Econz helps healthcare providers improve documentation accuracy.",
            "cta": "Let's schedule a 30-minute call.",
        }
        issues = check_content_for_citation_leaks(content)
        assert issues == []

    def test_nested_dict_with_leak(self):
        content = {
            "subject": "Econz Healthcare AI",
            "body": "See [healthcare_doc_007] for details.",
        }
        issues = check_content_for_citation_leaks(content)
        assert len(issues) > 0
        assert "body" in issues[0]

    def test_list_of_bullets_with_leak(self):
        content = {
            "slides": [
                {"title": "Overview", "bullets": ["Point one", "[FIN-001] is cited here"]}
            ]
        }
        issues = check_content_for_citation_leaks(content)
        assert len(issues) > 0


# ── ONE_SLIDE structure guard ─────────────────────────────────────────────────

def _valid_one_slide():
    return {
        "use_case_category": "Healthcare AI",
        "executive_title": "Intelligent Documentation for Healthcare",
        "subtitle": "Automating clinical workflows with Econz AI",
        "today_section": "Manual processes create errors and delays.",
        "how_it_works": [
            {"step": 1, "title": "Ingest", "description": "Collect clinical data"},
            {"step": 2, "title": "Process", "description": "Run AI models"},
            {"step": 3, "title": "Validate", "description": "Human-in-the-loop review"},
            {"step": 4, "title": "Output", "description": "Structured EHR records"},
        ],
        "deeper_insights": ["Insight A", "Insight B"],
        "potential_impact": ["Impact A", "Impact B"],
    }


class TestOneSlideStructureGuard:

    def test_valid_one_slide_passes(self):
        result = validate_one_slide_structure(_valid_one_slide())
        assert result.valid

    def test_missing_how_it_works_fails(self):
        content = _valid_one_slide()
        del content["how_it_works"]
        result = validate_one_slide_structure(content)
        assert not result.valid
        assert any("how_it_works" in i for i in result.issues)

    def test_wrong_step_count_fails(self):
        content = _valid_one_slide()
        content["how_it_works"] = content["how_it_works"][:3]   # only 3 steps
        result = validate_one_slide_structure(content)
        assert not result.valid
        assert result.retry_instruction  # must provide retry instruction

    def test_extra_steps_fails(self):
        content = _valid_one_slide()
        content["how_it_works"].append({"step": 5, "title": "Extra", "description": "Extra"})
        result = validate_one_slide_structure(content)
        assert not result.valid

    def test_empty_deeper_insights_fails(self):
        content = _valid_one_slide()
        content["deeper_insights"] = []
        result = validate_one_slide_structure(content)
        assert not result.valid

    def test_missing_required_key_fails(self):
        content = _valid_one_slide()
        del content["executive_title"]
        result = validate_one_slide_structure(content)
        assert not result.valid


# ── PRESENTATION structure guard ──────────────────────────────────────────────

def _valid_presentation():
    return {
        "slides": [
            {"slide_type": "title_slide", "title": "Econz Healthcare AI", "bullets": []},
            {"slide_type": "executive_summary", "title": "Overview", "bullets": ["Point A", "Point B"]},
            {"slide_type": "current_state", "title": "Today's Challenges", "bullets": ["Challenge 1", "Challenge 2"]},
            {"slide_type": "solution_overview", "title": "The Solution", "bullets": ["Feature A", "Feature B"]},
        ]
    }


class TestPresentationStructureGuard:

    def test_valid_presentation_passes(self):
        result = validate_presentation_structure(_valid_presentation())
        assert result.valid

    def test_no_slides_key_fails(self):
        result = validate_presentation_structure({"title": "Deck"})
        assert not result.valid

    def test_too_few_slides_fails(self):
        content = {"slides": [
            {"slide_type": "title_slide", "title": "T", "bullets": []},
            {"slide_type": "executive_summary", "title": "E", "bullets": ["a"]},
            {"slide_type": "current_state", "title": "C", "bullets": ["b", "c"]},
        ]}  # only 3 slides — below min of 4
        result = validate_presentation_structure(content)
        assert not result.valid

    def test_unknown_slide_type_fails(self):
        content = _valid_presentation()
        content["slides"][0]["slide_type"] = "magic_slide"
        result = validate_presentation_structure(content)
        assert not result.valid

    def test_missing_title_fails(self):
        content = _valid_presentation()
        content["slides"][1]["title"] = ""
        result = validate_presentation_structure(content)
        assert not result.valid

    def test_too_many_bullets_fails(self):
        content = _valid_presentation()
        # executive_summary max is 4
        content["slides"][1]["bullets"] = ["a", "b", "c", "d", "e"]
        result = validate_presentation_structure(content)
        assert not result.valid

    def test_retry_instruction_on_failure(self):
        result = validate_presentation_structure({"slides": []})
        assert result.retry_instruction


# ── DeliverableValidator.validate ─────────────────────────────────────────────

class TestDeliverableValidator:

    def test_valid_email_passes(self):
        content = {
            "subject": "Econz Healthcare Intelligence",
            "greeting": "Hi Dr. Smith,",
            "body": "We help healthcare providers streamline clinical documentation workflows.",
            "cta": "Would you be open to a 20-minute discussion next week?",
            "sign_off": "Best regards,\nEconz Team",
        }
        result = DeliverableValidator.validate(DeliverableType.EMAIL, content, "Healthcare")
        assert result.passed

    def test_email_with_citation_fails(self):
        content = {
            "subject": "Healthcare AI",
            "greeting": "Hi Team,",
            "body": "See [healthcare_doc_007] for proof.",
            "cta": "Call us.",
            "sign_off": "Best regards,\nEconz",
        }
        result = DeliverableValidator.validate(DeliverableType.EMAIL, content, "Healthcare")
        assert not result.passed
        assert result.retry_instruction

    def test_email_missing_required_field_fails(self):
        content = {"subject": "Test", "body": "Body text."}   # missing 'cta', 'greeting', 'sign_off'
        result = DeliverableValidator.validate(DeliverableType.EMAIL, content)
        assert not result.passed

    def test_valid_pitch_passes(self):
        content = {
            "opening": "Hi [Name], this is Econz.",
            "positioning": "We modernize clinical notes.",
            "discovery_questions": ["What is your biggest documentation bottleneck?"],
            "value_proposition": "We cut administrative hours using Vertex AI.",
            "objection_handling": ["We are HIPAA-compliant by design."],
            "differentiation": "Premier Google Cloud Partner.",
            "close": "Let's set up a discovery session.",
        }
        result = DeliverableValidator.validate(DeliverableType.PITCH, content, "Healthcare")
        assert result.passed

    def test_template_placeholder_fails(self):
        content = {
            "subject": "Healthcare AI",
            "greeting": "Hi [Prospect Name],",
            "body": "[INSERT CLIENT NAME] — we help you.",
            "cta": "Book a call.",
            "sign_off": "Best regards,\nEconz",
        }
        result = DeliverableValidator.validate(DeliverableType.EMAIL, content)
        assert not result.passed


# ── TABLE structure guard ──────────────────────────────────────────────────

from src.generation.content_agent.structure_guard import validate_table_structure


def _valid_table():
    return {
        "table_title": "Evidence Traceability Table",
        "columns": ["Claim", "Evidence", "Source", "Verification Status"],
        "rows": [
            {
                "Claim": "Econz supports real-time analytics",
                "Evidence": "Deployed Vertex AI Pipelines for BFSI client",
                "Source": "bfsi_case_study_v2.pdf",
                "Verification Status": "Verified",
            }
        ],
        "evidence_notes": "Single source available.",
    }


class TestTableStructureGuard:

    def test_valid_table_passes(self):
        result = validate_table_structure(_valid_table())
        assert result.valid

    def test_missing_columns_fails(self):
        content = _valid_table()
        del content["columns"]
        result = validate_table_structure(content)
        assert not result.valid
        assert any("columns" in i for i in result.issues)

    def test_empty_columns_fails(self):
        content = _valid_table()
        content["columns"] = []
        result = validate_table_structure(content)
        assert not result.valid

    def test_missing_rows_key_fails(self):
        content = _valid_table()
        del content["rows"]
        result = validate_table_structure(content)
        assert not result.valid
        assert any("rows" in i for i in result.issues)

    def test_empty_rows_passes(self):
        content = _valid_table()
        content["rows"] = []
        result = validate_table_structure(content)
        assert result.valid

    def test_row_missing_column_fails(self):
        content = _valid_table()
        del content["rows"][0]["Verification Status"]
        result = validate_table_structure(content)
        assert not result.valid
        assert any("Verification Status" in i for i in result.issues)

    def test_empty_cell_fails(self):
        content = _valid_table()
        content["rows"][0]["Source"] = ""
        result = validate_table_structure(content)
        assert not result.valid

    def test_document_masquerading_as_table_fails(self):
        content = {
            "executive_summary": "Econz is a premier partner.",
            "proposed_solution": "Deploy Vertex AI.",
            "columns": ["Claim", "Evidence"],
            "rows": [],
        }
        result = validate_table_structure(content)
        assert not result.valid
        assert result.retry_instruction

    def test_missing_table_title_fails(self):
        content = _valid_table()
        content["table_title"] = ""
        result = validate_table_structure(content)
        assert not result.valid

    def test_retry_instruction_on_failure(self):
        result = validate_table_structure({"columns": [], "rows": []})
        assert result.retry_instruction


# ── Artifact-type contract via DeliverableValidator ────────────────────────

class TestArtifactTypeContract:

    def test_table_content_passes_table_validation(self):
        result = DeliverableValidator.validate(
            DeliverableType.TABLE,
            _valid_table(),
            requested_deliverable_type=DeliverableType.TABLE,
        )
        assert result.passed

    def test_document_returned_when_table_requested_fails(self):
        """A structurally valid document MUST fail when user requested a TABLE."""
        document_content = {
            "executive_summary": "Econz delivers enterprise AI solutions.",
            "proposed_solution": "Deploy Vertex AI pipelines.",
            "solution_components": ["Cloud Infra", "AI Pipeline"],
            "why_econz": "Premier Google Cloud Partner.",
            "next_steps": "Discovery call.",
        }
        result = DeliverableValidator.validate(
            deliverable_type=DeliverableType.DOCUMENT,
            content=document_content,
            requested_deliverable_type=DeliverableType.TABLE,
        )
        assert not result.passed
        assert any("mismatch" in i.lower() or "TABLE" in i for i in result.issues)
        assert result.retry_instruction

    def test_email_returned_for_email_request_passes(self):
        content = {
            "subject": "Econz Healthcare AI",
            "greeting": "Hi Dr. Smith,",
            "body": "We help healthcare providers streamline documentation.",
            "cta": "Would you be open to a 20-minute call next week?",
            "sign_off": "Best regards,\nEconz Team",
        }
        result = DeliverableValidator.validate(
            deliverable_type=DeliverableType.EMAIL,
            content=content,
            requested_deliverable_type=DeliverableType.EMAIL,
        )
        assert result.passed
