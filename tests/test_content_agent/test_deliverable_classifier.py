"""
tests/test_content_agent/test_deliverable_classifier.py

Unit tests for the deliverable-intent classifier.
No external calls — LLM fallback is mocked.
"""
import pytest
from unittest.mock import patch

from src.generation.content_agent.deliverable_classifier import classify_deliverable_intent
from src.generation.content_agent.models import DeliverableType


class TestRulePass:
    """Tests that pass with rule-based detection only (no LLM cost)."""

    def test_email_keyword(self):
        result = classify_deliverable_intent("Write an email to the healthcare CTO")
        assert result.deliverable_type == DeliverableType.EMAIL
        assert not result.clarification_needed
        assert result.deliverable_confidence == 1.0

    def test_draft_email(self):
        result = classify_deliverable_intent("Draft an email to pitch Econz to a manufacturing client")
        assert result.deliverable_type == DeliverableType.EMAIL

    def test_pitch_script(self):
        result = classify_deliverable_intent("Give me a pitch script for a BFSI call")
        assert result.deliverable_type == DeliverableType.PITCH

    def test_one_slide(self):
        result = classify_deliverable_intent("Create a one-slide summary for retail")
        assert result.deliverable_type in (DeliverableType.ONE_SLIDE, DeliverableType.ONE_PAGER)  # ONE_SLIDE is aliased to ONE_PAGER

    def test_single_slide(self):
        result = classify_deliverable_intent("I need a single slide overview")
        assert result.deliverable_type in (DeliverableType.ONE_SLIDE, DeliverableType.ONE_PAGER)  # ONE_SLIDE is aliased to ONE_PAGER

    def test_presentation_deck(self):
        result = classify_deliverable_intent("Build a deck for the manufacturing pitch")
        assert result.deliverable_type == DeliverableType.PRESENTATION

    def test_presentation_slides(self):
        result = classify_deliverable_intent("Create a presentation with slides for healthcare")
        assert result.deliverable_type == DeliverableType.PRESENTATION

    def test_document(self):
        result = classify_deliverable_intent("Write a document about Econz IT/ITES capabilities")
        assert result.deliverable_type == DeliverableType.DOCUMENT

    def test_plain_question_returns_none(self):
        result = classify_deliverable_intent("What are the manufacturing use cases for Econz?")
        assert result.deliverable_type == DeliverableType.NONE
        assert not result.clarification_needed

    def test_factual_query_returns_none(self):
        result = classify_deliverable_intent("How does Econz handle BFSI fraud detection?")
        assert result.deliverable_type == DeliverableType.NONE

    def test_list_query_returns_none(self):
        result = classify_deliverable_intent("Fetch all healthcare use cases")
        assert result.deliverable_type == DeliverableType.NONE

    def test_multi_ask_email_and_slide(self):
        result = classify_deliverable_intent(
            "Write an email and also create a one-slide summary for the healthcare CTO"
        )
        types = result.all_types
        assert DeliverableType.EMAIL in types
        assert (DeliverableType.ONE_SLIDE in types or DeliverableType.ONE_PAGER in types)  # ONE_SLIDE aliased to ONE_PAGER

    def test_talk_track_is_pitch(self):
        result = classify_deliverable_intent("Give me a talk track for the NBFC call")
        assert result.deliverable_type == DeliverableType.PITCH

    def test_sales_call_is_pitch(self):
        result = classify_deliverable_intent("Prepare a sales call script for manufacturing")
        assert result.deliverable_type == DeliverableType.PITCH


class TestAmbiguousIntent:
    """Tests for ambiguous / below-threshold queries (expect clarification_needed=True)."""

    @patch("src.generation.content_agent.deliverable_classifier._llm_pass")
    def test_ambiguous_prepare_something(self, mock_llm):
        # LLM also returns low confidence — should request clarification
        mock_llm.return_value = ([], [], 0.3)   # (types, excluded, confidence)
        result = classify_deliverable_intent("Prepare something for the client meeting")
        assert result.clarification_needed

    @patch("src.generation.content_agent.deliverable_classifier._llm_pass")
    def test_ambiguous_but_llm_resolves(self, mock_llm):
        # LLM returns confident EMAIL — clarification not needed
        mock_llm.return_value = ([DeliverableType.EMAIL], [], 0.85)  # (types, excluded, confidence)
        result = classify_deliverable_intent("Put together materials for the BFSI prospect")
        assert result.deliverable_type == DeliverableType.EMAIL
        assert not result.clarification_needed


class TestAllTypes:
    """Tests for the all_types property (multi-ask deduplication)."""

    def test_single_type_all_types(self):
        result = classify_deliverable_intent("Write an email for the retail team")
        assert result.all_types == [DeliverableType.EMAIL]

    def test_none_returns_empty_all_types(self):
        result = classify_deliverable_intent("What are Econz capabilities in manufacturing?")
        assert result.all_types == []


# ── TABLE Classifier Tests ────────────────────────────────────────────────────

class TestTableClassification:
    """Regression tests for TABLE deliverable type detection and negation guard."""

    # ── Positive detections ───────────────────────────────────────────────────

    def test_evidence_traceability_table(self):
        result = classify_deliverable_intent(
            "Generate an evidence traceability table for the healthcare use cases"
        )
        assert result.deliverable_type == DeliverableType.TABLE
        assert not result.clarification_needed

    def test_traceability_table_short(self):
        result = classify_deliverable_intent("Give me a traceability table for BFSI")
        assert result.deliverable_type == DeliverableType.TABLE

    def test_evidence_table_short(self):
        result = classify_deliverable_intent("Create an evidence table")
        assert result.deliverable_type == DeliverableType.TABLE

    def test_comparison_table(self):
        result = classify_deliverable_intent("Build a comparison table of Econz vs competitors")
        assert result.deliverable_type == DeliverableType.TABLE

    def test_produce_a_table(self):
        result = classify_deliverable_intent("Produce a table for the healthcare evidence")
        assert result.deliverable_type == DeliverableType.TABLE

    def test_generate_a_table(self):
        result = classify_deliverable_intent(
            "Generate a table with Claim, Evidence, Source and Verification Status columns"
        )
        assert result.deliverable_type == DeliverableType.TABLE

    def test_plain_table_as_noun(self):
        result = classify_deliverable_intent("I need a table of all Econz capabilities")
        assert result.deliverable_type == DeliverableType.TABLE

    def test_rtm_abbreviation(self):
        result = classify_deliverable_intent("Give me the RTM for the healthcare project")
        assert result.deliverable_type == DeliverableType.TABLE

    # ── Negation guard ────────────────────────────────────────────────────────

    def test_negation_do_not_create_proposal(self):
        """Core bug case: 'do not create a proposal, produce a table instead'"""
        result = classify_deliverable_intent(
            "Do not create a proposal, produce an evidence traceability table instead"
        )
        assert result.deliverable_type == DeliverableType.TABLE
        assert DeliverableType.DOCUMENT in result.excluded_types
        assert DeliverableType.TABLE not in result.excluded_types

    def test_negation_no_document(self):
        result = classify_deliverable_intent(
            "No document please, just give me a table of the evidence"
        )
        assert result.deliverable_type == DeliverableType.TABLE
        assert DeliverableType.DOCUMENT in result.excluded_types

    def test_negation_avoid_proposal(self):
        result = classify_deliverable_intent(
            "Avoid a proposal — I only need an evidence table"
        )
        assert result.deliverable_type == DeliverableType.TABLE
        assert DeliverableType.DOCUMENT in result.excluded_types

    def test_negation_instead_of_document(self):
        result = classify_deliverable_intent(
            "Instead of a document, output a table for me"
        )
        assert result.deliverable_type == DeliverableType.TABLE
        assert DeliverableType.DOCUMENT in result.excluded_types

    def test_negation_rather_than_proposal(self):
        result = classify_deliverable_intent(
            "Rather than a proposal, produce a traceability table"
        )
        assert result.deliverable_type == DeliverableType.TABLE
        assert DeliverableType.DOCUMENT in result.excluded_types

    def test_negation_document_mentioned_first(self):
        """DOCUMENT keyword appears before TABLE — negation must prevent DOCUMENT from winning."""
        result = classify_deliverable_intent(
            "Don't write a proposal or report — I want a comparison table"
        )
        assert result.deliverable_type == DeliverableType.TABLE
        assert DeliverableType.DOCUMENT in result.excluded_types

    def test_negated_table_excluded(self):
        """'no table' should exclude TABLE, not select it."""
        result = classify_deliverable_intent(
            "Write a document about healthcare capabilities, no table needed"
        )
        assert result.deliverable_type == DeliverableType.DOCUMENT
        assert DeliverableType.TABLE in result.excluded_types

    # ── Column extraction ─────────────────────────────────────────────────────

    def test_columns_extracted(self):
        result = classify_deliverable_intent(
            "Create a table with columns Claim, Evidence, Source ID, and Verification Status"
        )
        assert result.deliverable_type == DeliverableType.TABLE
        assert "Claim" in result.requested_columns
        assert "Evidence" in result.requested_columns

    def test_no_columns_when_not_specified(self):
        result = classify_deliverable_intent("Generate a traceability table")
        assert result.deliverable_type == DeliverableType.TABLE
        assert result.requested_columns == []

    # ── Original instruction preserved ────────────────────────────────────────

    def test_original_instruction_preserved(self):
        query = "Do not create a proposal, produce an evidence traceability table instead"
        result = classify_deliverable_intent(query)
        assert result.original_user_instruction == query

    # ── Multi-ask ─────────────────────────────────────────────────────────────

    def test_multi_ask_table_and_email(self):
        result = classify_deliverable_intent(
            "Write an email to the CTO and also create a traceability table"
        )
        types = result.all_types
        assert DeliverableType.EMAIL in types
        assert DeliverableType.TABLE in types
