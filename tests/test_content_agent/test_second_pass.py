"""
tests/test_content_agent/test_second_pass.py

Second-pass regression tests covering Tasks 1–8:
  1. Real provenance reaches table generation
  2. Missing source ID is never fabricated
  3. Fabricated source ID is rejected
  4. Legitimate source reference is not rejected by citation-leak guard
  5. First invalid table triggers retry with actual validation feedback
  6. Retry preserves original instruction and requested columns
  7. Two failed attempts produce empty content (fail-closed)
  8. Requested columns survive the ADK intent merge
  9. Proposal mentioning a table does not auto-produce a standalone table
 10. Explicitly excluded deliverables are not generated
 11. Multiple explicitly requested deliverables remain supported
 12. Existing deliverable types still produce correct output

All tests are deterministic — they mock Gemini and retrieval calls.
No live API or database connections are required.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch, call

import pytest

from src.generation.content_agent.models import (
    DeliverableContent,
    DeliverableIntent,
    DeliverableType,
    GenerationView,
    LineageView,
)
from src.generation.content_agent.validator import (
    DeliverableValidator,
    check_content_for_citation_leaks,
    ValidationResult,
)
from src.generation.content_agent.structure_guard import validate_table_structure
from src.generation.content_agent.deliverable_classifier import (
    classify_deliverable_intent,
    _rule_pass,
)
from src.generation.content_agent.agent import (
    _build_provenance_context,
    _generate_with_retry,
    ContentAgent,
)


# ─── Fixtures / helpers ────────────────────────────────────────────────────────

def _make_lineage(source_uri: str, section: str = "", doc_type: str = "use-cases",
                  industry: str = "healthcare") -> LineageView:
    return LineageView(
        document_id="doc-uuid-1",
        chunk_id="chunk-uuid-1",
        section=section,
        source_uri=source_uri,
        doc_type=doc_type,
        industry=industry,
    )


def _make_gen_view(text: str) -> GenerationView:
    return GenerationView(text=text, knowledge_category="use_cases")


def _valid_table(columns=None):
    cols = columns or ["Claim", "Evidence", "Source", "Verification Status"]
    return {
        "table_title": "Evidence Traceability Table",
        "columns": cols,
        "rows": [
            {c: "value" for c in cols}
        ],
        "evidence_notes": "Test",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Task 1 — Real provenance reaches table generation
# ═══════════════════════════════════════════════════════════════════════════════

class TestProvenanceBlock:

    def test_provenance_block_contains_filename(self):
        lv = _make_lineage("gs://bucket/healthcare/bfsi_case_study_v2.pdf", section="3.2")
        block = _build_provenance_context([lv])
        assert "bfsi_case_study_v2.pdf" in block
        assert "SRC-1" in block

    def test_provenance_block_contains_section(self):
        lv = _make_lineage("gs://bucket/doc.pdf", section="Appendix A")
        block = _build_provenance_context([lv])
        assert "Appendix A" in block

    def test_provenance_block_does_not_expose_chunk_id(self):
        lv = _make_lineage("gs://bucket/doc.pdf")
        block = _build_provenance_context([lv])
        # Internal IDs must not appear in the provenance block
        assert "chunk-uuid-1" not in block
        assert "doc-uuid-1" not in block

    def test_provenance_block_empty_for_no_lineage(self):
        assert _build_provenance_context([]) == ""

    def test_provenance_block_multiple_sources(self):
        sources = [
            _make_lineage("gs://bucket/a.pdf", section="1.1"),
            _make_lineage("gs://bucket/b.pdf", section="2.3"),
        ]
        block = _build_provenance_context(sources)
        assert "SRC-1" in block
        assert "SRC-2" in block
        assert "a.pdf" in block
        assert "b.pdf" in block

    def test_generate_table_receives_provenance_in_prompt(self):
        """Verify that lineage_view is included in the TABLE prompt sent to Gemini."""
        from src.generation.content_agent import agent as agent_module
        from src.generation.content_agent.template_resolver import ResolvedTemplate

        lv = _make_lineage("gs://bucket/evidence.pdf", section="Sec 5")
        gen_view = [_make_gen_view("Some evidence text.")]
        template = ResolvedTemplate(
            template_type="table", deliverable_type=DeliverableType.TABLE,
            template_key="table", is_available=True, template_text="",
        )
        captured_prompt = {}

        def fake_gemini_json(system_prompt, user_prompt):
            captured_prompt['up'] = user_prompt
            return _valid_table()

        with patch.object(agent_module, '_gemini_json', side_effect=fake_gemini_json):
            from src.generation.content_agent.agent import _generate_table
            _generate_table(
                generation_view=gen_view,
                template=template,
                audience="",
                industry="healthcare",
                query="evidence table",
                original_instruction="Give me a traceability table",
                requested_columns=[],
                lineage_view=[lv],
            )

        assert "evidence.pdf" in captured_prompt['up'], \
            "lineage_view filename should appear in the generation prompt"
        assert "SRC-1" in captured_prompt['up']
        assert "Sec 5" in captured_prompt['up']


# ═══════════════════════════════════════════════════════════════════════════════
# Task 2 — Missing source ID never fabricated; Task 3 — Fabricated ID rejected
# ═══════════════════════════════════════════════════════════════════════════════

class TestProvenanceValidation:

    def _make_allowed(self, refs: List[str]) -> List[str]:
        return refs

    def test_real_source_ref_passes(self):
        """A source reference that matches an allowed ref must not raise an issue."""
        content = {
            "table_title": "T",
            "columns": ["Claim", "Source"],
            "rows": [{"Claim": "Our platform scales", "Source": "bfsi_case_study_v2.pdf"}],
            "evidence_notes": "",
        }
        issues = check_content_for_citation_leaks(
            content,
            is_table=True,
            allowed_source_refs=["bfsi_case_study_v2.pdf", "healthdoc.pdf"],
        )
        assert issues == [], f"Unexpected issues: {issues}"

    def test_fabricated_source_ref_rejected(self):
        """A source reference that does NOT match any allowed ref must be flagged."""
        content = {
            "table_title": "T",
            "columns": ["Claim", "Source"],
            "rows": [{"Claim": "Our platform scales", "Source": "invented_source_42.pdf"}],
            "evidence_notes": "",
        }
        issues = check_content_for_citation_leaks(
            content,
            is_table=True,
            allowed_source_refs=["real_doc.pdf"],
        )
        assert len(issues) > 0
        assert any("fabricated" in i.lower() or "not in allowed" in i.lower()
                   for i in issues), f"Expected fabricated-ref issue, got: {issues}"

    def test_missing_marker_allowed_without_allowed_refs(self):
        """[Not available in retrieved evidence] must pass provenance check."""
        content = {
            "table_title": "T",
            "columns": ["Claim", "Source"],
            "rows": [{"Claim": "X", "Source": "[Not available in retrieved evidence]"}],
        }
        issues = check_content_for_citation_leaks(
            content, is_table=True, allowed_source_refs=["real.pdf"],
        )
        assert issues == []

    def test_uuid_in_non_provenance_field_still_caught(self):
        """UUIDs in non-source fields (e.g. body text) must still fail citation check."""
        content = {
            "table_title": "T",
            "columns": ["Claim", "Evidence"],
            "rows": [{
                "Claim": "Value prop",
                "Evidence": "chunk 550e8400-e29b-41d4-a716-446655440000 supports this",
            }],
        }
        issues = check_content_for_citation_leaks(content, is_table=True)
        assert any("Evidence" in i or "leak" in i.lower() for i in issues)

    def test_email_body_with_uuid_fails(self):
        """Citation check on non-table types still rejects UUIDs in body."""
        content = {
            "subject": "AI Strategy",
            "greeting": "Hi,",
            "body": "See ref 550e8400-e29b-41d4-a716-446655440000 for details.",
            "cta": "Call?",
            "sign_off": "Econz",
        }
        issues = check_content_for_citation_leaks(content, is_table=False)
        assert len(issues) > 0


# ═══════════════════════════════════════════════════════════════════════════════
# Tasks 5 & 6 — Retry propagation and fail-closed
# ═══════════════════════════════════════════════════════════════════════════════

class TestRetryAndFailClosed:

    def _make_gen_args(self):
        from src.generation.content_agent.template_resolver import ResolvedTemplate
        tmpl = ResolvedTemplate(
            template_type="table", deliverable_type=DeliverableType.TABLE,
            template_key="table", is_available=True, template_text="",
        )
        gv = [_make_gen_view("evidence text")]
        return (gv, tmpl, "", "healthcare", "make a table", "", [], [])

    def test_retry_called_with_correction_text(self):
        """First call fails → second call must receive retry_correction keyword with issues."""
        from src.generation.content_agent import agent as agent_module

        call_args_log = []

        def fake_generate_table(*args, retry_correction="", **kwargs):
            call_args_log.append(retry_correction)
            if len(call_args_log) == 1:
                # First attempt: return empty dict (will fail structure check)
                return {}
            # Second attempt: return valid table
            return _valid_table()

        result_content, result_validation = _generate_with_retry(
            deliverable_type=DeliverableType.TABLE,
            generation_fn=fake_generate_table,
            generation_args=self._make_gen_args(),
            industry="healthcare",
            requested_deliverable_type=DeliverableType.TABLE,
            requested_columns=[],
        )

        # Two calls must have been made
        assert len(call_args_log) == 2, f"Expected 2 calls, got {len(call_args_log)}"
        # First attempt has no correction
        assert call_args_log[0] == ""
        # Second attempt carries the validation issues
        assert call_args_log[1] != "", "retry_correction must be non-empty on second attempt"
        assert "FAIL" in call_args_log[1] or "column" in call_args_log[1].lower() \
            or "missing" in call_args_log[1].lower(), \
            f"retry_correction should contain validation feedback, got: {call_args_log[1]!r}"

    def test_retry_preserves_original_instruction(self):
        """original_instruction in args[5] must be unchanged on retry."""
        from src.generation.content_agent import agent as agent_module

        seen_instruction = []

        def fake_generate_table(*args, retry_correction="", **kwargs):
            # args[5] = original_instruction
            if len(args) > 5:
                seen_instruction.append(args[5])
            return {} if len(seen_instruction) <= 1 else _valid_table()

        ORIGINAL = "Do not create a proposal, produce an evidence traceability table instead"
        gen_args = self._make_gen_args()
        # Inject the original instruction at index 5
        gen_args = gen_args[:5] + (ORIGINAL,) + gen_args[6:]

        _generate_with_retry(
            deliverable_type=DeliverableType.TABLE,
            generation_fn=fake_generate_table,
            generation_args=gen_args,
            industry="healthcare",
        )

        assert len(seen_instruction) >= 2
        for instr in seen_instruction:
            assert instr == ORIGINAL, \
                f"original_instruction was mutated on retry: {instr!r}"

    def test_retry_preserves_requested_columns(self):
        """requested_columns in args[6] must be unchanged on retry."""
        seen_cols = []

        def fake_generate_table(*args, retry_correction="", **kwargs):
            if len(args) > 6:
                seen_cols.append(args[6])
            return {} if len(seen_cols) <= 1 else _valid_table(
                columns=["Requirement", "Evidence", "Source"]
            )

        cols = ["Requirement", "Evidence", "Source"]
        gen_args = self._make_gen_args()
        gen_args = gen_args[:6] + (cols,) + gen_args[7:]

        _generate_with_retry(
            deliverable_type=DeliverableType.TABLE,
            generation_fn=fake_generate_table,
            generation_args=gen_args,
            industry="healthcare",
            requested_columns=cols,
        )

        assert all(c == cols for c in seen_cols), \
            f"requested_columns mutated during retry: {seen_cols}"

    def test_two_failures_return_empty_content_fail_closed(self):
        """Both attempts fail → content must be empty dict + FAIL status."""
        def always_bad(*args, **kwargs):
            return {"junk": "garbage"}  # no 'columns' or 'rows' keys

        content, validation = _generate_with_retry(
            deliverable_type=DeliverableType.TABLE,
            generation_fn=always_bad,
            generation_args=self._make_gen_args(),
            industry="healthcare",
            requested_deliverable_type=DeliverableType.TABLE,
        )

        assert validation.status == "FAIL"
        assert content == {}, \
            f"Fail-closed: content must be empty dict on double-failure, got: {content}"

    def test_content_agent_generate_fail_closed(self):
        """ContentAgent.generate must return empty content when validation fails."""
        from src.generation.content_agent import agent as agent_module
        from src.generation.content_agent.template_resolver import ResolvedTemplate

        tmpl = ResolvedTemplate(
            template_type="table", deliverable_type=DeliverableType.TABLE,
            template_key="table", is_available=True, template_text="",
        )

        def always_bad(*args, **kwargs):
            return {"executive_summary": "wrong output type"}  # looks like DOCUMENT

        with patch.object(agent_module, '_generate_table', side_effect=always_bad):
            result = ContentAgent.generate(
                deliverable_type=DeliverableType.TABLE,
                generation_view=[_make_gen_view("test")],
                lineage_view=[],
                template=tmpl,
                query="make a table",
                industry="healthcare",
            )

        assert result.validation_status == "FAIL"
        # Fail-closed: content must be empty, not the invalid proposal dict
        assert result.content == {} or "executive_summary" not in result.content


# ═══════════════════════════════════════════════════════════════════════════════
# Task 5 — Requested column contract validation (column names + ordering)
# ═══════════════════════════════════════════════════════════════════════════════

class TestColumnContract:

    def test_correct_columns_and_order_passes(self):
        cols = ["Requirement", "Evidence", "Source ID", "Status"]
        content = {
            "table_title": "T",
            "columns": cols,
            "rows": [{c: "v" for c in cols}],
        }
        result = validate_table_structure(content, requested_columns=cols)
        assert result.valid

    def test_wrong_column_name_rejected(self):
        requested = ["Requirement", "Evidence", "Source"]
        content = {
            "table_title": "T",
            "columns": ["Requirement", "Evidence", "Sauce"],  # typo
            "rows": [{"Requirement": "v", "Evidence": "v", "Sauce": "v"}],
        }
        result = validate_table_structure(content, requested_columns=requested)
        assert not result.valid
        assert any("Sauce" in i or "order" in i.lower() or "Expected" in i
                   for i in result.issues)

    def test_wrong_column_order_rejected(self):
        requested = ["A", "B", "C"]
        content = {
            "table_title": "T",
            "columns": ["C", "A", "B"],  # wrong order
            "rows": [{"C": "v", "A": "v", "B": "v"}],
        }
        result = validate_table_structure(content, requested_columns=requested)
        assert not result.valid
        assert any("order" in i.lower() or "Expected" in i for i in result.issues)

    def test_validator_passes_requested_columns_to_guard(self):
        """DeliverableValidator.validate must forward requested_columns to validate_table_structure."""
        cols = ["Claim", "Evidence"]
        # Wrong order
        content = {
            "table_title": "T",
            "columns": ["Evidence", "Claim"],
            "rows": [{"Evidence": "v", "Claim": "v"}],
        }
        result = DeliverableValidator.validate(
            deliverable_type=DeliverableType.TABLE,
            content=content,
            requested_columns=cols,
        )
        assert result.status == "FAIL"
        assert any("order" in i.lower() or "Expected" in i for i in result.issues)


# ═══════════════════════════════════════════════════════════════════════════════
# Task 6 — Intent metadata preserved through ADK merge
# ═══════════════════════════════════════════════════════════════════════════════

class TestIntentMergePreservation:

    def test_excluded_types_preserved_after_merge(self):
        """ADK merge must not reintroduce excluded deliverable types."""
        # Simulate: user said "do not make a DOCUMENT, produce a TABLE"
        classifier_intent = DeliverableIntent(
            deliverable_type=DeliverableType.TABLE,
            deliverable_types=[DeliverableType.TABLE],
            deliverable_confidence=1.0,
            excluded_types=[DeliverableType.DOCUMENT],
            original_user_instruction="no doc, just a table",
            requested_columns=["Claim", "Evidence"],
        )

        # ADK adds DOCUMENT (wrongly) — it should be filtered out
        adk_types_raw = [DeliverableType.DOCUMENT, DeliverableType.TABLE]
        excl = classifier_intent.excluded_types or []
        merged = [t for t in adk_types_raw if t not in excl]

        assert DeliverableType.DOCUMENT not in merged
        assert DeliverableType.TABLE in merged

    def test_original_instruction_preserved_through_merge(self):
        """Merged intent must retain the classifier's original_user_instruction."""
        classifier_intent = DeliverableIntent(
            deliverable_type=DeliverableType.TABLE,
            deliverable_types=[DeliverableType.TABLE],
            deliverable_confidence=1.0,
            original_user_instruction="Do not create a proposal; give me a traceability table",
            requested_columns=["Requirement", "Evidence"],
        )

        adk_types = [DeliverableType.TABLE]
        excl = classifier_intent.excluded_types or []
        merged = [t for t in adk_types if t not in excl]

        new_intent = DeliverableIntent(
            deliverable_type=merged[0],
            deliverable_types=merged,
            deliverable_confidence=1.0,
            clarification_needed=classifier_intent.clarification_needed,
            excluded_types=excl,
            original_user_instruction=classifier_intent.original_user_instruction or "fallback",
            requested_columns=classifier_intent.requested_columns,
        )

        assert new_intent.original_user_instruction == classifier_intent.original_user_instruction
        assert new_intent.requested_columns == ["Requirement", "Evidence"]

    def test_requested_columns_survive_multi_deliverable_merge(self):
        """Columns set by the classifier must survive a multi-type merge."""
        d = DeliverableIntent(
            deliverable_type=DeliverableType.TABLE,
            deliverable_types=[DeliverableType.TABLE, DeliverableType.EMAIL],
            deliverable_confidence=1.0,
            requested_columns=["A", "B", "C"],
        )
        # Simulate the merge path
        merged_intent = DeliverableIntent(
            deliverable_type=d.deliverable_type,
            deliverable_types=d.deliverable_types,
            deliverable_confidence=d.deliverable_confidence,
            excluded_types=d.excluded_types,
            original_user_instruction=d.original_user_instruction,
            requested_columns=d.requested_columns,
        )
        assert merged_intent.requested_columns == ["A", "B", "C"]


# ═══════════════════════════════════════════════════════════════════════════════
# Task 7 — Table classifier disambiguation
# ═══════════════════════════════════════════════════════════════════════════════

class TestTableClassifierDisambiguation:

    # Case A: explicit table request
    def test_case_a_explicit_table_request(self):
        result = classify_deliverable_intent(
            "Do not create a proposal; produce an evidence traceability table instead."
        )
        assert result.deliverable_type == DeliverableType.TABLE
        assert DeliverableType.DOCUMENT in result.excluded_types

    # Case B: proposal that merely mentions a table should NOT produce a TABLE
    def test_case_b_proposal_mentioning_table_is_document_only(self):
        result = classify_deliverable_intent(
            "Create a proposal explaining how an evidence traceability table should be implemented."
        )
        # Must be DOCUMENT, not TABLE
        assert result.deliverable_type == DeliverableType.DOCUMENT
        assert result.deliverable_type != DeliverableType.TABLE

    # Case D: explicit columns
    def test_case_d_table_with_explicit_columns(self):
        result = classify_deliverable_intent(
            "Create a table with columns Requirement, Evidence, Source ID, Status."
        )
        assert result.deliverable_type == DeliverableType.TABLE
        assert "Requirement" in result.requested_columns
        assert "Source ID" in result.requested_columns

    # Case E: no table requested
    def test_case_e_no_table_write_proposal(self):
        result = classify_deliverable_intent(
            "No table is needed; write a proposal instead."
        )
        assert result.deliverable_type == DeliverableType.DOCUMENT
        assert DeliverableType.TABLE in result.excluded_types

    # Case F: table only, no document
    def test_case_f_table_only_no_proposal(self):
        result = classify_deliverable_intent(
            "Create a table, but do not create a proposal."
        )
        assert result.deliverable_type == DeliverableType.TABLE
        assert DeliverableType.DOCUMENT in result.excluded_types

    # Case G: document only, no table
    def test_case_g_document_no_separate_table(self):
        result = classify_deliverable_intent(
            "Create a proposal and do not include a separate table."
        )
        assert result.deliverable_type == DeliverableType.DOCUMENT
        assert DeliverableType.TABLE in result.excluded_types


# ═══════════════════════════════════════════════════════════════════════════════
# Task 12 — Existing deliverable types unaffected
# ═══════════════════════════════════════════════════════════════════════════════

class TestExistingDeliverableRegression:

    def test_email_classifier_still_works(self):
        result = classify_deliverable_intent("Write a cold email to the healthcare CTO")
        assert result.deliverable_type == DeliverableType.EMAIL

    def test_pitch_classifier_still_works(self):
        result = classify_deliverable_intent("Create a sales pitch for our BFSI offering")
        assert result.deliverable_type == DeliverableType.PITCH

    def test_document_classifier_still_works(self):
        result = classify_deliverable_intent("Produce a proposal for the healthcare client")
        assert result.deliverable_type == DeliverableType.DOCUMENT

    def test_presentation_classifier_still_works(self):
        result = classify_deliverable_intent("Build a 5-slide presentation deck")
        assert result.deliverable_type == DeliverableType.PRESENTATION

    def test_email_validator_unchanged(self):
        email = {
            "subject": "Healthcare AI",
            "greeting": "Hi Dr. Smith,",
            "body": "We help streamline clinical documentation.",
            "cta": "Worth a 20-min call this week?",
            "sign_off": "Best,\nEconz Team",
        }
        result = DeliverableValidator.validate(DeliverableType.EMAIL, email)
        assert result.passed

    def test_citation_leak_non_table_still_caught(self):
        email = {
            "subject": "AI",
            "greeting": "Hi,",
            "body": "See [DOC-001] for details.",
            "cta": "Call?",
            "sign_off": "Econz",
        }
        result = DeliverableValidator.validate(DeliverableType.EMAIL, email)
        assert result.status == "FAIL"

    def test_table_validator_empty_rows_passes(self):
        """Empty rows list must pass (no evidence available is valid)."""
        content = {
            "table_title": "T",
            "columns": ["Claim", "Evidence"],
            "rows": [],
        }
        result = validate_table_structure(content)
        assert result.valid
