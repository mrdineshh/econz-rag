"""
tests/test_response_normalizer.py

Unit tests for ResponseNormalizer & Sanitization Layer.
Verifies clean ChatGPT/Gemini conversational formatting and complete provenance capture.
"""

from src.generation.response_normalizer import (
    sanitize_prose,
    parse_summary_sections_text,
    build_evidence_drawer,
    normalize_response,
    STATUS_BADGE_MAP,
)
from src.generation.response_schema import UnifiedResponse


def test_sanitize_prose_removes_internal_tags_and_captures_audit():
    raw_text = (
        "Problem: Legacy payment pipelines experience high reconciliation delays [FIN-002]. "
        "Solution: We implement sub-100ms real-time transaction scoring [Domain pattern: FIN-001, FIN-003]. "
        "Why it's different: Adapted architecture for cloud streaming [Adapted from: CLD-001 (cloud) -> healthcare]. "
        "Proof point: Directional improvement in fraud detection [Generated] [unverified].\n"
        "STATUS: TOPIC-INFORMED DRAFT — recommend review before export."
    )

    clean_text, audit_claims = sanitize_prose(raw_text)

    # Verify all internal markers are removed from clean text
    assert "[FIN-002]" not in clean_text
    assert "[Domain pattern" not in clean_text
    assert "[Adapted from" not in clean_text
    assert "[Generated]" not in clean_text
    assert "[unverified]" not in clean_text
    assert "STATUS:" not in clean_text

    # Verify clean text is readable and punctuation is seamless
    assert "reconciliation delays." in clean_text
    assert "real-time transaction scoring." in clean_text

    # Verify audit claims captured the provenance
    doc_ids_captured = set()
    tag_types_captured = set()
    for claim in audit_claims:
        doc_ids_captured.update(claim.source_doc_ids)
        tag_types_captured.add(claim.tag_type)

    assert "FIN-002" in doc_ids_captured
    assert "FIN-001" in doc_ids_captured
    assert "FIN-003" in doc_ids_captured
    assert "CLD-001" in doc_ids_captured
    assert "pattern" in tag_types_captured
    assert "adapted" in tag_types_captured
    assert "generated" in tag_types_captured
    assert "unverified" in tag_types_captured


def test_sanitize_prose_preserves_non_tag_brackets():
    raw_text = "The system handles [1] priority queues with 99.9% uptime (within SLA [tier 1])."
    clean_text, _ = sanitize_prose(raw_text)
    assert "[1]" in clean_text
    assert "[tier 1]" in clean_text


def test_status_badge_mapping():
    assert STATUS_BADGE_MAP["MATCH"] == "Evidence-backed"
    assert STATUS_BADGE_MAP["verified"] == "Evidence-backed"
    assert STATUS_BADGE_MAP["TOPIC_COVERED"] == "Adapted from related capabilities"
    assert STATUS_BADGE_MAP["topic_informed"] == "Adapted from related capabilities"
    assert STATUS_BADGE_MAP["NO_MATCH"] == "Proposed application"
    assert STATUS_BADGE_MAP["unverified"] == "Proposed application"
    assert STATUS_BADGE_MAP["template_match"] == "Illustrative template match"


def test_normalize_chat_output():
    raw_output = {
        "chat_response": "We have 43 use cases across Fintech [FIN-001] and Cloud Transformation [CLD-002]. How can I assist today?"
    }
    unified = normalize_response(
        raw_output=raw_output,
        output_type="chat",
        sources=["FIN-001", "CLD-002"],
        related_files=[
            {"doc_id": "FIN-001", "filename": "fintech_fraud.pdf", "industry": "fintech", "score": 0.95},
            {"doc_id": "CLD-002", "filename": "cloud_modernization.pdf", "industry": "cloud", "score": 0.88},
        ],
        retrieval_verdict="MATCH",
    )

    assert isinstance(unified, UnifiedResponse)
    assert "[FIN-001]" not in unified.user_facing.formatted_markdown
    assert "[CLD-002]" not in unified.user_facing.formatted_markdown
    assert "Fintech and Cloud Transformation." in unified.user_facing.formatted_markdown
    assert unified.user_facing.status_badge == "Evidence-backed"
    assert len(unified.provenance.evidence_drawer) == 2


def test_normalize_synthesis_output():
    raw_output = {
        "idea_title": "Autonomous Trade Reconciliation Agent [FIN-001]",
        "rationale": "Combines sub-100ms stream scoring with automated document verification [FIN-001][GW-003].",
        "new_use_case_description": "An autonomous agent that monitors financial streams and notifies operations.",
        "source_building_blocks": [
            {"doc_id": "FIN-001", "fact_used": "Real-time streaming scoring"},
            {"doc_id": "GW-003", "fact_used": "Automated security alerts"},
        ],
        "overall_status": "grounded_synthesis",
    }
    unified = normalize_response(
        raw_output=raw_output,
        output_type="synthesis",
        sources=["FIN-001", "GW-003"],
        related_files=[
            {"doc_id": "FIN-001", "filename": "fintech_fraud.pdf", "industry": "fintech", "score": 0.95},
            {"doc_id": "GW-003", "filename": "workspace_alerts.pdf", "industry": "google_workspace", "score": 0.90},
        ],
        retrieval_verdict="MATCH",
    )

    assert unified.user_facing.title == "Autonomous Trade Reconciliation Agent"
    assert "[FIN-001]" not in unified.user_facing.formatted_markdown
    assert "[GW-003]" not in unified.user_facing.formatted_markdown
    assert unified.user_facing.status_badge == "Adapted from related capabilities"
    assert len(unified.provenance.evidence_drawer) == 2


def test_normalize_generation_output_with_email():
    raw_output = {
        "matched_source_label": "Matched FIN-002 · Fraud Detection",
        "one_slide_summary": {
            "title": "Real-Time Payment Security [FIN-002]",
            "body": "Problem: Payment fraud causes severe losses. Solution: We deploy real-time ML [FIN-002]. Why it's different: Sub-100ms evaluation. Proof point: 40% reduction in false positives [FIN-002].",
            "citation": "FIN-002",
        },
        "email_draft": {
            "subject": "Strengthening Payment Security [FIN-002]",
            "intro": "Hi team, given your scale in payments...",
            "main_content": "We deploy real-time anomaly detection [FIN-002] to reduce friction.",
            "closing": "Would you be open to a 15-minute call?",
        },
        "overall_status": "verified",
    }
    unified = normalize_response(
        raw_output=raw_output,
        output_type="email",
        sources=["FIN-002"],
        related_files=[
            {"doc_id": "FIN-002", "filename": "fintech_payment_security.pdf", "industry": "fintech", "score": 0.92},
        ],
        retrieval_verdict="MATCH",
    )

    # Check clean user-facing output
    assert "[FIN-002]" not in unified.user_facing.formatted_markdown
    assert unified.user_facing.title == "Real-Time Payment Security"
    assert unified.user_facing.email_draft is not None
    assert "[FIN-002]" not in unified.user_facing.email_draft.subject
    assert "[FIN-002]" not in unified.user_facing.email_draft.main_content

    # Check provenance
    assert "FIN-002" in unified.provenance.source_doc_ids
    assert unified.user_facing.status_badge == "Evidence-backed"
