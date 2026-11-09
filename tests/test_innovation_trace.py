"""
tests/test_innovation_trace.py

Comprehensive tests for Module 9: Innovation Observability & Explainability.

Verifies:
1. Trace can be constructed from existing pipeline outputs.
2. User request is preserved.
3. Intent is preserved.
4. Retrieval verdict is preserved.
5. Source document IDs are preserved.
6. Grounded capabilities are preserved.
7. All innovation candidates are traceable.
8. Rejected candidates remain visible.
9. Novelty results are preserved.
10. Grounding results are preserved.
11. Candidate selection ranking is preserved.
12. Primary candidate is correctly identified.
13. Alternatives are correctly identified.
14. Final generation mode is recorded.
15. Deterministic fallback is represented.
16. Claim categories remain distinct (SOURCE FACT, DOMAIN KNOWLEDGE, PROPOSED IDEA, ASSUMPTION, UNSUPPORTED CLAIM).
17. Unsupported claims remain visible.
18. Source-to-capability traceability is preserved.
19. No additional LLM call is required for tracing.
20. Missing optional fields do not crash tracing.
21. Developer debug formatter produces human-readable output.
"""

import os
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from src.generation.innovation_trace import (
    ClaimType,
    ClaimTrace,
    FinalPitchClaimAudit,
    RetrievalSummary,
    EvidenceSummary,
    CandidateTraceItem,
    CandidateSelectionTrace,
    FinalGenerationSummary,
    InnovationTrace,
    audit_final_pitch_claims,
    build_innovation_trace,
    format_innovation_trace,
)
from src.generation.innovation_engine import InnovationCandidate
from src.generation.novelty_checker import NoveltyResult, NoveltyClassification
from src.generation.grounding_validator import GroundingValidationResult, CitationMismatch
from src.generation.candidate_selector import (
    CandidateSelectionResult,
    SelectedCandidate,
    RejectedCandidate,
)
from src.generation.generator import (
    generate,
    build_synthesis_output_from_candidate_selection,
    GenerationResult,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_candidates() -> list[InnovationCandidate]:
    return [
        InnovationCandidate(
            idea_title="Real-Time Liquidity Velocity Sentinel",
            target_industry="commercial_banking",
            business_problem="Corporate relationship managers lack real-time visibility into account velocity shifts.",
            proposed_solution="Deploys real-time transaction streaming architecture to detect liquidity anomalies.",
            target_user_or_buyer="VP of Commercial Treasury",
            workflow_description="Streams incoming ledger events -> calculates 15-minute velocity variance.",
            source_capabilities=["Real-Time Transaction Stream Analysis", "Automated Posture Webhooks"],
            source_doc_ids=["FIN-001", "GW-002"],
            domain_reasoning=["Corporate treasuries alter payment velocity before credit expansion."],
            novelty_rationale="Adapts fraud stream detection mechanisms into relationship intelligence.",
            assumptions=["Core banking core provides Kafka/webhook event feeds."],
            creative_inferences=["Velocity variance algorithms can be tuned to detect liquidity stress."],
        ),
        InnovationCandidate(
            idea_title="Automated Regulatory Audit Ledger",
            target_industry="commercial_banking",
            business_problem="Manual compliance gathering takes 3 weeks per audit cycle.",
            proposed_solution="Continuous compliance indexing across all transactional metadata streams.",
            target_user_or_buyer="Chief Compliance Officer",
            source_capabilities=["Automated Posture Webhooks"],
            source_doc_ids=["GW-002"],
            novelty_rationale="Extends governance webhooks to continuous regulatory archiving.",
            assumptions=["Archive cluster has write-once retention guarantees."],
        ),
        InnovationCandidate(
            idea_title="Generic Payment Fraud Dashboard",
            target_industry="commercial_banking",
            business_problem="Fraud detection needs monitoring.",
            proposed_solution="Standard fraud detection dashboard exactly like existing documentation.",
            target_user_or_buyer="Fraud Analyst",
            source_capabilities=["Real-Time Transaction Stream Analysis"],
            source_doc_ids=["FIN-001"],
            novelty_rationale="Essentially duplicates existing case study.",
        ),
    ]


@pytest.fixture
def sample_novelty_results(sample_candidates) -> list[NoveltyResult]:
    return [
        NoveltyResult(
            candidate_title=sample_candidates[0].idea_title,
            classification=NoveltyClassification.NEW,
            novelty_score=0.88,
            closest_source_doc_ids=["FIN-001"],
            reasoning="Novel corporate treasury liquidity use case.",
            what_is_same="Streaming architecture.",
            what_is_different="Liquidity stress detection vs fraud.",
            should_continue=True,
        ),
        NoveltyResult(
            candidate_title=sample_candidates[1].idea_title,
            classification=NoveltyClassification.EXTENDED,
            novelty_score=0.72,
            closest_source_doc_ids=["GW-002"],
            reasoning="Extends audit logging to continuous indexing.",
            what_is_same="Webhook infrastructure.",
            what_is_different="Audit compliance target.",
            should_continue=True,
        ),
        NoveltyResult(
            candidate_title=sample_candidates[2].idea_title,
            classification=NoveltyClassification.REPHRASED,
            novelty_score=0.25,
            closest_source_doc_ids=["FIN-001"],
            reasoning="Direct duplicate of FIN-001 fraud monitoring.",
            what_is_same="Everything is identical to FIN-001.",
            what_is_different="None.",
            should_continue=False,
        ),
    ]


@pytest.fixture
def sample_grounding_validations(sample_candidates) -> list[GroundingValidationResult]:
    return [
        GroundingValidationResult(
            candidate_title=sample_candidates[0].idea_title,
            overall_status="grounded_innovation",
            grounding_score=0.94,
            safe_to_generate=True,
            reasoning="Grounded in FIN-001 and GW-002.",
        ),
        GroundingValidationResult(
            candidate_title=sample_candidates[1].idea_title,
            overall_status="grounded_innovation",
            grounding_score=0.89,
            safe_to_generate=True,
            reasoning="Grounded in GW-002.",
        ),
        GroundingValidationResult(
            candidate_title=sample_candidates[2].idea_title,
            overall_status="grounded_innovation",
            grounding_score=0.95,
            safe_to_generate=True,
            reasoning="Grounded but not novel.",
        ),
    ]


@pytest.fixture
def sample_candidate_selection(
    sample_candidates,
    sample_novelty_results,
    sample_grounding_validations,
) -> CandidateSelectionResult:
    prim = SelectedCandidate(
        candidate=sample_candidates[0],
        novelty=sample_novelty_results[0],
        grounding=sample_grounding_validations[0],
        selection_score=0.91,
        relevance_score=0.92,
        business_value_score=0.88,
        plausibility_score=0.90,
        selection_reason="Highest composite value and strong novel application.",
    )
    alt = SelectedCandidate(
        candidate=sample_candidates[1],
        novelty=sample_novelty_results[1],
        grounding=sample_grounding_validations[1],
        selection_score=0.80,
        relevance_score=0.82,
        business_value_score=0.81,
        plausibility_score=0.85,
        selection_reason="Strong secondary regulatory angle.",
    )
    rej = RejectedCandidate(
        candidate_title=sample_candidates[2].idea_title,
        rejection_reason="Novelty score below threshold (0.25 - REPHRASED_EXISTING).",
        composite_score=0.45,
        grounding_score=0.95,
        novelty_score=0.25,
    )
    return CandidateSelectionResult(
        primary_candidate=prim,
        alternative_candidates=[alt],
        rejected_candidates=[rej],
        selection_summary="Selected 1 primary, 1 alternative, rejected 1 un-novel candidate.",
        total_candidates_evaluated=3,
    )


@pytest.fixture
def sample_output_dict(sample_candidate_selection) -> dict:
    synth = build_synthesis_output_from_candidate_selection(
        candidate_selection=sample_candidate_selection.model_dump(),
        user_query="Innovate banking liquidity workflow",
    )
    return synth.model_dump()


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_trace_constructed_from_pipeline_outputs(
    sample_candidates,
    sample_novelty_results,
    sample_grounding_validations,
    sample_candidate_selection,
    sample_output_dict,
):
    """1. Trace can be constructed from existing pipeline outputs."""
    trace = build_innovation_trace(
        user_query="Innovate banking liquidity workflow",
        output_type="synthesis",
        output_dict=sample_output_dict,
        sources=["FIN-001", "GW-002"],
        retrieval_verdict="MATCH",
        topic_cluster_count=2,
        structured_evidence=[{"econz_capabilities": [{"name": "Real-Time Streaming"}]}],
        capability_map={"capabilities": [{"name": "Real-Time Transaction Stream Analysis"}]},
        innovation_candidates=[c.model_dump() for c in sample_candidates],
        novelty_results=[n.model_dump() for n in sample_novelty_results],
        grounding_validations=[g.model_dump() for g in sample_grounding_validations],
        candidate_selection=sample_candidate_selection.model_dump(),
        generation_mode="deterministic",
    )

    assert isinstance(trace, InnovationTrace)
    assert trace.trace_id is not None
    assert trace.overall_status == "trace_completed"


def test_user_request_preserved(sample_output_dict):
    """2. User request is preserved."""
    user_query = "Find new banking applications for real-time streaming"
    trace = build_innovation_trace(
        user_query=user_query,
        output_type="synthesis",
        output_dict=sample_output_dict,
        sources=["FIN-001"],
    )
    assert trace.user_request == user_query


def test_intent_preserved(sample_output_dict):
    """3. Intent is preserved."""
    trace_synth = build_innovation_trace(
        user_query="Query",
        output_type="synthesis",
        output_dict=sample_output_dict,
        sources=["FIN-001"],
    )
    assert trace_synth.intent_type == "SYNTHESIS"

    trace_gen = build_innovation_trace(
        user_query="Query",
        output_type="generation",
        output_dict=sample_output_dict,
        sources=["FIN-001"],
    )
    assert trace_gen.intent_type == "GENERATE"


def test_retrieval_verdict_preserved(sample_output_dict):
    """4. Retrieval verdict is preserved."""
    trace = build_innovation_trace(
        user_query="Query",
        output_type="synthesis",
        output_dict=sample_output_dict,
        sources=["FIN-001", "GW-002"],
        retrieval_verdict="TOPIC_COVERED",
        topic_cluster_count=5,
    )
    assert trace.retrieval_summary.retrieval_verdict == "TOPIC_COVERED"
    assert trace.retrieval_summary.topic_cluster_count == 5
    assert trace.retrieval_summary.document_count == 2


def test_source_document_ids_preserved(sample_output_dict):
    """5. Source document IDs are preserved."""
    sources = ["FIN-001", "GW-002", "SEC-003"]
    trace = build_innovation_trace(
        user_query="Query",
        output_type="synthesis",
        output_dict=sample_output_dict,
        sources=sources,
    )
    for s in sources:
        assert s in trace.retrieval_summary.source_doc_ids
        assert s in trace.final_generation.source_doc_ids_used


def test_grounded_capabilities_preserved(sample_output_dict):
    """6. Grounded capabilities are preserved."""
    cap_map = {
        "capabilities": [
            {"name": "Streaming Event Processing"},
            {"name": "Anomaly Scoring Engine"},
        ],
        "business_problems": [{"name": "High Settlement Latency"}],
        "technical_mechanisms": [{"name": "Kafka Event Bus"}],
        "workflow_patterns": [{"name": "Real-Time Triage"}],
    }
    trace = build_innovation_trace(
        user_query="Query",
        output_type="synthesis",
        output_dict=sample_output_dict,
        sources=["FIN-001"],
        capability_map=cap_map,
    )
    assert "Streaming Event Processing" in trace.evidence_summary.grounded_capabilities
    assert "Anomaly Scoring Engine" in trace.evidence_summary.grounded_capabilities
    assert "High Settlement Latency" in trace.evidence_summary.grounded_business_problems
    assert "Kafka Event Bus" in trace.evidence_summary.technical_mechanisms
    assert "Real-Time Triage" in trace.evidence_summary.workflow_patterns


def test_all_innovation_candidates_traceable(
    sample_candidates,
    sample_output_dict,
):
    """7. All innovation candidates are traceable."""
    trace = build_innovation_trace(
        user_query="Query",
        output_type="synthesis",
        output_dict=sample_output_dict,
        sources=["FIN-001"],
        innovation_candidates=[c.model_dump() for c in sample_candidates],
    )
    assert len(trace.candidates) == 3
    titles = [c.idea_title for c in trace.candidates]
    assert "Real-Time Liquidity Velocity Sentinel" in titles
    assert "Automated Regulatory Audit Ledger" in titles
    assert "Generic Payment Fraud Dashboard" in titles


def test_rejected_candidates_remain_visible(
    sample_candidates,
    sample_novelty_results,
    sample_grounding_validations,
    sample_candidate_selection,
    sample_output_dict,
):
    """8. Rejected candidates remain visible with rejection reasons."""
    trace = build_innovation_trace(
        user_query="Query",
        output_type="synthesis",
        output_dict=sample_output_dict,
        sources=["FIN-001"],
        innovation_candidates=[c.model_dump() for c in sample_candidates],
        novelty_results=[n.model_dump() for n in sample_novelty_results],
        grounding_validations=[g.model_dump() for g in sample_grounding_validations],
        candidate_selection=sample_candidate_selection.model_dump(),
    )
    assert trace.candidate_selection.rejected_candidate_count == 1
    rejected_item = trace.candidate_selection.rejected_candidates[0]
    assert rejected_item["candidate_title"] == "Generic Payment Fraud Dashboard"
    assert "threshold" in rejected_item["rejection_reason"]

    # Also check candidate trace status
    cand_trace = next(c for c in trace.candidates if c.idea_title == "Generic Payment Fraud Dashboard")
    assert cand_trace.selection_status == "REJECTED"
    assert cand_trace.rejection_reason is not None


def test_novelty_results_preserved(
    sample_candidates,
    sample_novelty_results,
    sample_output_dict,
):
    """9. Novelty results are preserved."""
    trace = build_innovation_trace(
        user_query="Query",
        output_type="synthesis",
        output_dict=sample_output_dict,
        sources=["FIN-001"],
        innovation_candidates=[c.model_dump() for c in sample_candidates],
        novelty_results=[n.model_dump() for n in sample_novelty_results],
    )
    cand_1 = next(c for c in trace.candidates if c.idea_title == sample_candidates[0].idea_title)
    assert cand_1.novelty_classification == "NEW"
    assert cand_1.novelty_score == 0.88


def test_grounding_results_preserved(
    sample_candidates,
    sample_grounding_validations,
    sample_output_dict,
):
    """10. Grounding results are preserved."""
    trace = build_innovation_trace(
        user_query="Query",
        output_type="synthesis",
        output_dict=sample_output_dict,
        sources=["FIN-001"],
        innovation_candidates=[c.model_dump() for c in sample_candidates],
        grounding_validations=[g.model_dump() for g in sample_grounding_validations],
    )
    cand_1 = next(c for c in trace.candidates if c.idea_title == sample_candidates[0].idea_title)
    assert cand_1.grounding_score == 0.94


def test_candidate_selection_ranking_preserved(
    sample_candidates,
    sample_candidate_selection,
    sample_output_dict,
):
    """11. Candidate selection ranking is preserved."""
    trace = build_innovation_trace(
        user_query="Query",
        output_type="synthesis",
        output_dict=sample_output_dict,
        sources=["FIN-001"],
        innovation_candidates=[c.model_dump() for c in sample_candidates],
        candidate_selection=sample_candidate_selection.model_dump(),
    )
    assert trace.candidate_selection.total_evaluated == 3
    assert trace.candidate_selection.total_selected == 2
    assert trace.candidate_selection.primary_selection_score == 0.91


def test_primary_candidate_correctly_identified(
    sample_candidates,
    sample_candidate_selection,
    sample_output_dict,
):
    """12. Primary candidate is correctly identified."""
    trace = build_innovation_trace(
        user_query="Query",
        output_type="synthesis",
        output_dict=sample_output_dict,
        sources=["FIN-001"],
        innovation_candidates=[c.model_dump() for c in sample_candidates],
        candidate_selection=sample_candidate_selection.model_dump(),
    )
    assert trace.candidate_selection.primary_candidate_title == "Real-Time Liquidity Velocity Sentinel"
    prim_trace = next(c for c in trace.candidates if c.idea_title == "Real-Time Liquidity Velocity Sentinel")
    assert prim_trace.selection_status == "PRIMARY"
    assert prim_trace.selection_reason is not None


def test_alternatives_correctly_identified(
    sample_candidates,
    sample_candidate_selection,
    sample_output_dict,
):
    """13. Alternatives are correctly identified."""
    trace = build_innovation_trace(
        user_query="Query",
        output_type="synthesis",
        output_dict=sample_output_dict,
        sources=["FIN-001"],
        innovation_candidates=[c.model_dump() for c in sample_candidates],
        candidate_selection=sample_candidate_selection.model_dump(),
    )
    assert "Automated Regulatory Audit Ledger" in trace.candidate_selection.alternative_candidate_titles
    alt_trace = next(c for c in trace.candidates if c.idea_title == "Automated Regulatory Audit Ledger")
    assert alt_trace.selection_status == "ALTERNATIVE"


def test_final_generation_mode_recorded(sample_output_dict):
    """14. Final generation mode is recorded."""
    trace_llm = build_innovation_trace(
        user_query="Query",
        output_type="synthesis",
        output_dict=sample_output_dict,
        sources=["FIN-001"],
        generation_mode="llm",
    )
    assert trace_llm.final_generation.generation_mode == "llm"

    trace_det = build_innovation_trace(
        user_query="Query",
        output_type="synthesis",
        output_dict=sample_output_dict,
        sources=["FIN-001"],
        generation_mode="deterministic",
    )
    assert trace_det.final_generation.generation_mode == "deterministic"


def test_deterministic_fallback_represented(sample_candidate_selection):
    """15. Deterministic fallback is represented via generator."""
    # Ensure GEMINI_API_KEY is unset to force deterministic fallback
    with patch.dict(os.environ, {}, clear=True):
        res = generate(
            user_query="Build banking pitch",
            system_prompt="",
            user_prompt="",
            output_type="synthesis",
            source_doc_ids=["FIN-001", "GW-002"],
            candidate_selection=sample_candidate_selection.model_dump(),
        )
        assert res.innovation_trace is not None
        trace = InnovationTrace(**res.innovation_trace)
        assert trace.final_generation.generation_mode == "deterministic"
        assert trace.candidate_selection.primary_candidate_title == "Real-Time Liquidity Velocity Sentinel"


def test_claim_categories_remain_distinct(sample_output_dict):
    """16. Claim categories remain distinct and do not collapse."""
    audit = audit_final_pitch_claims(sample_output_dict)
    
    types_found = {c.claim_type for c in audit.claims}
    # Should find verified source claims, domain reasoning, proposed ideas, assumptions
    assert ClaimType.VERIFIED_SOURCE_CLAIM in types_found
    assert ClaimType.DOMAIN_REASONING in types_found
    assert ClaimType.PROPOSED_IDEA in types_found
    assert ClaimType.ASSUMPTION in types_found
    
    # Verify PROPOSED_IDEA does not have attached source doc IDs
    proposed_claims = [c for c in audit.claims if c.claim_type == ClaimType.PROPOSED_IDEA]
    for pc in proposed_claims:
        assert len(pc.source_doc_ids) == 0, "Proposed idea must not falsely claim source citations"


def test_unsupported_claims_remain_visible(sample_candidate_selection):
    """17. Unsupported claims remain visible and are flagged."""
    output_dict = {
        "idea_title": "Fake Metric Solution",
        "business_problem": "General problem",
        "new_use_case_description": "Solution idea",
        "source_building_blocks": [{"doc_id": "FIN-001", "fact_used": "Streaming"}],
        "flagged_extrapolations": ["Guarantees 99.99% fraud elimination with zero false positives"],
    }
    grounding_data = [
        {
            "candidate_title": "Real-Time Liquidity Velocity Sentinel",
            "unsupported_econz_claims": ["Proprietary quantum ledger"],
            "unsupported_metrics": ["Guaranteed 500% ROI"],
            "citation_mismatches": [{"claimed_capability": "Quantum ledger", "cited_doc_id": "FIN-001"}],
        }
    ]

    audit = audit_final_pitch_claims(
        output_dict=output_dict,
        candidate_selection_data=sample_candidate_selection.model_dump(),
        grounding_data=grounding_data,
    )

    assert audit.has_unsupported_claims is True
    assert audit.unsupported_claim_count >= 3
    unsupported_texts = [c.claim_text for c in audit.claims if c.claim_type == ClaimType.UNSUPPORTED_CLAIM]
    assert any("99.99%" in t for t in unsupported_texts)
    assert any("quantum" in t.lower() for t in unsupported_texts)
    assert any("500% ROI" in t for t in unsupported_texts)


def test_source_to_capability_traceability_preserved(sample_output_dict):
    """18. Source-to-capability traceability is preserved."""
    audit = audit_final_pitch_claims(sample_output_dict)
    verified = [c for c in audit.claims if c.claim_type == ClaimType.VERIFIED_SOURCE_CLAIM]
    assert len(verified) > 0
    for v in verified:
        assert len(v.source_doc_ids) > 0
        assert v.grounded_capability is not None
        assert "Econz capability:" in v.claim_text


def test_no_additional_llm_call_required_for_tracing(
    sample_candidate_selection,
    sample_output_dict,
):
    """19. No additional LLM call is required for tracing."""
    with patch("src.utils.gemini_client.get_gemini_client") as mock_get_client:
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client

        # build_innovation_trace does not invoke Gemini
        trace = build_innovation_trace(
            user_query="Query",
            output_type="synthesis",
            output_dict=sample_output_dict,
            sources=["FIN-001"],
            candidate_selection=sample_candidate_selection.model_dump(),
        )

        mock_client.models.generate_content.assert_not_called()
        assert trace is not None


def test_missing_optional_fields_do_not_crash_tracing():
    """20. Missing optional fields do not crash tracing."""
    # Completely empty output dict and None for all optional parameters
    trace = build_innovation_trace(
        user_query="Sparse Query",
        output_type="synthesis",
        output_dict={},
        sources=[],
        retrieval_verdict="NO_MATCH",
        topic_cluster_count=0,
        structured_evidence=None,
        capability_map=None,
        innovation_candidates=None,
        novelty_results=None,
        grounding_validations=None,
        candidate_selection=None,
        company_context=None,
        error="Simulation error",
        generation_mode="deterministic",
    )

    assert trace.overall_status == "error"
    assert trace.final_generation.error == "Simulation error"
    assert trace.retrieval_summary.document_count == 0
    assert len(trace.candidates) == 0
    assert trace.claim_audit.has_unsupported_claims is False


def test_developer_debug_formatter_output(
    sample_candidates,
    sample_novelty_results,
    sample_grounding_validations,
    sample_candidate_selection,
    sample_output_dict,
):
    """21. Developer debug view formatter produces informative representation."""
    trace = build_innovation_trace(
        user_query="Innovate banking liquidity workflow",
        output_type="synthesis",
        output_dict=sample_output_dict,
        sources=["FIN-001", "GW-002"],
        retrieval_verdict="MATCH",
        topic_cluster_count=2,
        structured_evidence=[{"econz_capabilities": [{"name": "Real-Time Streaming"}]}],
        capability_map={"capabilities": [{"name": "Real-Time Transaction Stream Analysis"}]},
        innovation_candidates=[c.model_dump() for c in sample_candidates],
        novelty_results=[n.model_dump() for n in sample_novelty_results],
        grounding_validations=[g.model_dump() for g in sample_grounding_validations],
        candidate_selection=sample_candidate_selection.model_dump(),
        generation_mode="deterministic",
    )

    formatted = format_innovation_trace(trace)
    assert "INNOVATION OBSERVABILITY TRACE" in formatted
    assert "Innovate banking liquidity workflow" in formatted
    assert "Real-Time Liquidity Velocity Sentinel" in formatted
    assert "Status: PRIMARY" in formatted
    assert "Status: ALTERNATIVE" in formatted
    assert "Status: REJECTED" in formatted
    assert "Final Claim Audit:" in formatted
