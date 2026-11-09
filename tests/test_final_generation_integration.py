"""
tests/test_final_generation_integration.py

Comprehensive tests for Module 7: Final Generation Integration.

Validates the full chain connecting Candidate Selector (Module 6) to the Final Generator:
1. Selected primary candidate reaches final generation.
2. Final generator uses the selected candidate rather than generating an unrelated concept.
3. Primary candidate title is preserved.
4. Proposed solution remains consistent with selected candidate.
5. Grounded source capabilities are preserved.
6. source_doc_ids are preserved.
7. Novelty information is preserved.
8. Grounding information is preserved.
9. Assumptions remain assumptions (not converted to facts).
10. Unsupported Econz claims are not converted into facts.
11. Fake metrics/ROI are not introduced.
12. Fake customers/deployments are not introduced.
13. Fake certifications are not introduced.
14. Existing MATCH flow remains unchanged.
15. Existing TOPIC_COVERED flow remains unchanged.
16. Existing NO_MATCH flow remains unchanged.
17. Existing synthesis generation still works.
18. Final generation handles missing optional innovation metadata gracefully.
19. Deterministic/offline behavior does not crash without Gemini API key.
20. Backward compatibility with existing schemas and callers.
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from unittest.mock import patch, MagicMock

from src.generation.innovation_engine import InnovationCandidate, RequestContext
from src.generation.novelty_checker import NoveltyResult, NoveltyClassification
from src.generation.grounding_validator import GroundingValidationResult
from src.generation.candidate_selector import (
    SelectedCandidate,
    CandidateSelectionResult,
)
from src.generation.generator import (
    generate,
    build_synthesis_output_from_candidate_selection,
    SynthesisOutput,
    AlternativeUseCandidate,
    GenerationResult,
)
from src.generation.prompt_builder import (
    build_prompt,
    SYSTEM_PROMPT_SYNTHESIS,
    SYSTEM_PROMPT_WITH_EMAIL,
    SYSTEM_PROMPT_SUMMARY_ONLY,
    SYSTEM_PROMPT_TOPIC_INFORMED,
    SYSTEM_PROMPT_OUT_OF_DOMAIN,
)
from src.retrieval.retriever import RetrievalResult


# ── Test Fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture
def sample_candidate() -> InnovationCandidate:
    return InnovationCandidate(
        idea_title="Real-Time Liquidity Velocity Sentinel",
        target_industry="commercial_banking",
        business_problem="Corporate relationship managers lack real-time visibility into account velocity shifts before major cash movements.",
        proposed_solution="Deploys real-time transaction streaming architecture to detect liquidity anomalies and notify bankers via automated alerts.",
        target_user_or_buyer="VP of Commercial Treasury & Relationship Banking",
        workflow_description="Streams incoming ledger events -> calculates 15-minute velocity variance -> triggers Workspace webhooks for relationship managers.",
        source_capabilities=["Real-Time Transaction Stream Analysis", "Automated Posture Webhooks"],
        source_doc_ids=["FIN-001", "GW-002"],
        domain_reasoning=["Corporate treasuries alter payment velocity before expanding credit lines or insolvency."],
        novelty_rationale="Adapts fraud stream detection mechanisms into offensive relationship intelligence.",
        assumptions=["Core banking core provides Kafka/webhook event feeds with sub-second latency."],
        creative_inferences=["Velocity variance algorithms can be tuned to detect liquidity stress."],
    )


@pytest.fixture
def sample_novelty(sample_candidate) -> NoveltyResult:
    return NoveltyResult(
        candidate_title=sample_candidate.idea_title,
        classification=NoveltyClassification.NEW,
        novelty_score=0.88,
        closest_source_doc_ids=["FIN-001"],
        reasoning="Extends fraud transaction stream primitives to relationship liquidity monitoring.",
        what_is_same="Reuses event streaming and scoring architecture.",
        what_is_different="Applies velocity variance to corporate liquidity rather than payment fraud.",
        should_continue=True,
    )


@pytest.fixture
def sample_grounding(sample_candidate) -> GroundingValidationResult:
    return GroundingValidationResult(
        candidate_title=sample_candidate.idea_title,
        overall_status="grounded_innovation",
        grounding_score=0.92,
        safe_to_generate=True,
        reasoning="High grounding confidence with zero unsupported claims.",
    )


@pytest.fixture
def sample_alternative() -> InnovationCandidate:
    return InnovationCandidate(
        idea_title="Automated Regulatory Audit Ledger",
        target_industry="commercial_banking",
        business_problem="Manual compliance gathering takes 3 weeks per audit cycle.",
        proposed_solution="Continuous compliance indexing across all transactional metadata streams.",
        target_user_or_buyer="Chief Compliance Officer",
        source_capabilities=["Automated Posture Webhooks"],
        source_doc_ids=["GW-002"],
        novelty_rationale="Extends governance webhooks to continuous regulatory archiving.",
    )


@pytest.fixture
def sample_selection_result(
    sample_candidate,
    sample_novelty,
    sample_grounding,
    sample_alternative,
) -> CandidateSelectionResult:
    primary = SelectedCandidate(
        candidate=sample_candidate,
        novelty=sample_novelty,
        grounding=sample_grounding,
        selection_score=0.91,
        selection_reason="Highest grounding score with high relevance to commercial banking and clear workflow.",
        is_primary=True,
    )
    alt = SelectedCandidate(
        candidate=sample_alternative,
        novelty=NoveltyResult(
            candidate_title=sample_alternative.idea_title,
            classification=NoveltyClassification.ADAPTED,
            novelty_score=0.72,
            closest_source_doc_ids=["GW-002"],
            reasoning="Extends governance webhooks to compliance.",
            what_is_same="Reuses webhook architecture.",
            what_is_different="Focuses on compliance audit trail.",
            should_continue=True,
        ),
        grounding=GroundingValidationResult(
            candidate_title=sample_alternative.idea_title,
            overall_status="grounded_innovation",
            grounding_score=0.85,
            safe_to_generate=True,
            reasoning="Grounded in GW-002 webhooks.",
        ),
        selection_score=0.78,
        selection_reason="Diverse alternative addressing compliance rather than treasury operations.",
        is_primary=False,
    )
    return CandidateSelectionResult(
        selected_candidates=[primary, alt],
        primary_candidate=primary,
        alternative_candidates=[alt],
        rejected_candidates=[],
        total_evaluated=5,
        total_selected=2,
        overall_status="candidates_selected",
    )


@pytest.fixture
def mock_retrieval_result() -> RetrievalResult:
    chunks = [
        {
            "doc_id": "FIN-001",
            "filename": "fintech_fraud_detection.pdf",
            "industry": "fintech",
            "doc_type": "case_study",
            "text": "Econz provides real-time streaming transaction analysis with sub-100ms latency.",
            "rerank_score": 0.95,
        },
        {
            "doc_id": "GW-002",
            "filename": "workspace_governance.pdf",
            "industry": "google_workspace",
            "doc_type": "use_case",
            "text": "Automated security posture webhooks and access governance for Google Workspace.",
            "rerank_score": 0.88,
        },
    ]
    return RetrievalResult(query="innovative commercial banking solutions", chunks=chunks, context="")


# ── Module 7 Tests ────────────────────────────────────────────────────────────

def test_1_selected_primary_candidate_reaches_prompt(sample_selection_result, mock_retrieval_result):
    """Test 1: Primary candidate reaches prompt builder and is explicitly formatted."""
    sys_prompt, user_prompt = build_prompt(
        user_request="Innovate a commercial banking solution",
        retrieval_result=mock_retrieval_result,
        output_type="synthesis",
        intent_type="SYNTHESIS",
        candidate_selection=sample_selection_result.model_dump(),
    )
    assert sys_prompt == SYSTEM_PROMPT_SYNTHESIS
    assert "SELECTED INNOVATION CANDIDATE (AUTHORITATIVE SELECTION)" in user_prompt
    assert "Real-Time Liquidity Velocity Sentinel" in user_prompt


def test_2_final_generator_authoritative_rule_enforced(sample_selection_result, mock_retrieval_result):
    """Test 2: Prompt instructs LLM that the selected candidate is authoritative and must not be replaced."""
    _, user_prompt = build_prompt(
        user_request="Innovate a commercial banking solution",
        retrieval_result=mock_retrieval_result,
        output_type="synthesis",
        intent_type="SYNTHESIS",
        candidate_selection=sample_selection_result.model_dump(),
    )
    assert "Do NOT replace it with a different concept" in user_prompt
    assert "already approved by the novelty and grounding stages" in user_prompt


def test_3_primary_candidate_title_preserved(sample_selection_result):
    """Test 3: Primary candidate title is preserved in deterministic output."""
    output = build_synthesis_output_from_candidate_selection(
        candidate_selection=sample_selection_result.model_dump(),
        user_query="Commercial banking pitch",
    )
    assert output.idea_title == "Real-Time Liquidity Velocity Sentinel"
    assert output.one_slide_summary.title == "Real-Time Liquidity Velocity Sentinel"


def test_4_proposed_solution_consistent(sample_selection_result):
    """Test 4: Proposed solution and workflow remain consistent with selected candidate."""
    output = build_synthesis_output_from_candidate_selection(
        candidate_selection=sample_selection_result.model_dump(),
        user_query="Commercial banking pitch",
    )
    assert "real-time transaction streaming" in output.new_use_case_description.lower()
    assert output.business_problem == "Corporate relationship managers lack real-time visibility into account velocity shifts before major cash movements."
    assert output.target_industry == "commercial_banking"


def test_5_grounded_source_capabilities_preserved(sample_selection_result):
    """Test 5: Grounded source capabilities are mapped into source_building_blocks."""
    output = build_synthesis_output_from_candidate_selection(
        candidate_selection=sample_selection_result.model_dump(),
        user_query="Commercial banking pitch",
    )
    facts = [bb.fact_used for bb in output.source_building_blocks]
    assert "Real-Time Transaction Stream Analysis" in facts
    assert "Automated Posture Webhooks" in facts


def test_6_source_doc_ids_preserved(sample_selection_result):
    """Test 6: source_doc_ids (FIN-001, GW-002) are preserved in building blocks and citations."""
    output = build_synthesis_output_from_candidate_selection(
        candidate_selection=sample_selection_result.model_dump(),
        user_query="Commercial banking pitch",
    )
    doc_ids = {bb.doc_id for bb in output.source_building_blocks}
    assert "FIN-001" in doc_ids
    assert "GW-002" in doc_ids
    assert output.one_slide_summary.citation == "FIN-001"


def test_7_novelty_information_preserved(sample_selection_result):
    """Test 7: Novelty summary rationale is preserved in output."""
    output = build_synthesis_output_from_candidate_selection(
        candidate_selection=sample_selection_result.model_dump(),
        user_query="Commercial banking pitch",
    )
    assert output.novelty_rationale is not None
    assert "Extends fraud transaction stream primitives" in output.novelty_rationale


def test_8_grounding_information_preserved(sample_selection_result):
    """Test 8: Grounding status and overall_status are properly set."""
    output = build_synthesis_output_from_candidate_selection(
        candidate_selection=sample_selection_result.model_dump(),
        user_query="Commercial banking pitch",
    )
    assert output.overall_status == "grounded_synthesis"
    assert output.flagged_extrapolations == []
    assert output.one_slide_summary.verified is True


def test_9_assumptions_remain_assumptions(sample_selection_result):
    """Test 9: Assumptions are clearly preserved as assumptions, not converted to facts."""
    output = build_synthesis_output_from_candidate_selection(
        candidate_selection=sample_selection_result.model_dump(),
        user_query="Commercial banking pitch",
    )
    assert len(output.assumptions) == 1
    assert "Kafka/webhook event feeds" in output.assumptions[0]


def test_10_unsupported_econz_claims_not_in_output(sample_selection_result):
    """Test 10: Extrapolated unsupported claims do not appear in building blocks."""
    output = build_synthesis_output_from_candidate_selection(
        candidate_selection=sample_selection_result.model_dump(),
        user_query="Commercial banking pitch",
    )
    facts = " ".join(bb.fact_used for bb in output.source_building_blocks)
    assert "quantum computing" not in facts
    assert "autonomous trading" not in facts


def test_11_fake_metrics_and_roi_not_introduced(sample_selection_result):
    """Test 11: Fake ROI or fabricated numerical percentages are not introduced."""
    output = build_synthesis_output_from_candidate_selection(
        candidate_selection=sample_selection_result.model_dump(),
        user_query="Commercial banking pitch",
    )
    body = output.one_slide_summary.body
    # Ensure no fabricated ROI promises like "guaranteed 500% ROI" or "saves 99.9% cost"
    assert "500% roi" not in body.lower()
    assert "guaranteed" not in body.lower()


def test_12_fake_customers_not_introduced(sample_selection_result):
    """Test 12: Fabricated customer names are not injected into output."""
    output = build_synthesis_output_from_candidate_selection(
        candidate_selection=sample_selection_result.model_dump(),
        user_query="Commercial banking pitch",
    )
    full_text = output.new_use_case_description + " " + output.one_slide_summary.body
    assert "JPMorgan" not in full_text
    assert "Bank of America" not in full_text


def test_13_fake_certifications_not_introduced(sample_selection_result):
    """Test 13: Fake certifications (e.g. FedRAMP High, HIPAA Diamond) are not added."""
    output = build_synthesis_output_from_candidate_selection(
        candidate_selection=sample_selection_result.model_dump(),
        user_query="Commercial banking pitch",
    )
    full_text = output.new_use_case_description + " " + output.one_slide_summary.body
    assert "FedRAMP High" not in full_text
    assert "HIPAA Diamond" not in full_text


def test_14_existing_match_flow_unchanged(mock_retrieval_result):
    """Test 14: Standard MATCH deliverable prompt remains unchanged."""
    sys_prompt, user_prompt = build_prompt(
        user_request="draft a pitch for PayPal",
        retrieval_result=mock_retrieval_result,
        output_type="pitch",
        intent_type="GENERATE",
        company_name="PayPal",
    )
    assert sys_prompt == SYSTEM_PROMPT_SUMMARY_ONLY
    assert "TARGET COMPANY for PayPal" in user_prompt
    assert "=== RETRIEVED CONTEXT" in user_prompt


def test_15_existing_topic_covered_flow_unchanged():
    """Test 15: TOPIC_COVERED fallback generation path remains unchanged."""
    sys_prompt, user_prompt = build_prompt(
        user_request="pitch cloud finops for healthcare",
        retrieval_result=RetrievalResult(query="", chunks=[], context=""),
        output_type="topic_informed",
        intent_type="TOPIC_COVERED",
        requested_vertical="healthcare",
        topic_cluster=[{"doc_id": "CLD-001", "industry": "fintech", "text": "Cloud FinOps"}],
    )
    assert sys_prompt == SYSTEM_PROMPT_TOPIC_INFORMED
    assert "REQUESTED_VERTICAL: healthcare" in user_prompt
    assert "=== TOPIC_CLUSTER" in user_prompt


def test_16_existing_no_match_flow_unchanged():
    """Test 16: NO_MATCH out-of-domain generation path remains unchanged."""
    sys_prompt, user_prompt = build_prompt(
        user_request="pitch agricultural drone telemetry",
        retrieval_result=RetrievalResult(query="", chunks=[], context=""),
        output_type="out_of_domain",
        intent_type="NO_MATCH",
        related_snippets=[{"doc_id": "SNIP-01", "text": "IoT edge computing"}],
    )
    assert sys_prompt == SYSTEM_PROMPT_OUT_OF_DOMAIN
    assert "=== RELATED_SNIPPETS" in user_prompt


def test_17_existing_synthesis_without_candidates_still_works(mock_retrieval_result):
    """Test 17: Synthesis prompt builder without candidate_selection falls back to generic synthesis."""
    sys_prompt, user_prompt = build_prompt(
        user_request="synthesize a new application combining fintech and cloud",
        retrieval_result=mock_retrieval_result,
        output_type="synthesis",
        intent_type="SYNTHESIS",
        candidate_selection=None,
    )
    assert sys_prompt == SYSTEM_PROMPT_SYNTHESIS
    assert "SELECTED INNOVATION CANDIDATE" not in user_prompt
    assert "Synthesize NEW business applications" in user_prompt


def test_18_handles_missing_optional_innovation_metadata(sample_selection_result):
    """Test 18: build_synthesis_output handles candidates with sparse/missing fields safely."""
    sparse_selection = {
        "primary_candidate": {
            "candidate": {
                "idea_title": "Minimal Concept",
                "source_doc_ids": ["DOC-1"],
            }
        }
    }
    output = build_synthesis_output_from_candidate_selection(
        candidate_selection=sparse_selection,
        user_query="Sparse query",
    )
    assert output.idea_title == "Minimal Concept"
    assert output.target_industry == "Enterprise"
    assert len(output.source_building_blocks) == 1
    assert output.source_building_blocks[0].doc_id == "DOC-1"


def test_19_deterministic_offline_behavior_does_not_crash(sample_selection_result):
    """Test 19: generate() runs cleanly offline without GEMINI_API_KEY when candidate_selection is present."""
    with patch.dict(os.environ, {}, clear=True):
        if "GEMINI_API_KEY" in os.environ:
            del os.environ["GEMINI_API_KEY"]

        result = generate(
            user_query="Innovate a commercial banking solution",
            system_prompt="system",
            user_prompt="user",
            output_type="synthesis",
            source_doc_ids=["FIN-001", "GW-002"],
            candidate_selection=sample_selection_result.model_dump(),
        )

        assert isinstance(result, GenerationResult)
        assert result.output["idea_title"] == "Real-Time Liquidity Velocity Sentinel"
        assert result.output["overall_status"] == "grounded_synthesis"
        assert len(result.output["alternative_ideas"]) == 1
        assert result.output["alternative_ideas"][0]["idea_title"] == "Automated Regulatory Audit Ledger"
        assert result.error == ""


def test_20_backward_compatibility_generation_result_dataclass():
    """Test 20: GenerationResult retains backward compatibility with all fields."""
    res = GenerationResult(
        user_query="test query",
        output_type="pitch",
        output={"matched_source_label": "Matched FIN-001"},
        sources=["FIN-001"],
    )
    assert res.candidate_selection is None
    assert res.retrieval_verdict == "MATCH"
    assert res.structured_evidence == []
