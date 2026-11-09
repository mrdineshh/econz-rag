"""
tests/test_candidate_selector.py

Unit tests for Module 6: Candidate Selector (src/generation/candidate_selector.py).

Verifies multi-dimensional candidate scoring, rejection of EXISTING/REPHRASED/ungrounded candidates,
selection of 1-3 diverse candidates, priority of grounding over raw novelty, and full source traceability.
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from unittest.mock import patch

from src.generation.innovation_engine import InnovationCandidate, RequestContext
from src.generation.novelty_checker import NoveltyResult, NoveltyClassification
from src.generation.grounding_validator import (
    GroundingValidationResult,
    GroundedCapabilityClaim,
    CitationMismatch,
)
from src.generation.candidate_selector import (
    CandidateSelectionResult,
    SelectedCandidate,
    RejectedCandidate,
    select_candidates,
    select_candidates_deterministic,
    compute_candidate_score,
    is_meaningfully_diverse,
    _SELECTOR_SYSTEM_PROMPT,
)


def make_base_request_context() -> RequestContext:
    return RequestContext(
        user_query="Innovate proactive client relationship management solutions for commercial banking",
        target_industry="commercial_banking",
        company_name="Apex Bank",
    )


def make_grounded_cand_1() -> InnovationCandidate:
    return InnovationCandidate(
        idea_title="Client Liquidity Velocity Intelligence",
        target_industry="commercial_banking",
        business_problem="Commercial relationship managers lack real-time visibility into corporate client transaction velocity shifts.",
        proposed_solution="Applies real-time transaction stream analysis to monitor client transaction velocity and alert managers proactively.",
        target_user_or_buyer="Head of Commercial Relationship Management",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        domain_reasoning=["Corporate treasuries exhibit velocity patterns before expanding or experiencing distress."],
        novelty_rationale="Pivots fraud stream detection into offensive client relationship management.",
        creative_inferences=["Stream scoring primitives can be calibrated for liquidity velocity indicators."],
    )


def make_nov_cand_1(cand: InnovationCandidate | None = None) -> NoveltyResult:
    c = cand or make_grounded_cand_1()
    return NoveltyResult(
        candidate_title=c.idea_title,
        classification=NoveltyClassification.EXTENDED,
        novelty_score=0.76,
        closest_source_doc_ids=["FIN-001"],
        reasoning="Extends transaction stream scoring into client relationship intelligence.",
        what_is_same="Reuses transaction stream scoring primitive.",
        what_is_different="Focuses on client relationship velocity rather than fraud blocking.",
        should_continue=True,
    )


def make_grd_cand_1(cand: InnovationCandidate | None = None) -> GroundingValidationResult:
    c = cand or make_grounded_cand_1()
    return GroundingValidationResult(
        candidate_title=c.idea_title,
        overall_status="grounded_innovation",
        grounded_capabilities=[
            GroundedCapabilityClaim(
                capability="Real-Time Transaction Stream Analysis",
                source_doc_ids=["FIN-001"],
                is_verified=True,
            )
        ],
        grounding_score=0.95,
        safe_to_generate=True,
        reasoning="Strongly grounded in verified FIN-001 stream analysis capability.",
    )


def test_1_existing_candidate_rejected():
    """Test 1: A candidate classified as EXISTING is strictly rejected."""
    base_request_context = make_base_request_context()
    cand = InnovationCandidate(
        idea_title="Payment Gateway Fraud Blocker",
        target_industry="fintech",
        business_problem="High fraud latency in payment processing.",
        proposed_solution="Blocks fraud in sub-100ms using transaction analysis.",
        target_user_or_buyer="Fraud Analyst",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Exact fraud detection.",
    )
    nov = NoveltyResult(
        candidate_title=cand.idea_title,
        classification=NoveltyClassification.EXISTING,
        novelty_score=0.10,
        should_continue=False,
        reasoning="Direct match to FIN-001 case study.",
        what_is_same="Identical application.",
        what_is_different="None.",
    )
    grd = GroundingValidationResult(
        candidate_title=cand.idea_title,
        grounding_score=0.98,
        safe_to_generate=True,
        grounded_capabilities=[GroundedCapabilityClaim(capability="Real-Time Transaction Stream Analysis", source_doc_ids=["FIN-001"])],
    )
    res = select_candidates([cand], [nov], [grd], base_request_context, use_llm=False)
    assert len(res.selected_candidates) == 0
    assert len(res.rejected_candidates) == 1
    assert "existing source case study" in res.rejected_candidates[0].rejection_reason.lower()


def test_2_rephrased_candidate_rejected():
    """Test 2: A candidate classified as REPHRASED is strictly rejected."""
    base_request_context = make_base_request_context()
    cand = InnovationCandidate(
        idea_title="Intelligent Payment Fraud Shield",
        target_industry="fintech",
        business_problem="Fraud losses in online checkouts.",
        proposed_solution="Rejection of fraudulent transactions using ML scoring.",
        target_user_or_buyer="Risk Analyst",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Renamed fraud solution.",
    )
    nov = NoveltyResult(
        candidate_title=cand.idea_title,
        classification=NoveltyClassification.REPHRASED,
        novelty_score=0.28,
        should_continue=False,
        reasoning="Cosmetic renaming of existing case study.",
        what_is_same="Same application.",
        what_is_different="Minor wording.",
    )
    grd = GroundingValidationResult(
        candidate_title=cand.idea_title,
        grounding_score=0.95,
        safe_to_generate=True,
        grounded_capabilities=[GroundedCapabilityClaim(capability="Real-Time Transaction Stream Analysis", source_doc_ids=["FIN-001"])],
    )
    res = select_candidates([cand], [nov], [grd], base_request_context, use_llm=False)
    assert len(res.selected_candidates) == 0
    assert len(res.rejected_candidates) == 1
    assert "rephrasing" in res.rejected_candidates[0].rejection_reason.lower()


def test_3_adapted_candidate_can_be_selected():
    """Test 3: An ADAPTED candidate with strong grounding and relevance can be selected."""
    base_request_context = make_base_request_context()
    cand = InnovationCandidate(
        idea_title="Commercial Banking Transaction Fraud Sentinel",
        target_industry="commercial_banking",
        business_problem="Commercial wire fraud in corporate accounts.",
        proposed_solution="Transfers real-time transaction stream scoring to commercial treasury wires.",
        target_user_or_buyer="VP of Treasury Risk",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Transfers retail fintech fraud detection to commercial banking.",
    )
    nov = NoveltyResult(
        candidate_title=cand.idea_title,
        classification=NoveltyClassification.ADAPTED,
        novelty_score=0.55,
        should_continue=True,
        reasoning="Adapts payment stream fraud to commercial treasury wires.",
        what_is_same="Stream scoring primitive.",
        what_is_different="Commercial wire domain.",
    )
    grd = GroundingValidationResult(
        candidate_title=cand.idea_title,
        grounding_score=0.92,
        safe_to_generate=True,
        grounded_capabilities=[GroundedCapabilityClaim(capability="Real-Time Transaction Stream Analysis", source_doc_ids=["FIN-001"])],
    )
    res = select_candidates([cand], [nov], [grd], base_request_context, use_llm=False)
    assert len(res.selected_candidates) == 1
    assert res.primary_candidate.candidate.idea_title == cand.idea_title
    assert res.primary_candidate.novelty.classification == NoveltyClassification.ADAPTED


def test_4_extended_candidate_can_be_selected():
    """Test 4: An EXTENDED candidate can be selected."""
    base_request_context = make_base_request_context()
    grounded_cand_1 = make_grounded_cand_1()
    nov_cand_1 = make_nov_cand_1(grounded_cand_1)
    grd_cand_1 = make_grd_cand_1(grounded_cand_1)
    res = select_candidates([grounded_cand_1], [nov_cand_1], [grd_cand_1], base_request_context, use_llm=False)
    assert len(res.selected_candidates) == 1
    assert res.primary_candidate is not None
    assert res.primary_candidate.candidate.idea_title == grounded_cand_1.idea_title
    assert res.primary_candidate.novelty.classification == NoveltyClassification.EXTENDED


def test_5_new_candidate_can_be_selected():
    """Test 5: A NEW candidate combining grounded building blocks into a novel workflow can be selected."""
    base_request_context = make_base_request_context()
    cand = InnovationCandidate(
        idea_title="Cross-System Autonomous Security Escalation Agent",
        target_industry="commercial_banking",
        business_problem="Critical delay between transaction anomaly detection and directory credential restriction.",
        proposed_solution="Fuses sub-100ms anomaly detection with automated Google Workspace session revocation.",
        target_user_or_buyer="Chief Information Security Officer (CISO)",
        source_capabilities=["Real-Time Transaction Stream Analysis", "Workspace Access Sync"],
        source_doc_ids=["FIN-001", "GW-002"],
        novelty_rationale="Closed-loop fusion of transaction risk scoring and identity governance.",
    )
    nov = NoveltyResult(
        candidate_title=cand.idea_title,
        classification=NoveltyClassification.NEW,
        novelty_score=0.88,
        should_continue=True,
        reasoning="Novel cross-domain composite architecture.",
        what_is_same="Grounded stream analytics and access sync capabilities.",
        what_is_different="Automated closed-loop security quarantine workflow.",
    )
    grd = GroundingValidationResult(
        candidate_title=cand.idea_title,
        grounding_score=0.94,
        safe_to_generate=True,
        grounded_capabilities=[
            GroundedCapabilityClaim(capability="Real-Time Transaction Stream Analysis", source_doc_ids=["FIN-001"]),
            GroundedCapabilityClaim(capability="Workspace Access Sync", source_doc_ids=["GW-002"]),
        ],
    )
    res = select_candidates([cand], [nov], [grd], base_request_context, use_llm=False)
    assert len(res.selected_candidates) == 1
    assert res.primary_candidate.novelty.classification == NoveltyClassification.NEW


def test_6_weak_grounding_candidate_rejected():
    """Test 6: A candidate failing grounding validation (safe_to_generate=False) is rejected."""
    base_request_context = make_base_request_context()
    grounded_cand_1 = make_grounded_cand_1()
    nov_cand_1 = make_nov_cand_1(grounded_cand_1)
    grd = GroundingValidationResult(
        candidate_title=grounded_cand_1.idea_title,
        grounding_score=0.45,
        safe_to_generate=False,
        reasoning="Failed grounding due to unsupported assertions.",
    )
    res = select_candidates([grounded_cand_1], [nov_cand_1], [grd], base_request_context, use_llm=False)
    assert len(res.selected_candidates) == 0
    assert len(res.rejected_candidates) == 1
    assert "grounding validation failed" in res.rejected_candidates[0].rejection_reason.lower()


def test_7_unsupported_econz_capability_rejected():
    """Test 7: Candidate containing unsupported Econz capabilities is rejected."""
    base_request_context = make_base_request_context()
    grounded_cand_1 = make_grounded_cand_1()
    nov_cand_1 = make_nov_cand_1(grounded_cand_1)
    grd = GroundingValidationResult(
        candidate_title=grounded_cand_1.idea_title,
        grounding_score=0.60,
        safe_to_generate=False,
        unsupported_econz_claims=["Autonomous Credit Underwriting Engine"],
        reasoning="Claimed unsupported capability.",
    )
    res = select_candidates([grounded_cand_1], [nov_cand_1], [grd], base_request_context, use_llm=False)
    assert len(res.selected_candidates) == 0
    assert "unsupported econz capabilities" in res.rejected_candidates[0].rejection_reason.lower()


def test_8_fake_metrics_candidate_rejected():
    """Test 8: Candidate with unverified empirical metrics/ROI claims is rejected."""
    base_request_context = make_base_request_context()
    grounded_cand_1 = make_grounded_cand_1()
    nov_cand_1 = make_nov_cand_1(grounded_cand_1)
    grd = GroundingValidationResult(
        candidate_title=grounded_cand_1.idea_title,
        grounding_score=0.65,
        safe_to_generate=False,
        unsupported_metrics=["95% reduction in client churn"],
        reasoning="Unverified ROI claim.",
    )
    res = select_candidates([grounded_cand_1], [nov_cand_1], [grd], base_request_context, use_llm=False)
    assert len(res.selected_candidates) == 0
    assert "unverified empirical metrics" in res.rejected_candidates[0].rejection_reason.lower()


def test_9_invalid_citation_candidate_rejected():
    """Test 9: Candidate with severe citation doc_id mismatches is rejected."""
    base_request_context = make_base_request_context()
    grounded_cand_1 = make_grounded_cand_1()
    nov_cand_1 = make_nov_cand_1(grounded_cand_1)
    grd = GroundingValidationResult(
        candidate_title=grounded_cand_1.idea_title,
        grounding_score=0.60,
        safe_to_generate=False,
        citation_mismatches=[
            CitationMismatch(claimed_capability="Real-Time Analysis", cited_doc_id="FAKE-999", reason="Doc ID does not exist"),
            CitationMismatch(claimed_capability="Access Sync", cited_doc_id="BAD-888", reason="Doc ID invalid"),
        ],
        reasoning="Severe citation mismatches.",
    )
    res = select_candidates([grounded_cand_1], [nov_cand_1], [grd], base_request_context, use_llm=False)
    assert len(res.selected_candidates) == 0
    assert "citation mismatches" in res.rejected_candidates[0].rejection_reason.lower()


def test_10_highly_novel_poorly_grounded_loses_to_strongly_grounded():
    """Test 10: Highly novel idea with weak grounding loses to a slightly less novel but strongly grounded candidate."""
    base_request_context = make_base_request_context()
    # Candidate A: Highly novel, but lower grounding & speculative elements
    cand_a = InnovationCandidate(
        idea_title="Quantum Satellite Risk Synchronizer",
        target_industry="commercial_banking",
        business_problem="Global wire routing bottlenecks.",
        proposed_solution="Uses stream scoring for satellite telemetry.",
        target_user_or_buyer="VP of Global Payments",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        unsupported_or_extrapolated_elements=["Quantum satellite terminal API", "Orbital routing mesh"],
        novelty_rationale="Quantum satellite routing.",
    )
    nov_a = NoveltyResult(
        candidate_title=cand_a.idea_title,
        classification=NoveltyClassification.NEW,
        novelty_score=0.98,
        should_continue=True,
        reasoning="Extremely novel concept.",
        what_is_same="Stream primitive.",
        what_is_different="Quantum orbital telemetry.",
    )
    grd_a = GroundingValidationResult(
        candidate_title=cand_a.idea_title,
        grounding_score=0.70,  # Lower grounding score due to speculative requirements
        safe_to_generate=True,
        grounded_capabilities=[GroundedCapabilityClaim(capability="Real-Time Transaction Stream Analysis", source_doc_ids=["FIN-001"])],
    )

    # Candidate B: Meaningfully extended, strongly grounded, highly relevant
    cand_b = InnovationCandidate(
        idea_title="Client Liquidity Velocity & Relationship Intelligence",
        target_industry="commercial_banking",
        business_problem="Commercial relationship managers lack real-time visibility into client liquidity velocity shifts.",
        proposed_solution="Applies real-time transaction stream analysis to monitor client transaction velocity and alert managers proactively.",
        target_user_or_buyer="Head of Commercial Relationship Management",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Offensive relationship management intelligence.",
    )
    nov_b = NoveltyResult(
        candidate_title=cand_b.idea_title,
        classification=NoveltyClassification.EXTENDED,
        novelty_score=0.78,
        should_continue=True,
        reasoning="Extends transaction stream scoring to relationship advisory.",
        what_is_same="Stream scoring primitive.",
        what_is_different="Relationship management application.",
    )
    grd_b = GroundingValidationResult(
        candidate_title=cand_b.idea_title,
        grounding_score=0.96,  # Very high grounding
        safe_to_generate=True,
        grounded_capabilities=[GroundedCapabilityClaim(capability="Real-Time Transaction Stream Analysis", source_doc_ids=["FIN-001"])],
    )

    res = select_candidates([cand_a, cand_b], [nov_a, nov_b], [grd_a, grd_b], base_request_context, use_llm=False)
    # Candidate B should win as Primary candidate because grounding + relevance outweigh raw novelty!
    assert res.primary_candidate.candidate.idea_title == cand_b.idea_title


def test_11_best_candidate_selected_as_primary():
    """Test 11: The highest scoring viable candidate is marked as primary_candidate and is_primary=True."""
    base_request_context = make_base_request_context()
    grounded_cand_1 = make_grounded_cand_1()
    nov_cand_1 = make_nov_cand_1(grounded_cand_1)
    grd_cand_1 = make_grd_cand_1(grounded_cand_1)
    res = select_candidates([grounded_cand_1], [nov_cand_1], [grd_cand_1], base_request_context, use_llm=False)
    assert res.primary_candidate is not None
    assert res.primary_candidate.is_primary is True
    assert res.primary_candidate.selection_score >= 0.70


def test_12_fewer_than_three_candidates_can_be_returned():
    """Test 12: Does not artificially pad output; returns exactly 1 candidate if only 1 is viable."""
    base_request_context = make_base_request_context()
    grounded_cand_1 = make_grounded_cand_1()
    nov_cand_1 = make_nov_cand_1(grounded_cand_1)
    grd_cand_1 = make_grd_cand_1(grounded_cand_1)
    res = select_candidates([grounded_cand_1], [nov_cand_1], [grd_cand_1], base_request_context, use_llm=False)
    assert len(res.selected_candidates) == 1
    assert len(res.alternative_candidates) == 0


def test_13_multiple_selected_candidates_are_meaningfully_diverse():
    """Test 13: Multiple selected alternatives are diverse across buyers and workflows."""
    base_request_context = make_base_request_context()
    cand_1 = InnovationCandidate(
        idea_title="Client Liquidity Velocity Intelligence",
        target_industry="commercial_banking",
        business_problem="Commercial relationship managers lack real-time visibility into client liquidity velocity shifts.",
        proposed_solution="Applies real-time transaction stream analysis to monitor client transaction velocity.",
        target_user_or_buyer="Head of Relationship Management",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Relationship advisory.",
    )
    cand_2_redundant = InnovationCandidate(
        idea_title="Relationship Manager Cashflow Alerts",
        target_industry="commercial_banking",
        business_problem="Commercial relationship managers lack visibility into client liquidity velocity shifts.",  # Redundant!
        proposed_solution="Applies real-time transaction stream analysis to monitor client transaction velocity.",
        target_user_or_buyer="Head of Relationship Management",  # Same buyer!
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Relationship advisory.",
    )
    cand_3_diverse = InnovationCandidate(
        idea_title="Autonomous Commercial Loan Compliance Monitor",
        target_industry="commercial_banking",
        business_problem="Credit risk teams experience compliance tracking delays across borrower debt covenants.",
        proposed_solution="Monitors borrower account transactions against debt covenant minimum balance covenants.",
        target_user_or_buyer="VP of Commercial Lending Risk",  # Distinct buyer!
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Credit risk covenant monitoring.",
    )

    nov_1 = NoveltyResult(candidate_title=cand_1.idea_title, classification=NoveltyClassification.EXTENDED, novelty_score=0.75, should_continue=True, reasoning="R1", what_is_same="S", what_is_different="D")
    nov_2 = NoveltyResult(candidate_title=cand_2_redundant.idea_title, classification=NoveltyClassification.EXTENDED, novelty_score=0.74, should_continue=True, reasoning="R2", what_is_same="S", what_is_different="D")
    nov_3 = NoveltyResult(candidate_title=cand_3_diverse.idea_title, classification=NoveltyClassification.NEW, novelty_score=0.82, should_continue=True, reasoning="R3", what_is_same="S", what_is_different="D")

    grd_1 = GroundingValidationResult(candidate_title=cand_1.idea_title, grounding_score=0.92, safe_to_generate=True, grounded_capabilities=[GroundedCapabilityClaim(capability="Real-Time Analysis", source_doc_ids=["FIN-001"])])
    grd_2 = GroundingValidationResult(candidate_title=cand_2_redundant.idea_title, grounding_score=0.91, safe_to_generate=True, grounded_capabilities=[GroundedCapabilityClaim(capability="Real-Time Analysis", source_doc_ids=["FIN-001"])])
    grd_3 = GroundingValidationResult(candidate_title=cand_3_diverse.idea_title, grounding_score=0.90, safe_to_generate=True, grounded_capabilities=[GroundedCapabilityClaim(capability="Real-Time Analysis", source_doc_ids=["FIN-001"])])

    res = select_candidates([cand_1, cand_2_redundant, cand_3_diverse], [nov_1, nov_2, nov_3], [grd_1, grd_2, grd_3], base_request_context, use_llm=False)
    # cand_2_redundant should be dropped in favor of cand_3_diverse
    selected_titles = [s.candidate.idea_title for s in res.selected_candidates]
    assert cand_1.idea_title in selected_titles
    assert cand_3_diverse.idea_title in selected_titles
    assert cand_2_redundant.idea_title not in selected_titles


def test_14_source_doc_ids_are_preserved():
    """Test 14: Selected candidates strictly preserve source_doc_ids."""
    base_request_context = make_base_request_context()
    grounded_cand_1 = make_grounded_cand_1()
    nov_cand_1 = make_nov_cand_1(grounded_cand_1)
    grd_cand_1 = make_grd_cand_1(grounded_cand_1)
    res = select_candidates([grounded_cand_1], [nov_cand_1], [grd_cand_1], base_request_context, use_llm=False)
    assert res.primary_candidate.candidate.source_doc_ids == ["FIN-001"]


def test_15_source_capabilities_are_preserved():
    """Test 15: Selected candidates strictly preserve source_capabilities."""
    base_request_context = make_base_request_context()
    grounded_cand_1 = make_grounded_cand_1()
    nov_cand_1 = make_nov_cand_1(grounded_cand_1)
    grd_cand_1 = make_grd_cand_1(grounded_cand_1)
    res = select_candidates([grounded_cand_1], [nov_cand_1], [grd_cand_1], base_request_context, use_llm=False)
    assert "Real-Time Transaction Stream Analysis" in res.primary_candidate.candidate.source_capabilities


def test_16_selection_reasons_are_populated():
    """Test 16: Every selected candidate has an informative, non-empty selection_reason."""
    base_request_context = make_base_request_context()
    grounded_cand_1 = make_grounded_cand_1()
    nov_cand_1 = make_nov_cand_1(grounded_cand_1)
    grd_cand_1 = make_grd_cand_1(grounded_cand_1)
    res = select_candidates([grounded_cand_1], [nov_cand_1], [grd_cand_1], base_request_context, use_llm=False)
    reason = res.primary_candidate.selection_reason
    assert "Selected as Primary Candidate" in reason
    assert "Grounding score" in reason


def test_17_rejection_reasons_are_populated():
    """Test 17: Rejected candidates contain specific, informative rejection_reasons."""
    base_request_context = make_base_request_context()
    cand = InnovationCandidate(
        idea_title="Payment Gateway Fraud Blocker",
        target_industry="fintech",
        business_problem="Fraud losses.",
        proposed_solution="Blocks fraud in sub-100ms.",
        target_user_or_buyer="Fraud Analyst",
        novelty_rationale="Exact fraud detection.",
    )
    nov = NoveltyResult(candidate_title=cand.idea_title, classification=NoveltyClassification.EXISTING, novelty_score=0.10, should_continue=False, reasoning="R", what_is_same="S", what_is_different="D")
    grd = GroundingValidationResult(candidate_title=cand.idea_title, grounding_score=0.95, safe_to_generate=True)
    res = select_candidates([cand], [nov], [grd], base_request_context, use_llm=False)
    assert len(res.rejected_candidates) == 1
    assert len(res.rejected_candidates[0].rejection_reason) > 10


def test_18_deterministic_fallback_works_without_gemini():
    """Test 18: Deterministic fallback works completely offline without live Gemini calls."""
    base_request_context = make_base_request_context()
    grounded_cand_1 = make_grounded_cand_1()
    nov_cand_1 = make_nov_cand_1(grounded_cand_1)
    grd_cand_1 = make_grd_cand_1(grounded_cand_1)
    with patch("src.utils.gemini_client.get_gemini_client", side_effect=RuntimeError("No Gemini connection")):
        res = select_candidates([grounded_cand_1], [nov_cand_1], [grd_cand_1], base_request_context, use_llm=True)
        assert isinstance(res, CandidateSelectionResult)
        assert res.total_selected == 1
        assert res.primary_candidate is not None
