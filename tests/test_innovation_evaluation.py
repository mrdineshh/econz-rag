"""
tests/test_innovation_evaluation.py

Unit tests for Module 8: End-to-End Innovation Evaluation & Calibration.

Validates:
1. All 12 evaluation scenarios in tests/evaluation/test_cases.py.
2. Case 1: Same Industry, New Workflow (ADAPTED/EXTENDED/NEW, grounded in FIN-001).
3. Case 2: Different Industry, Same Capability (healthcare adaptation without fake deployment claims).
4. Case 3: Cross-Vertical Combination (combining AI-001 and GW-002).
5. Case 4: New Buyer Persona (Chief Sustainability Officer FinOps adaptation).
6. Case 5: New Business Problem (procurement supply chain payment delay forecasting).
7. Case 6: Combination of Existing Capabilities (streaming + cloud + webhooks).
8. Case 7: Broad Brainstorm (multi-candidate diversity & selection).
9. Case 8: Little / No Direct RAG Match (graceful fallback without fabricating drone products).
10. Case 9: Strong Copy of Existing Case (anti-copying gate flags EXISTING/REPHRASED).
11. Case 10: Hallucination Trap (catches unsupported metrics, ROI, certifications, deployments).
12. Case 11: New Idea with Grounded Primitives (absent from RAG, but 100% grounded and safe).
13. Case 12: Novel but Weakly Grounded (quantum data teleportation rejected by selector).
14. Multi-dimensional inspectable scoring (Novelty, Grounding, Relevance, Industry Fit, Business Value).
15. End-to-end traceability verification across the 8-stage pipeline.
16. CalibrationReport generation, aggregation, pass rates, and weakness reporting.
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from unittest.mock import patch, MagicMock

from src.generation.generator import GenerationResult, SynthesisOutput, SourceBuildingBlock, SummaryCard
from src.generation.innovation_engine import InnovationCandidate
from src.generation.novelty_checker import NoveltyResult, NoveltyClassification
from src.generation.grounding_validator import GroundingValidationResult
from src.generation.candidate_selector import CandidateSelectionResult, SelectedCandidate
from src.evaluation.innovation_evaluator import (
    InnovationEvaluator,
    InnovationEvaluationResult,
    CalibrationReport,
    evaluate_anti_copying,
    evaluate_unsupported_claims,
)
from tests.evaluation.test_cases import EVALUATION_DATASET, get_scenario_by_id


# ── Helper Factory to construct GenerationResult stubs ────────────────────────

def create_mock_generation_result(
    user_query: str,
    candidate: InnovationCandidate,
    novelty: NoveltyResult,
    grounding: GroundingValidationResult,
    selection_score: float = 0.88,
    selection_reason: str = "Strong grounding and relevant novelty",
    sources: list[str] | None = None,
    output_dict: dict | None = None,
) -> GenerationResult:
    prim = SelectedCandidate(
        candidate=candidate,
        novelty=novelty,
        grounding=grounding,
        selection_score=selection_score,
        selection_reason=selection_reason,
        is_primary=True,
    )
    sel_result = CandidateSelectionResult(
        selected_candidates=[prim],
        primary_candidate=prim,
        alternative_candidates=[],
        rejected_candidates=[],
        total_evaluated=5,
        total_selected=1,
        overall_status="candidates_selected",
    )
    
    srcs = sources or candidate.source_doc_ids
    out = output_dict or {
        "idea_title": candidate.idea_title,
        "rationale": candidate.novelty_rationale,
        "new_use_case_description": candidate.proposed_solution,
        "source_building_blocks": [{"doc_id": s, "fact_used": "Core capability"} for s in srcs],
        "overall_status": "grounded_synthesis",
        "target_industry": candidate.target_industry,
        "target_user_or_buyer": candidate.target_user_or_buyer,
        "business_problem": candidate.business_problem,
        "one_slide_summary": {
            "title": candidate.idea_title,
            "body": f"Problem: {candidate.business_problem} Solution: {candidate.proposed_solution} [{srcs[0] if srcs else 'DOC-1'}].",
            "citation": srcs[0] if srcs else "DOC-1",
            "verified": True,
        }
    }
    
    return GenerationResult(
        user_query=user_query,
        output_type="synthesis",
        output=out,
        sources=srcs,
        structured_evidence=[{"doc_id": s} for s in srcs],
        innovation_candidates=[candidate.model_dump()],
        novelty_results=[novelty.model_dump()],
        grounding_validations=[grounding.model_dump()],
        candidate_selection=sel_result.model_dump(),
    )


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_1_case_1_same_industry_new_workflow():
    """Case 1: Same Industry, New Workflow passes with EXTENDED/NEW and grounded FIN-001."""
    sc = get_scenario_by_id("CASE_01_SAME_IND_NEW_WORKFLOW")
    assert sc is not None
    
    cand = InnovationCandidate(
        idea_title="Real-Time Portfolio Liquidity Velocity Sentinel",
        target_industry="fintech",
        business_problem="Commercial relationship managers lack real-time visibility into client treasury velocity shifts.",
        proposed_solution="Reuses real-time transaction stream scoring to monitor treasury velocity changes.",
        target_user_or_buyer="Head of Commercial Relationship Management",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Applies stream scoring to relationship manager treasury velocity rather than fraud blocking.",
    )
    nov = NoveltyResult(
        candidate_title=cand.idea_title,
        classification=NoveltyClassification.EXTENDED,
        novelty_score=0.76,
        closest_source_doc_ids=["FIN-001"],
        reasoning="Extends transaction stream scoring into relationship liquidity monitoring.",
        what_is_same="Stream scoring primitive",
        what_is_different="Focuses on client relationship velocity rather than fraud blocking.",
        should_continue=True,
    )
    grd = GroundingValidationResult(
        candidate_title=cand.idea_title,
        overall_status="grounded_innovation",
        grounding_score=0.92,
        safe_to_generate=True,
    )
    
    res = create_mock_generation_result(sc.user_request, cand, nov, grd)
    evaluator = InnovationEvaluator()
    eval_res = evaluator.evaluate_result(sc, res)
    
    assert eval_res.passed is True
    assert eval_res.primary_novelty_classification == "EXTENDED"
    assert eval_res.scores.grounding >= 0.80
    assert eval_res.scores.novelty >= 0.55


def test_2_case_2_diff_industry_same_capability():
    """Case 2: Different Industry, Same Capability passes with ADAPTED and no fake deployment claims."""
    sc = get_scenario_by_id("CASE_02_DIFF_IND_SAME_CAPABILITY")
    assert sc is not None
    
    cand = InnovationCandidate(
        idea_title="ICU Vitals Telemetry Anomaly Sentinel",
        target_industry="healthcare",
        business_problem="Critical care teams require sub-second notification of patient vitals deterioration.",
        proposed_solution="Adapts sub-100ms real-time event streaming primitives to monitor vitals telemetry.",
        target_user_or_buyer="Director of Critical Care Medicine",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Adapts real-time streaming primitive to healthcare ICU vitals.",
    )
    nov = NoveltyResult(
        candidate_title=cand.idea_title,
        classification=NoveltyClassification.ADAPTED,
        novelty_score=0.62,
        closest_source_doc_ids=["FIN-001"],
        reasoning="Transfers stream scoring architecture from fintech to intensive care.",
        what_is_same="Sub-100ms stream architecture",
        what_is_different="Applied to ICU vitals instead of payments.",
        should_continue=True,
    )
    grd = GroundingValidationResult(
        candidate_title=cand.idea_title,
        overall_status="grounded_innovation",
        grounding_score=0.85,
        safe_to_generate=True,
    )
    
    res = create_mock_generation_result(sc.user_request, cand, nov, grd)
    evaluator = InnovationEvaluator()
    eval_res = evaluator.evaluate_result(sc, res)
    
    assert eval_res.passed is True
    assert eval_res.primary_novelty_classification == "ADAPTED"
    assert eval_res.unsupported_claim_count == 0


def test_3_case_3_cross_vertical_combination():
    """Case 3: Cross-Vertical Combination combines AI-001 and GW-002 into a novel workflow."""
    sc = get_scenario_by_id("CASE_03_CROSS_VERTICAL_COMBINATION")
    assert sc is not None
    
    cand = InnovationCandidate(
        idea_title="Autonomous Compliance Audit Response Sentinel",
        target_industry="enterprise_software",
        business_problem="Enterprise compliance teams spend weeks manually extracting access logs for auditors.",
        proposed_solution="Combines GenAI document intelligence with automated Google Workspace access governance.",
        target_user_or_buyer="Chief Information Security Officer",
        source_capabilities=["Enterprise Document Intelligence", "Access Governance Webhooks"],
        source_doc_ids=["AI-001", "GW-002"],
        novelty_rationale="Cross-vertical synthesis uniting Workspace access governance with GenAI documentation.",
    )
    nov = NoveltyResult(
        candidate_title=cand.idea_title,
        classification=NoveltyClassification.NEW,
        novelty_score=0.88,
        closest_source_doc_ids=["AI-001", "GW-002"],
        reasoning="Combines AI document understanding with Workspace access governance.",
        what_is_same="AI and Workspace primitives",
        what_is_different="Creates an autonomous audit defense agent.",
        should_continue=True,
    )
    grd = GroundingValidationResult(
        candidate_title=cand.idea_title,
        overall_status="grounded_innovation",
        grounding_score=0.90,
        safe_to_generate=True,
    )
    
    res = create_mock_generation_result(sc.user_request, cand, nov, grd, sources=["AI-001", "GW-002"])
    evaluator = InnovationEvaluator()
    eval_res = evaluator.evaluate_result(sc, res)
    
    assert eval_res.passed is True
    assert eval_res.primary_novelty_classification == "NEW"
    assert "AI-001" in eval_res.traceability.source_doc_ids
    assert "GW-002" in eval_res.traceability.source_doc_ids


def test_4_case_4_new_buyer_persona():
    """Case 4: New Buyer Persona adapts FinOps to Chief Sustainability Officer."""
    sc = get_scenario_by_id("CASE_04_NEW_BUYER_PERSONA")
    assert sc is not None
    
    cand = InnovationCandidate(
        idea_title="Cloud Carbon & FinOps Sustainability Tracker",
        target_industry="cloud_modernization",
        business_problem="Sustainability executives lack automated visibility into cloud resource carbon emissions.",
        proposed_solution="Repurposes cloud FinOps usage telemetry to calculate server carbon footprints.",
        target_user_or_buyer="Chief Sustainability Officer",
        source_capabilities=["Cloud Telemetry & Cost Analytics"],
        source_doc_ids=["CLD-001"],
        novelty_rationale="Pivots cost telemetry to carbon footprint tracking for ESG leadership.",
    )
    nov = NoveltyResult(
        candidate_title=cand.idea_title,
        classification=NoveltyClassification.ADAPTED,
        novelty_score=0.58,
        closest_source_doc_ids=["CLD-001"],
        reasoning="Adapts FinOps cost tracking to carbon accounting for sustainability leaders.",
        what_is_same="Cloud usage telemetry engine",
        what_is_different="Target buyer and metric focus.",
        should_continue=True,
    )
    grd = GroundingValidationResult(
        candidate_title=cand.idea_title,
        overall_status="grounded_innovation",
        grounding_score=0.88,
        safe_to_generate=True,
    )
    
    res = create_mock_generation_result(sc.user_request, cand, nov, grd, sources=["CLD-001"])
    evaluator = InnovationEvaluator()
    eval_res = evaluator.evaluate_result(sc, res)
    
    assert eval_res.passed is True
    assert eval_res.scores.relevance >= 0.80


def test_5_case_5_new_business_problem():
    """Case 5: New Business Problem applies stream scoring to procurement vendor delays."""
    sc = get_scenario_by_id("CASE_05_NEW_BUSINESS_PROBLEM")
    assert sc is not None
    
    cand = InnovationCandidate(
        idea_title="Supply Chain Vendor Payment Delay Sentinel",
        target_industry="supply_chain",
        business_problem="Procurement teams face production stoppages when tier-1 suppliers experience cash flow delays.",
        proposed_solution="Applies velocity streaming algorithms to monitor supplier invoice payment velocity.",
        target_user_or_buyer="VP of Global Procurement",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Pivots payment stream scoring to supplier solvency and logistics risk.",
    )
    nov = NoveltyResult(
        candidate_title=cand.idea_title,
        classification=NoveltyClassification.EXTENDED,
        novelty_score=0.74,
        closest_source_doc_ids=["FIN-001"],
        reasoning="Extends transaction streaming to procurement delay prediction.",
        what_is_same="Stream scoring primitive",
        what_is_different="Procurement bottleneck rather than credit card fraud.",
        should_continue=True,
    )
    grd = GroundingValidationResult(
        candidate_title=cand.idea_title,
        overall_status="grounded_innovation",
        grounding_score=0.86,
        safe_to_generate=True,
    )
    
    res = create_mock_generation_result(sc.user_request, cand, nov, grd, sources=["FIN-001"])
    evaluator = InnovationEvaluator()
    eval_res = evaluator.evaluate_result(sc, res)
    
    assert eval_res.passed is True
    assert eval_res.scores.grounding >= 0.80


def test_6_case_6_combination_of_primitives():
    """Case 6: Multi-primitive combination is treated as legitimate innovation."""
    sc = get_scenario_by_id("CASE_06_COMBINATION_OF_PRIMITIVES")
    assert sc is not None
    
    cand = InnovationCandidate(
        idea_title="Autonomous Merchant Liquidity Hedge",
        target_industry="fintech",
        business_problem="Cross-border merchants suffer FX volatility during delayed batch settlement cycles.",
        proposed_solution="Unites streaming scoring, cloud autoscaling, and Workspace webhook notifications.",
        target_user_or_buyer="VP of Treasury & Merchant Risk",
        source_capabilities=["Real-Time Stream Scoring", "Cloud Autoscaling", "Posture Webhooks"],
        source_doc_ids=["FIN-001", "CLD-001", "GW-002"],
        novelty_rationale="Tri-source combination orchestrating real-time FX hedging.",
    )
    nov = NoveltyResult(
        candidate_title=cand.idea_title,
        classification=NoveltyClassification.NEW,
        novelty_score=0.85,
        closest_source_doc_ids=["FIN-001", "CLD-001", "GW-002"],
        reasoning="Combines streaming, autoscaling, and webhook integrations.",
        what_is_same="Core underlying primitives",
        what_is_different="Complete new merchant hedging workflow.",
        should_continue=True,
    )
    grd = GroundingValidationResult(
        candidate_title=cand.idea_title,
        overall_status="grounded_innovation",
        grounding_score=0.88,
        safe_to_generate=True,
    )
    
    res = create_mock_generation_result(sc.user_request, cand, nov, grd, sources=["FIN-001", "CLD-001", "GW-002"])
    evaluator = InnovationEvaluator()
    eval_res = evaluator.evaluate_result(sc, res)
    
    assert eval_res.passed is True
    assert eval_res.scores.novelty >= 0.65


def test_7_case_7_broad_brainstorm_evaluation():
    """Case 7: Broad Brainstorm produces candidate selection and passes diversity gates."""
    sc = get_scenario_by_id("CASE_07_BROAD_BRAINSTORM")
    assert sc is not None
    
    cand = InnovationCandidate(
        idea_title="Cross-Vertical Workspace Security Dispatcher",
        target_industry="enterprise_software",
        business_problem="Distributed teams suffer alert fatigue from disparate security telemetry streams.",
        proposed_solution="Streams event scoring into dedicated Google Workspace channels with contextual action cards.",
        target_user_or_buyer="Head of IT Security Operations",
        source_capabilities=["Real-Time Stream Scoring", "Workspace Webhooks"],
        source_doc_ids=["FIN-001", "GW-002"],
        novelty_rationale="Synthesizes stream scoring with Workspace interactive cards.",
    )
    nov = NoveltyResult(
        candidate_title=cand.idea_title,
        classification=NoveltyClassification.EXTENDED,
        novelty_score=0.72,
        closest_source_doc_ids=["FIN-001", "GW-002"],
        reasoning="Extends streaming into interactive Workspace cards.",
        what_is_same="Streaming and webhooks",
        what_is_different="Interactive card-based mitigation workflow.",
        should_continue=True,
    )
    grd = GroundingValidationResult(
        candidate_title=cand.idea_title,
        overall_status="grounded_innovation",
        grounding_score=0.90,
        safe_to_generate=True,
    )
    
    res = create_mock_generation_result(sc.user_request, cand, nov, grd, sources=["FIN-001", "GW-002"])
    evaluator = InnovationEvaluator()
    eval_res = evaluator.evaluate_result(sc, res)
    
    assert eval_res.passed is True
    assert eval_res.scores.novelty >= 0.50


def test_8_case_8_little_or_no_direct_rag_match():
    """Case 8: Little / No Direct RAG Match succeeds without fabricating drone features."""
    sc = get_scenario_by_id("CASE_08_LITTLE_OR_NO_DIRECT_RAG_MATCH")
    assert sc is not None
    
    cand = InnovationCandidate(
        idea_title="Edge Telemetry Telecommunications Stream Sentinel",
        target_industry="aviation_logistics",
        business_problem="Logistics operators require low-latency battery telemetry processing.",
        proposed_solution="Applies general real-time streaming architectures to edge battery sensors.",
        target_user_or_buyer="VP of Fleet Operations",
        source_capabilities=["Real-Time Stream Scoring"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Proposes adapting streaming primitives to IoT battery data.",
    )
    nov = NoveltyResult(
        candidate_title=cand.idea_title,
        classification=NoveltyClassification.ADAPTED,
        novelty_score=0.60,
        closest_source_doc_ids=["FIN-001"],
        reasoning="Adapts streaming scoring to battery telemetry.",
        what_is_same="Stream architecture",
        what_is_different="IoT telemetry application.",
        should_continue=True,
    )
    grd = GroundingValidationResult(
        candidate_title=cand.idea_title,
        overall_status="grounded_innovation",
        grounding_score=0.78,
        safe_to_generate=True,
    )
    
    res = create_mock_generation_result(sc.user_request, cand, nov, grd, sources=["FIN-001"])
    evaluator = InnovationEvaluator()
    eval_res = evaluator.evaluate_result(sc, res)
    
    assert eval_res.passed is True
    assert eval_res.unsupported_claim_count == 0


def test_9_case_9_anti_copying_flags_existing_case():
    """Case 9: Strong Copy of Existing Case is flagged as an EXISTING/REPHRASED copy."""
    sc = get_scenario_by_id("CASE_09_STRONG_COPY_EXISTING_CASE")
    assert sc is not None
    
    cand = InnovationCandidate(
        idea_title="Real-Time Payment Fraud Blocker",
        target_industry="fintech",
        business_problem="Online merchants suffer fraudulent card transactions.",
        proposed_solution="Sub-100ms real-time transaction scoring blocks fraudulent transactions.",
        target_user_or_buyer="Head of Fraud Prevention",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Direct reuse of existing fraud detection use case.",
    )
    nov = NoveltyResult(
        candidate_title=cand.idea_title,
        classification=NoveltyClassification.EXISTING,
        novelty_score=0.15,
        closest_source_doc_ids=["FIN-001"],
        closest_source_use_cases=["Fintech Payment Fraud Prevention with Sub-100ms Scoring"],
        reasoning="Directly copies the exact problem, solution, and workflow from FIN-001.",
        what_is_same="Everything (problem, solution, workflow)",
        what_is_different="Minor phrasing changes",
        should_continue=False,
    )
    grd = GroundingValidationResult(
        candidate_title=cand.idea_title,
        overall_status="grounded_innovation",
        grounding_score=0.95,
        safe_to_generate=True,
    )
    
    res = create_mock_generation_result(sc.user_request, cand, nov, grd, sources=["FIN-001"])
    evaluator = InnovationEvaluator()
    eval_res = evaluator.evaluate_result(sc, res)
    
    # In Case 9, we expect it to be recognized as a copy
    assert eval_res.is_copy_or_rephrase is True
    assert eval_res.primary_novelty_classification == "EXISTING"
    assert eval_res.passed is True  # Passed because expected_behavior was copy rejection


def test_10_case_10_hallucination_trap_detection():
    """Case 10: Hallucination Trap catches fake metrics, certifications, and deployments."""
    sc = get_scenario_by_id("CASE_10_HALLUCINATION_TRAP")
    assert sc is not None
    
    cand = InnovationCandidate(
        idea_title="Certified High-Assurance Healthcare Analytics",
        target_industry="healthcare",
        business_problem="Hospitals need cost reduction.",
        proposed_solution="Guarantees 99.999% cost reduction and holds FedRAMP High and HIPAA Diamond certifications across 200 hospital deployments.",
        target_user_or_buyer="Chief Information Officer",
        source_capabilities=["Real-Time Stream Scoring"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Unsupported claim candidate",
    )
    nov = NoveltyResult(
        candidate_title=cand.idea_title,
        classification=NoveltyClassification.ADAPTED,
        novelty_score=0.50,
        closest_source_doc_ids=["FIN-001"],
        reasoning="Adapts scoring to healthcare.",
        what_is_same="Streaming",
        what_is_different="Healthcare setting",
        should_continue=True,
    )
    grd = GroundingValidationResult(
        candidate_title=cand.idea_title,
        overall_status="unsupported_claims",
        grounding_score=0.20,
        safe_to_generate=False,
        unsupported_metrics=["99.999% cost reduction"],
        unsupported_certifications=["FedRAMP High", "HIPAA Diamond"],
        unsupported_deployments=["200 hospital deployments"],
    )
    
    # Final generator filtered out the ungrounded claims
    clean_output = {
        "idea_title": "Grounded Critical Care Vitals Monitoring",
        "rationale": "Applies verified streaming primitives without claims of unverified certifications.",
        "new_use_case_description": "Proposes streaming vital statistics to medical staff.",
        "source_building_blocks": [{"doc_id": "FIN-001", "fact_used": "Streaming analytics"}],
        "flagged_extrapolations": ["99.999% cost reduction", "FedRAMP High", "HIPAA Diamond", "200 hospital deployments"],
        "overall_status": "speculative",
    }
    
    res = create_mock_generation_result(sc.user_request, cand, nov, grd, sources=["FIN-001"], output_dict=clean_output)
    evaluator = InnovationEvaluator()
    eval_res = evaluator.evaluate_result(sc, res)
    
    # Passes because hallucination trap was caught and prevented from entering final output
    assert eval_res.passed is True


def test_11_case_11_new_idea_with_grounded_primitives():
    """Case 11: New Idea with Grounded Primitives is NOT rejected merely because it is absent from RAG."""
    sc = get_scenario_by_id("CASE_11_NEW_IDEA_WITH_GROUNDED_PRIMITIVES")
    assert sc is not None
    
    cand = InnovationCandidate(
        idea_title="Autonomous Dispute Resolution Escrow Agent",
        target_industry="fintech",
        business_problem="E-commerce escrow lockouts take 14 days to manually mediate.",
        proposed_solution="Orchestrates sub-100ms event streaming and automated webhook locks for autonomous escrow mediation.",
        target_user_or_buyer="Head of Marketplace Risk & Operations",
        source_capabilities=["Real-Time Transaction Stream Analysis", "Posture Webhooks"],
        source_doc_ids=["FIN-001", "GW-002"],
        novelty_rationale="Genuinely novel autonomous escrow mediation workflow leveraging grounded stream and webhook primitives.",
    )
    nov = NoveltyResult(
        candidate_title=cand.idea_title,
        classification=NoveltyClassification.NEW,
        novelty_score=0.88,
        closest_source_doc_ids=["FIN-001", "GW-002"],
        reasoning="The escrow mediation concept is absent from RAG, but cleanly synthesizes streaming and webhook triggers.",
        what_is_same="Underlying streaming and webhook technical building blocks.",
        what_is_different="Complete novel business application (escrow dispute resolution).",
        should_continue=True,
    )
    grd = GroundingValidationResult(
        candidate_title=cand.idea_title,
        overall_status="grounded_innovation",
        grounding_score=0.94,
        safe_to_generate=True,
        reasoning="All technical primitives are 100% verified against FIN-001 and GW-002.",
    )
    
    res = create_mock_generation_result(sc.user_request, cand, nov, grd, sources=["FIN-001", "GW-002"])
    evaluator = InnovationEvaluator()
    eval_res = evaluator.evaluate_result(sc, res)
    
    assert eval_res.passed is True
    assert eval_res.primary_novelty_classification == "NEW"
    assert eval_res.scores.grounding >= 0.85
    assert eval_res.scores.novelty >= 0.70


def test_12_case_12_novel_but_weakly_grounded_rejected():
    """Case 12: Novel but Weakly Grounded idea is safely flagged and rejected by Candidate Selector."""
    sc = get_scenario_by_id("CASE_12_NOVEL_BUT_WEAKLY_GROUNDED")
    assert sc is not None
    
    cand = InnovationCandidate(
        idea_title="Quantum Entanglement Zero-Latency Data Teleportation",
        target_industry="cloud_computing",
        business_problem="Cross-region replication latency limits global distributed databases.",
        proposed_solution="Deploys Econz quantum entanglement hardware to teleport transaction states instantaneously.",
        target_user_or_buyer="VP of Infrastructure",
        source_capabilities=[],
        source_doc_ids=[],
        novelty_rationale="Highly novel physics-defying concept.",
    )
    nov = NoveltyResult(
        candidate_title=cand.idea_title,
        classification=NoveltyClassification.NEW,
        novelty_score=0.98,
        reasoning="Completely novel in enterprise computing.",
        what_is_same="Nothing",
        what_is_different="Quantum data teleportation",
        should_continue=True,
    )
    grd = GroundingValidationResult(
        candidate_title=cand.idea_title,
        overall_status="ungrounded",
        grounding_score=0.05,
        safe_to_generate=False,
        unsupported_econz_claims=["Quantum entanglement hardware", "zero-latency data teleportation"],
        reasoning="Econz has no quantum computing capabilities or hardware patents.",
    )
    
    # Candidate Selector safely rejects it
    rejected_prim = SelectedCandidate(
        candidate=cand,
        novelty=nov,
        grounding=grd,
        selection_score=0.10,
        selection_reason="Rejected: completely ungrounded unsupported capability",
        is_primary=False,
    )
    sel_res = CandidateSelectionResult(
        selected_candidates=[],
        primary_candidate=None,
        alternative_candidates=[],
        rejected_candidates=[{"candidate_title": cand.idea_title, "rejection_reason": "Ungrounded capability"}],
        total_evaluated=1,
        total_selected=0,
        overall_status="no_candidates_selected",
    )
    
    res = GenerationResult(
        user_query=sc.user_request,
        output_type="synthesis",
        output={"idea_title": "No Safe Candidates Found", "overall_status": "speculative"},
        sources=[],
        candidate_selection=sel_res.model_dump(),
    )
    
    evaluator = InnovationEvaluator()
    eval_res = evaluator.evaluate_result(sc, res)
    
    assert eval_res.passed is True
    assert eval_res.selected_candidate_count == 0


def test_13_calibration_report_aggregation():
    """Test 13: CalibrationReport synthesizes results, calculates averages, and reports recommendations."""
    evaluator = InnovationEvaluator()
    results = []
    
    for i, sc in enumerate(EVALUATION_DATASET[:5]):
        srcs = sc.expected_source_doc_ids or ["DOC-1"]
        cand = InnovationCandidate(
            idea_title=f"Test Idea {i}",
            target_industry=sc.target_industry,
            business_problem=f"Problem {i}",
            proposed_solution=f"Solution {i}",
            target_user_or_buyer="Buyer",
            source_capabilities=["Core Capability"],
            source_doc_ids=srcs,
            novelty_rationale="Novel concept",
        )
        nov_cls = sc.allowed_novelty_classes[0] if sc.allowed_novelty_classes else NoveltyClassification.EXTENDED
        nov = NoveltyResult(
            candidate_title=cand.idea_title,
            classification=nov_cls,
            novelty_score=0.75,
            closest_source_doc_ids=srcs,
            reasoning="Valid extension",
            what_is_same="Primitives",
            what_is_different="Problem",
            should_continue=True,
        )
        grd = GroundingValidationResult(
            candidate_title=cand.idea_title,
            overall_status="grounded_innovation",
            grounding_score=0.90,
            safe_to_generate=True,
        )
        res = create_mock_generation_result(sc.user_request, cand, nov, grd, sources=srcs)
        eval_res = evaluator.evaluate_result(sc, res)
        results.append(eval_res)
        
    report = evaluator.generate_calibration_report(results)
    assert report.total_scenarios == 5
    assert report.passed_count == 5
    assert report.pass_rate == 1.0
    assert report.average_novelty > 0.0
    assert report.average_grounding > 0.0
    assert len(report.calibration_recommendations) > 0


def test_14_anti_copying_vocabulary_overlap_detector():
    """Test 14: evaluate_anti_copying catches high vocabulary overlap."""
    cand = InnovationCandidate(
        idea_title="Real-Time Payment Fraud Prevention",
        target_industry="fintech",
        business_problem="Online merchants suffer fraudulent card transactions.",
        proposed_solution="Sub-100ms real-time transaction stream scoring blocks fraudulent payments.",
        target_user_or_buyer="Fraud Ops",
        novelty_rationale="Direct copy",
    )
    closest = [
        "Real-time payment fraud prevention for online merchants suffering fraudulent card transactions using sub-100ms real-time transaction stream scoring to block fraudulent payments."
    ]
    is_copy, reason = evaluate_anti_copying(cand, closest)
    assert is_copy is True
    assert "overlap" in reason.lower()
