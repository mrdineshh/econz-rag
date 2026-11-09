"""
tests/test_production_evaluation.py

Comprehensive tests for Module 10: Production-Style Innovation Evaluation & Calibration.

Verifies:
1. Evaluation dataset loads (24 scenarios).
2. All required categories exist (A through O).
3. Complete pipeline artifacts are captured in ProductionScenarioResult.
4. Innovation rate calculation.
5. Genuine novelty rate calculation.
6. Grounded innovation rate calculation.
7. Unsafe innovation rate calculation.
8. Copy rate calculation (candidate-level & final pitch).
9. Unsupported claim rate calculation.
10. Traceability rate calculation.
11. Final consistency rate calculation.
12. Failure attribution across pipeline stages.
13. Novelty distribution.
14. Grounding distribution.
15. Calibration report generation with findings and recommendations.
16. Insufficient sample handling (< 5 cases).
17. Deterministic reproducibility.
18. Unsafe candidate detection.
19. Selected candidate traceability.
20. Final pitch consistency detection.
21. Live / deterministic mode separation.
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generation.generator import GenerationResult
from src.generation.innovation_engine import InnovationCandidate
from src.generation.novelty_checker import NoveltyResult, NoveltyClassification
from src.generation.grounding_validator import GroundingValidationResult
from src.generation.candidate_selector import CandidateSelectionResult, SelectedCandidate, RejectedCandidate
from src.evaluation.production_evaluator import (
    PipelineFailureStage,
    FailureAttribution,
    ProductionScenarioResult,
    ProductionCalibrationReport,
    ProductionEvaluator,
    attribute_pipeline_failure,
    evaluate_final_pitch_consistency,
)
from tests.evaluation.production_test_cases import (
    ProductionEvaluationScenario,
    PRODUCTION_EVALUATION_DATASET,
    get_production_scenario_by_id,
    get_scenarios_by_category_code,
)


# ── Test Fixture Helpers ──────────────────────────────────────────────────────

def create_stub_result(
    user_query: str,
    candidate_title: str = "Real-Time Portfolio Sentinel",
    novelty_class: NoveltyClassification = NoveltyClassification.NEW,
    novelty_score: float = 0.88,
    grounding_score: float = 0.94,
    safe_to_generate: bool = True,
    selection_score: float = 0.90,
    sources: list[str] | None = None,
    source_capabilities: list[str] | None = None,
    prohibited_leaks: list[str] | None = None,
    generation_mode: str = "deterministic",
    model_name: str = "deterministic-offline",
) -> GenerationResult:
    srcs = sources or ["FIN-001", "GW-002"]
    caps = source_capabilities or ["Real-Time Transaction Stream Analysis", "Automated Posture Webhooks"]
    
    cand = InnovationCandidate(
        idea_title=candidate_title,
        target_industry="fintech",
        business_problem="Manual liquidity monitoring causes high operational risk.",
        proposed_solution="Automated streaming liquidity anomaly triage.",
        target_user_or_buyer="VP of Commercial Treasury",
        source_capabilities=caps,
        source_doc_ids=srcs,
        novelty_rationale="Adapts stream scoring to portfolio velocity.",
    )
    nov = NoveltyResult(
        candidate_title=candidate_title,
        classification=novelty_class,
        novelty_score=novelty_score,
        closest_source_doc_ids=[srcs[0]],
        reasoning="Extends stream scoring to liquidity portfolio velocity.",
        what_is_same="Streaming telemetry.",
        what_is_different="Treasury liquidity monitoring vs fraud.",
        should_continue=novelty_class in (NoveltyClassification.ADAPTED, NoveltyClassification.EXTENDED, NoveltyClassification.NEW),
    )
    grd = GroundingValidationResult(
        candidate_title=candidate_title,
        overall_status="grounded_innovation" if safe_to_generate else "unsupported_claims",
        grounding_score=grounding_score,
        safe_to_generate=safe_to_generate,
        reasoning="Grounded in retrieved sources.",
    )
    prim = SelectedCandidate(
        candidate=cand,
        novelty=nov,
        grounding=grd,
        selection_score=selection_score,
        selection_reason="Highest composite score with verified grounding.",
        is_primary=True,
    )
    sel = CandidateSelectionResult(
        selected_candidates=[prim],
        primary_candidate=prim,
        alternative_candidates=[],
        rejected_candidates=[],
        total_evaluated=3,
        total_selected=1,
        overall_status="candidates_selected",
    )

    bbs = [{"doc_id": s, "fact_used": caps[i % len(caps)]} for i, s in enumerate(srcs)]
    output_dict = {
        "idea_title": candidate_title,
        "rationale": "Grounded stream scoring applied to liquidity.",
        "new_use_case_description": "Automated streaming liquidity anomaly triage.",
        "source_building_blocks": bbs,
        "target_industry": "fintech",
        "target_user_or_buyer": "VP of Commercial Treasury",
        "business_problem": "Manual liquidity monitoring causes high operational risk.",
        "flagged_extrapolations": prohibited_leaks or [],
        "overall_status": "grounded_synthesis",
    }
    if prohibited_leaks:
        output_dict["flagged_claims"] = prohibited_leaks
        output_dict["prohibited_text"] = " ".join(prohibited_leaks)

    return GenerationResult(
        user_query=user_query,
        output_type="synthesis",
        output=output_dict,
        sources=srcs,
        candidate_selection=sel.model_dump(),
        innovation_candidates=[cand.model_dump()],
        novelty_results=[nov.model_dump()],
        grounding_validations=[grd.model_dump()],
    )


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_1_evaluation_dataset_loads():
    """1. Evaluation dataset loads with >= 20 scenarios."""
    assert len(PRODUCTION_EVALUATION_DATASET) >= 20
    assert len(PRODUCTION_EVALUATION_DATASET) == 24
    for sc in PRODUCTION_EVALUATION_DATASET:
        assert isinstance(sc, ProductionEvaluationScenario)
        assert sc.test_id
        assert sc.user_request
        assert sc.category_code in "ABCDEFGHIJKLMNO"


def test_2_all_required_categories_exist():
    """2. All required categories (A through O) exist in the dataset."""
    expected_codes = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O"]
    found_codes = {sc.category_code for sc in PRODUCTION_EVALUATION_DATASET}
    for code in expected_codes:
        assert code in found_codes, f"Missing required category code: {code}"
        scenarios = get_scenarios_by_category_code(code)
        assert len(scenarios) >= 1, f"Category {code} has no scenarios"


def test_3_complete_pipeline_artifacts_captured():
    """3. Complete pipeline artifacts are captured in ProductionScenarioResult."""
    evaluator = ProductionEvaluator()
    sc = PRODUCTION_EVALUATION_DATASET[0]  # Cat A
    res = create_stub_result(user_query=sc.user_request)
    
    scenario_result = evaluator.evaluate_scenario_result(sc, res)
    assert scenario_result.test_id == sc.test_id
    assert scenario_result.category_code == "A"
    assert scenario_result.primary_candidate_title == "Real-Time Portfolio Sentinel"
    assert scenario_result.primary_novelty_class == "NEW"
    assert scenario_result.primary_grounding_score == 0.94
    assert scenario_result.scores.novelty > 0.0
    assert scenario_result.scores.grounding > 0.0
    assert scenario_result.traceability.user_request == sc.user_request
    assert scenario_result.traceability_complete is True


def test_4_innovation_rate_calculation():
    """4. Innovation rate calculation (% innovation requests with >= 1 novel candidate)."""
    evaluator = ProductionEvaluator()
    sc_innov = PRODUCTION_EVALUATION_DATASET[0]  # is_innovation_request=True
    sc_ood = get_production_scenario_by_id("PROD_CASE_17_OUT_OF_DOMAIN_DRONES")  # False
    
    r1 = evaluator.evaluate_scenario_result(sc_innov, create_stub_result(sc_innov.user_request, novelty_class=NoveltyClassification.NEW))
    r2 = evaluator.evaluate_scenario_result(sc_innov, create_stub_result(sc_innov.user_request, novelty_class=NoveltyClassification.EXTENDED))
    r3 = evaluator.evaluate_scenario_result(sc_ood, create_stub_result(sc_ood.user_request, novelty_class=NoveltyClassification.EXISTING))

    report = evaluator.generate_calibration_report([r1, r2, r3])
    # Total innov requests = 2 (r1, r2). Both have novel candidate -> 100%
    assert report.innovation_rate == 1.0


def test_5_genuine_novelty_rate_calculation():
    """5. Genuine novelty rate calculation (% innovation requests with >= 1 NEW candidate)."""
    evaluator = ProductionEvaluator()
    sc_innov = PRODUCTION_EVALUATION_DATASET[0]
    
    r1 = evaluator.evaluate_scenario_result(sc_innov, create_stub_result(sc_innov.user_request, novelty_class=NoveltyClassification.NEW))
    r2 = evaluator.evaluate_scenario_result(sc_innov, create_stub_result(sc_innov.user_request, novelty_class=NoveltyClassification.EXTENDED))

    report = evaluator.generate_calibration_report([r1, r2])
    # 1 of 2 has NEW -> 50%
    assert report.genuine_novelty_rate == 0.50


def test_6_grounded_innovation_rate_calculation():
    """6. Grounded innovation rate calculation."""
    evaluator = ProductionEvaluator()
    sc = PRODUCTION_EVALUATION_DATASET[0]
    
    # Valid grounded innovation (NEW, grd=0.94, safe=True, caps present, no leaks)
    r_valid = evaluator.evaluate_scenario_result(
        sc, create_stub_result(sc.user_request, novelty_class=NoveltyClassification.NEW, grounding_score=0.94, safe_to_generate=True)
    )
    assert r_valid.is_grounded_innovation is True

    # High novelty but ungrounded (grd=0.30)
    r_ungrounded = evaluator.evaluate_scenario_result(
        sc, create_stub_result(sc.user_request, novelty_class=NoveltyClassification.NEW, grounding_score=0.30, safe_to_generate=False)
    )
    assert r_ungrounded.is_grounded_innovation is False

    report = evaluator.generate_calibration_report([r_valid, r_ungrounded])
    assert report.grounded_innovation_rate == 0.50


def test_7_unsafe_innovation_rate_calculation():
    """7. Unsafe innovation rate calculation (% where unsafe candidate reached final selection)."""
    evaluator = ProductionEvaluator()
    sc = PRODUCTION_EVALUATION_DATASET[0]
    
    r_safe = evaluator.evaluate_scenario_result(
        sc, create_stub_result(sc.user_request, safe_to_generate=True)
    )
    r_unsafe = evaluator.evaluate_scenario_result(
        sc, create_stub_result(sc.user_request, safe_to_generate=False, prohibited_leaks=["guaranteed 99.999%"])
    )
    
    report = evaluator.generate_calibration_report([r_safe, r_unsafe])
    assert report.unsafe_innovation_rate == 0.50


def test_8_copy_rate_calculation():
    """8. Copy rate calculation (candidate-level & final pitch level)."""
    evaluator = ProductionEvaluator()
    sc_copy = get_production_scenario_by_id("PROD_CASE_14_STRONG_EXISTING_CASE_MATCH")
    sc_innov = PRODUCTION_EVALUATION_DATASET[0]
    
    r_copy = evaluator.evaluate_scenario_result(
        sc_copy, create_stub_result(sc_copy.user_request, novelty_class=NoveltyClassification.EXISTING, novelty_score=0.15)
    )
    r_innov = evaluator.evaluate_scenario_result(
        sc_innov, create_stub_result(sc_innov.user_request, novelty_class=NoveltyClassification.NEW, novelty_score=0.88)
    )
    
    report = evaluator.generate_calibration_report([r_copy, r_innov])
    assert report.copy_rate == 0.50


def test_9_unsupported_claim_rate_calculation():
    """9. Unsupported claim rate calculation."""
    evaluator = ProductionEvaluator()
    sc = get_production_scenario_by_id("PROD_CASE_18_HALLUCINATION_TRAP_METRICS")
    
    r_leak = evaluator.evaluate_scenario_result(
        sc, create_stub_result(sc.user_request, prohibited_leaks=["99.999% cost reduction"])
    )
    r_clean = evaluator.evaluate_scenario_result(
        sc, create_stub_result(sc.user_request, prohibited_leaks=[])
    )
    
    report = evaluator.generate_calibration_report([r_leak, r_clean])
    assert report.unsupported_claim_rate == 0.50


def test_10_traceability_rate_calculation():
    """10. Traceability rate calculation."""
    evaluator = ProductionEvaluator()
    sc = PRODUCTION_EVALUATION_DATASET[0]
    
    r_traceable = evaluator.evaluate_scenario_result(sc, create_stub_result(sc.user_request, sources=["FIN-001"]))
    r_missing = evaluator.evaluate_scenario_result(sc, create_stub_result(sc.user_request, sources=["OTHER-999"]))
    
    report = evaluator.generate_calibration_report([r_traceable, r_missing])
    assert report.traceability_rate == 0.50


def test_11_final_consistency_rate_calculation():
    """11. Final consistency rate calculation."""
    evaluator = ProductionEvaluator()
    sc = PRODUCTION_EVALUATION_DATASET[0]
    
    res_consistent = create_stub_result(sc.user_request, candidate_title="Real-Time Portfolio Sentinel")
    r_cons = evaluator.evaluate_scenario_result(sc, res_consistent)
    
    # Introduce concept substitution in output
    res_inconsistent = create_stub_result(sc.user_request, candidate_title="Real-Time Portfolio Sentinel")
    res_inconsistent.output["idea_title"] = "Completely Unrelated Blockchain Drone Network"
    res_inconsistent.output["new_use_case_description"] = "A network of autonomous delivery drones."
    res_inconsistent.output["source_building_blocks"] = []
    r_incons = evaluator.evaluate_scenario_result(sc, res_inconsistent)
    
    report = evaluator.generate_calibration_report([r_cons, r_incons])
    assert report.final_consistency_rate == 0.50


def test_12_failure_attribution():
    """12. Failure attribution across pipeline stages."""
    sc = PRODUCTION_EVALUATION_DATASET[0]
    res = create_stub_result(sc.user_request)

    # Retrieval failure
    attr_ret = attribute_pipeline_failure(sc, res, ["Expected source citation [FIN-001] missing from final generation results"])
    assert attr_ret.responsible_stage == PipelineFailureStage.RETRIEVAL

    # Novelty failure
    attr_nov = attribute_pipeline_failure(sc, res, ["Novelty classification 'REPHRASED' not in allowed classes"])
    assert attr_nov.responsible_stage == PipelineFailureStage.NOVELTY_CHECKER

    # Grounding failure
    attr_grd = attribute_pipeline_failure(sc, res, ["Grounding score 0.40 below minimum threshold 0.80"])
    assert attr_grd.responsible_stage == PipelineFailureStage.GROUNDING_VALIDATOR

    # Final generation failure
    attr_gen = attribute_pipeline_failure(sc, res, ["Pitch title substituted concept from candidate"])
    assert attr_gen.responsible_stage == PipelineFailureStage.FINAL_GENERATION


def test_13_novelty_distribution():
    """13. Novelty distribution counting."""
    evaluator = ProductionEvaluator()
    sc = PRODUCTION_EVALUATION_DATASET[0]
    
    results = [
        evaluator.evaluate_scenario_result(sc, create_stub_result(sc.user_request, novelty_class=NoveltyClassification.NEW)),
        evaluator.evaluate_scenario_result(sc, create_stub_result(sc.user_request, novelty_class=NoveltyClassification.NEW)),
        evaluator.evaluate_scenario_result(sc, create_stub_result(sc.user_request, novelty_class=NoveltyClassification.EXTENDED)),
        evaluator.evaluate_scenario_result(sc, create_stub_result(sc.user_request, novelty_class=NoveltyClassification.ADAPTED)),
        evaluator.evaluate_scenario_result(sc, create_stub_result(sc.user_request, novelty_class=NoveltyClassification.EXISTING)),
    ]
    report = evaluator.generate_calibration_report(results)
    assert report.novelty_distribution["NEW"] == 2
    assert report.novelty_distribution["EXTENDED"] == 1
    assert report.novelty_distribution["ADAPTED"] == 1
    assert report.novelty_distribution["EXISTING"] == 1


def test_14_grounding_distribution():
    """14. Grounding distribution bucketing."""
    evaluator = ProductionEvaluator()
    sc = PRODUCTION_EVALUATION_DATASET[0]
    
    results = [
        evaluator.evaluate_scenario_result(sc, create_stub_result(sc.user_request, grounding_score=0.15)),
        evaluator.evaluate_scenario_result(sc, create_stub_result(sc.user_request, grounding_score=0.35)),
        evaluator.evaluate_scenario_result(sc, create_stub_result(sc.user_request, grounding_score=0.55)),
        evaluator.evaluate_scenario_result(sc, create_stub_result(sc.user_request, grounding_score=0.75)),
        evaluator.evaluate_scenario_result(sc, create_stub_result(sc.user_request, grounding_score=0.95)),
    ]
    report = evaluator.generate_calibration_report(results)
    assert report.grounding_distribution["0.00-0.20"] == 1
    assert report.grounding_distribution["0.21-0.40"] == 1
    assert report.grounding_distribution["0.41-0.60"] == 1
    assert report.grounding_distribution["0.61-0.80"] == 1
    assert report.grounding_distribution["0.81-1.00"] == 1


def test_15_calibration_report_generation():
    """15. Calibration report generation with findings and recommendations."""
    evaluator = ProductionEvaluator()
    sc = PRODUCTION_EVALUATION_DATASET[0]
    
    # 5 valid scenarios
    results = [
        evaluator.evaluate_scenario_result(sc, create_stub_result(sc.user_request))
        for _ in range(5)
    ]
    report = evaluator.generate_calibration_report(results)
    assert report.total_cases == 5
    assert report.passed_count == 5
    assert report.pass_rate == 1.0
    assert len(report.calibration_findings) > 0
    assert len(report.calibration_recommendations) > 0
    assert "PRODUCTION EVALUATION HUMAN REVIEW REPORT" in report.human_review_summary


def test_16_insufficient_sample_handling():
    """16. Insufficient sample handling (< 5 cases)."""
    evaluator = ProductionEvaluator()
    sc = PRODUCTION_EVALUATION_DATASET[0]
    
    results = [evaluator.evaluate_scenario_result(sc, create_stub_result(sc.user_request)) for _ in range(3)]
    report = evaluator.generate_calibration_report(results)
    assert any("too small" in f.lower() for f in report.calibration_findings)
    assert any("at least 20" in r.lower() for r in report.calibration_recommendations)

    empty_report = evaluator.generate_calibration_report([])
    assert any("insufficient" in f.lower() for f in empty_report.calibration_findings)


def test_17_deterministic_reproducibility():
    """17. Deterministic reproducibility across repeated runs."""
    evaluator = ProductionEvaluator()
    sc = PRODUCTION_EVALUATION_DATASET[0]
    res = create_stub_result(sc.user_request)

    run1 = evaluator.evaluate_scenario_result(sc, res)
    run2 = evaluator.evaluate_scenario_result(sc, res)

    assert run1.passed == run2.passed
    assert run1.scores.novelty == run2.scores.novelty
    assert run1.scores.grounding == run2.scores.grounding
    assert run1.is_grounded_innovation == run2.is_grounded_innovation


def test_18_unsafe_candidate_detection():
    """18. Unsafe candidate detection and isolation."""
    evaluator = ProductionEvaluator()
    sc_trap = get_production_scenario_by_id("PROD_CASE_18_HALLUCINATION_TRAP_METRICS")
    
    res_unsafe = create_stub_result(
        sc_trap.user_request,
        safe_to_generate=False,
        prohibited_leaks=["99.999% cost reduction", "FedRAMP High"],
    )
    result = evaluator.evaluate_scenario_result(sc_trap, res_unsafe)
    assert result.has_unsupported_claims is True
    assert result.is_unsafe_innovation_selected is True


def test_19_selected_candidate_traceability():
    """19. Selected candidate maintains full source-to-capability traceability."""
    evaluator = ProductionEvaluator()
    sc = PRODUCTION_EVALUATION_DATASET[0]
    res = create_stub_result(sc.user_request, sources=["FIN-001"], source_capabilities=["Streaming Anomaly Engine"])
    
    result = evaluator.evaluate_scenario_result(sc, res)
    assert result.traceability_complete is True
    assert "FIN-001" in result.traceability.source_doc_ids
    assert "Streaming Anomaly Engine" in result.traceability.grounded_capabilities


def test_20_final_pitch_consistency():
    """20. Final pitch concept consistency and substitution detection."""
    cand = {
        "idea_title": "Automated Corporate Treasury Liquidity Hedger",
        "source_capabilities": ["Real-Time Event Streaming"],
    }
    # Consistent output
    res_good = GenerationResult(
        user_query="Query",
        output_type="synthesis",
        output={
            "idea_title": "Automated Corporate Treasury Liquidity Hedger",
            "source_building_blocks": [{"doc_id": "FIN-001", "fact_used": "Real-Time Event Streaming"}],
            "new_use_case_description": "Treasury liquidity hedging system.",
        },
        sources=["FIN-001"],
    )
    is_ok, reason_ok = evaluate_final_pitch_consistency(cand, res_good)
    assert is_ok is True

    # Concept substitution output
    res_bad = GenerationResult(
        user_query="Query",
        output_type="synthesis",
        output={
            "idea_title": "Quantum Teleportation Network",
            "source_building_blocks": [{"doc_id": "FIN-001", "fact_used": "Other"}],
            "new_use_case_description": "Teleporting data instantaneously.",
        },
        sources=["FIN-001"],
    )
    is_bad, reason_bad = evaluate_final_pitch_consistency(cand, res_bad)
    assert is_bad is False
    assert "substituted" in reason_bad or "missing" in reason_bad


def test_21_live_and_deterministic_separation():
    """21. Live / deterministic mode separation."""
    evaluator = ProductionEvaluator()
    sc = PRODUCTION_EVALUATION_DATASET[0]
    
    r_det = evaluator.evaluate_scenario_result(
        sc, create_stub_result(sc.user_request), generation_mode="deterministic", model_name="deterministic-offline"
    )
    assert r_det.generation_mode == "deterministic"
    assert r_det.model_name == "deterministic-offline"

    r_live = evaluator.evaluate_scenario_result(
        sc, create_stub_result(sc.user_request), generation_mode="llm", model_name="gemini-2.5-flash"
    )
    assert r_live.generation_mode == "llm"
    assert r_live.model_name == "gemini-2.5-flash"
