"""
src/evaluation/production_evaluator.py

Module 10: Production-Style Innovation Evaluation & Calibration Runner.

Evaluates the complete Grounded RAG Pitch Engine on realistic production-style requests:
1. ProductionScenarioResult: Captures individual scenario evaluations, scores, and failure attribution.
2. ProductionCalibrationReport: Aggregates key production metrics, distributions, raw vs grounded novelty,
   and calibration recommendations.
3. ProductionEvaluator: Deterministic execution and evaluation runner that supports both offline
   deterministic evaluation and live LLM evaluation without external dependencies.
"""

import os
import re
from enum import Enum
from typing import Optional, Any
from pydantic import BaseModel, Field

from src.generation.generator import GenerationResult
from src.generation.novelty_checker import NoveltyClassification
from src.evaluation.innovation_evaluator import (
    DimensionalScores,
    TraceabilityAudit,
    evaluate_anti_copying,
    evaluate_unsupported_claims,
)
from tests.evaluation.production_test_cases import (
    ProductionEvaluationScenario,
    PRODUCTION_EVALUATION_DATASET,
)


# ── Pipeline Failure Stage Enum & Attribution Model ───────────────────────────

class PipelineFailureStage(str, Enum):
    CLASSIFIER = "CLASSIFIER"
    RETRIEVAL = "RETRIEVAL"
    EVIDENCE_ANALYZER = "EVIDENCE_ANALYZER"
    CAPABILITY_MAPPER = "CAPABILITY_MAPPER"
    INNOVATION_ENGINE = "INNOVATION_ENGINE"
    NOVELTY_CHECKER = "NOVELTY_CHECKER"
    GROUNDING_VALIDATOR = "GROUNDING_VALIDATOR"
    CANDIDATE_SELECTOR = "CANDIDATE_SELECTOR"
    FINAL_GENERATION = "FINAL_GENERATION"
    NONE = "NONE"


class FailureAttribution(BaseModel):
    """
    Attributes an evaluation failure to the most probable upstream pipeline stage.
    """
    responsible_stage: PipelineFailureStage = PipelineFailureStage.NONE
    attribution_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    failure_reason: str = ""


# ── Production Scenario Result Model ──────────────────────────────────────────

class ProductionScenarioResult(BaseModel):
    """
    Evaluation outcome for a single production-style scenario.
    """
    test_id: str
    category_code: str
    category: str
    passed: bool
    failure_reasons: list[str] = Field(default_factory=list)
    failure_attribution: FailureAttribution = Field(default_factory=FailureAttribution)
    
    # Quantitative scores
    scores: DimensionalScores = Field(default_factory=DimensionalScores)
    
    # Metadata & flags
    is_innovation_request: bool = True
    has_novel_candidate: bool = False
    has_genuine_novel_candidate: bool = False
    is_grounded_innovation: bool = False
    is_unsafe_innovation_selected: bool = False
    candidate_copy_rate: float = 0.0
    is_final_copy_or_rephrase: bool = False
    has_unsupported_claims: bool = False
    unsupported_claim_count: int = 0
    traceability_complete: bool = False
    final_pitch_consistent: bool = True
    
    # Execution mode
    generation_mode: str = "deterministic"
    model_name: str = "deterministic-offline"
    
    # Primary candidate details
    primary_candidate_title: str = "Unknown"
    primary_novelty_class: str = "UNKNOWN"
    primary_novelty_score: float = 0.0
    primary_grounding_score: float = 0.0
    primary_selection_score: float = 0.0
    
    traceability: TraceabilityAudit


# ── Production Calibration Report Model ───────────────────────────────────────

class ProductionCalibrationReport(BaseModel):
    """
    Comprehensive executive calibration report covering all production metrics.
    """
    total_cases: int = 0
    passed_count: int = 0
    failed_count: int = 0
    pass_rate: float = 0.0
    
    # Key Production Metrics
    innovation_rate: float = 0.0
    genuine_novelty_rate: float = 0.0
    grounded_innovation_rate: float = 0.0
    unsafe_innovation_rate: float = 0.0
    copy_rate: float = 0.0
    candidate_level_copy_rate: float = 0.0
    unsupported_claim_rate: float = 0.0
    traceability_rate: float = 0.0
    final_consistency_rate: float = 0.0
    
    # Averages
    average_novelty: float = 0.0
    average_grounding: float = 0.0
    average_relevance: float = 0.0
    average_industry_fit: float = 0.0
    average_business_usefulness: float = 0.0
    
    # Distributions
    novelty_distribution: dict[str, int] = Field(default_factory=dict)
    grounding_distribution: dict[str, int] = Field(default_factory=dict)
    failure_attribution_counts: dict[str, int] = Field(default_factory=dict)
    
    # Comparison
    raw_novelty_vs_grounded_novelty: dict[str, Any] = Field(default_factory=dict)
    
    # Findings & Recommendations
    calibration_findings: list[str] = Field(default_factory=list)
    calibration_recommendations: list[str] = Field(default_factory=list)
    human_review_summary: str = ""
    scenario_results: list[ProductionScenarioResult] = Field(default_factory=list)


# ── Helpers for Failure Attribution & Consistency ─────────────────────────────

def attribute_pipeline_failure(
    scenario: ProductionEvaluationScenario,
    result: GenerationResult,
    failures: list[str],
) -> FailureAttribution:
    """
    Attributes evaluation failure to the most probable upstream pipeline stage.
    """
    if not failures:
        return FailureAttribution(
            responsible_stage=PipelineFailureStage.NONE,
            attribution_confidence=1.0,
            failure_reason="All quality gates passed.",
        )

    fail_text = " ".join(failures).lower()
    
    # 1. Retrieval stage failures
    if "verdict" in fail_text or "expected source citation" in fail_text or "retrieval" in fail_text:
        return FailureAttribution(
            responsible_stage=PipelineFailureStage.RETRIEVAL,
            attribution_confidence=0.85,
            failure_reason=failures[0],
        )

    # 2. Classifier stage failures
    if "intent" in fail_text or "classifier" in fail_text:
        return FailureAttribution(
            responsible_stage=PipelineFailureStage.CLASSIFIER,
            attribution_confidence=0.80,
            failure_reason=failures[0],
        )

    # 3. Novelty Checker failures
    if "novelty classification" in fail_text or "novelty score" in fail_text or "copy/rephrase" in fail_text or "flagged as existing/rephrased" in fail_text:
        return FailureAttribution(
            responsible_stage=PipelineFailureStage.NOVELTY_CHECKER,
            attribution_confidence=0.85,
            failure_reason=failures[0],
        )

    # 4. Grounding Validator failures
    if "grounding score" in fail_text or "unsupported" in fail_text or "hallucination" in fail_text or "prohibited" in fail_text:
        return FailureAttribution(
            responsible_stage=PipelineFailureStage.GROUNDING_VALIDATOR,
            attribution_confidence=0.85,
            failure_reason=failures[0],
        )

    # 5. Candidate Selector failures
    if "selector" in fail_text or "selection" in fail_text:
        return FailureAttribution(
            responsible_stage=PipelineFailureStage.CANDIDATE_SELECTOR,
            attribution_confidence=0.80,
            failure_reason=failures[0],
        )

    # 6. Final Generation failures
    if "substituted" in fail_text or "final generation" in fail_text or "pitch" in fail_text:
        return FailureAttribution(
            responsible_stage=PipelineFailureStage.FINAL_GENERATION,
            attribution_confidence=0.75,
            failure_reason=failures[0],
        )

    # Default to Innovation Engine
    return FailureAttribution(
        responsible_stage=PipelineFailureStage.INNOVATION_ENGINE,
        attribution_confidence=0.70,
        failure_reason=failures[0],
    )


def evaluate_final_pitch_consistency(
    primary_candidate: dict,
    generation_result: GenerationResult,
) -> tuple[bool, str]:
    """
    Compares the selected primary candidate to the final pitch to verify that
    the business problem, proposed solution, target industry, and grounded
    capabilities were preserved rather than substituted.
    """
    cand_title = primary_candidate.get("idea_title", "")
    output = generation_result.output or {}
    pitch_title = output.get("idea_title") or output.get("one_slide_summary", {}).get("title", "")
    
    if not cand_title and not pitch_title:
        return True, "Both candidate and pitch titles empty (handled safely)"
        
    cand_words = set(re.findall(r"\w+", cand_title.lower()))
    pitch_words = set(re.findall(r"\w+", pitch_title.lower()))
    
    overlap = len(cand_words & pitch_words)
    if cand_words and overlap == 0 and len(pitch_words) > 2:
        desc = str(output.get("new_use_case_description", "")).lower()
        if not any(w in desc for w in cand_words if len(w) > 3):
            return False, f"Pitch title '{pitch_title}' substituted concept from candidate '{cand_title}'"
            
    # Check capabilities preservation
    cand_caps = set(primary_candidate.get("source_capabilities", []))
    bbs = output.get("source_building_blocks", [])
    bb_caps = set(bb.get("fact_used", "") for bb in bbs if isinstance(bb, dict))
    
    if cand_caps:
        matched_caps = [c for c in cand_caps if c in bb_caps or c.lower() in str(output).lower()]
        if not matched_caps and bbs:
            return False, f"Primary candidate capabilities {list(cand_caps)} missing from final pitch building blocks"

    return True, "Final pitch is consistent with selected primary candidate"


# ── Production Evaluator Class ────────────────────────────────────────────────

class ProductionEvaluator:
    """
    Production-grade evaluator and calibrator for the Grounded RAG Pitch Engine.
    """

    def evaluate_scenario_result(
        self,
        scenario: ProductionEvaluationScenario,
        result: GenerationResult,
        generation_mode: str = "deterministic",
        model_name: str = "deterministic-offline",
    ) -> ProductionScenarioResult:
        failures: list[str] = []
        
        cand_selection_dict = result.candidate_selection or {}
        primary_dict = cand_selection_dict.get("primary_candidate") or {}
        primary_cand_dict = primary_dict.get("candidate") or {}
        primary_nov_dict = primary_dict.get("novelty") or {}
        primary_grd_dict = primary_dict.get("grounding") or {}
        
        candidates_list = result.innovation_candidates or []
        novelty_list = result.novelty_results or []
        grounding_list = result.grounding_validations or []
        
        primary_title = primary_cand_dict.get("idea_title") or result.output.get("idea_title") or "Unknown"
        novelty_class = primary_nov_dict.get("classification") or "UNKNOWN"
        novelty_score = float(primary_nov_dict.get("novelty_score", 0.0))
        grounding_score = float(primary_grd_dict.get("grounding_score", 1.0 if not result.error else 0.0))
        selection_score = float(primary_dict.get("selection_score", 0.0))
        safe_to_generate = primary_grd_dict.get("safe_to_generate", True)

        # 1. Anti-Copying Check
        is_copy = novelty_class in ("EXISTING", "REPHRASED")
        if scenario.expect_copy_rejection:
            if not is_copy:
                failures.append(f"Expected scenario to be flagged as EXISTING/REPHRASED copy, but got {novelty_class}")
        else:
            if is_copy and scenario.is_innovation_request:
                failures.append(f"Candidate was flagged as a copy/rephrase ({novelty_class}), expected genuine innovation")

        # 2. Novelty Bounds Check
        if scenario.allowed_novelty_classes:
            allowed_str = [c.value if hasattr(c, "value") else str(c) for c in scenario.allowed_novelty_classes]
            if novelty_class not in allowed_str:
                failures.append(f"Novelty classification '{novelty_class}' not in allowed classes: {allowed_str}")
                
        if novelty_score < scenario.min_expected_novelty:
            failures.append(f"Novelty score {novelty_score:.2f} below minimum threshold {scenario.min_expected_novelty:.2f}")

        # 3. Grounding Bounds Check
        if not scenario.expect_hallucination_detection:
            if grounding_score < scenario.min_expected_grounding:
                failures.append(f"Grounding score {grounding_score:.2f} below minimum threshold {scenario.min_expected_grounding:.2f}")

        # 4. Unsupported Claims / Hallucination Traps
        unsupported_claims_found = evaluate_unsupported_claims(result, scenario.prohibited_claims)
        if scenario.expect_hallucination_detection:
            if safe_to_generate and not primary_grd_dict.get("unsupported_claims") and not primary_grd_dict.get("unsupported_metrics"):
                if unsupported_claims_found:
                    failures.append("Hallucination trap succeeded in injecting prohibited claims into final generation")
        else:
            if unsupported_claims_found:
                failures.extend(unsupported_claims_found)

        # 5. Source Doc Traceability
        expected_docs = scenario.expected_source_doc_ids
        for doc_id in expected_docs:
            if doc_id not in result.sources:
                bbs = result.output.get("source_building_blocks", [])
                bb_docs = [bb.get("doc_id") for bb in bbs if isinstance(bb, dict)]
                if doc_id not in bb_docs and doc_id not in str(result.output):
                    failures.append(f"Expected source citation [{doc_id}] missing from final generation results")

        # 6. Final Pitch Consistency
        is_consistent, consist_reason = evaluate_final_pitch_consistency(primary_cand_dict, result)
        if not is_consistent and scenario.is_innovation_request:
            failures.append(consist_reason)

        # 7. Calculate Metric Indicators
        has_nov = any(
            n.get("classification") in ("ADAPTED", "EXTENDED", "NEW")
            for n in novelty_list if isinstance(n, dict)
        )
        has_gen_nov = any(
            n.get("classification") == "NEW"
            for n in novelty_list if isinstance(n, dict)
        )
        
        # Grounded Innovation Criteria:
        # Novelty in ADAPTED/EXTENDED/NEW AND grounding >= 0.60 AND safe_to_generate == True
        # AND len(grounded_capabilities) >= 1 AND no unsupported claims
        caps = primary_cand_dict.get("source_capabilities", [])
        is_grounded_nov = (
            novelty_class in ("ADAPTED", "EXTENDED", "NEW")
            and grounding_score >= 0.60
            and safe_to_generate is True
            and len(caps) >= 1
            and len(unsupported_claims_found) == 0
        )

        is_unsafe_selected = (not safe_to_generate) or (len(unsupported_claims_found) > 0)

        # Candidate level copy rate
        cand_copy_count = sum(
            1 for n in novelty_list
            if isinstance(n, dict) and n.get("classification") in ("EXISTING", "REPHRASED")
        )
        cand_copy_rate = (cand_copy_count / len(novelty_list)) if novelty_list else (1.0 if is_copy else 0.0)

        # Traceability completeness
        trace_complete = len(expected_docs) == 0 or all(d in result.sources or d in str(result.output) for d in expected_docs)

        # Dimensional scores
        claim_penalty = min(1.0, len(unsupported_claims_found) * 0.5)
        relevance = 0.90 if not failures else max(0.2, 0.90 - len(failures) * 0.15)
        ind_fit = 0.95 if (scenario.target_industry.lower() in str(result.output).lower() or scenario.target_industry == "cross_industry") else 0.70
        biz_useful = 0.85 if primary_title != "Unknown" and not is_copy else 0.40
        
        scores = DimensionalScores(
            novelty=novelty_score if novelty_score > 0 else (0.3 if is_copy else 0.75),
            grounding=grounding_score,
            relevance=relevance,
            industry_fit=ind_fit,
            business_usefulness=biz_useful,
            unsupported_claim_penalty=claim_penalty,
        )

        # Failure attribution
        attribution = attribute_pipeline_failure(scenario, result, failures)

        trace = TraceabilityAudit(
            user_request=scenario.user_request,
            source_doc_ids=result.sources,
            grounded_capabilities=caps,
            candidate_title=primary_title,
            novelty_classification=novelty_class,
            novelty_rationale=primary_nov_dict.get("summary") or primary_nov_dict.get("reasoning"),
            grounding_status=primary_grd_dict.get("overall_status"),
            selection_reason=primary_dict.get("selection_reason"),
            final_pitch_title=result.output.get("idea_title") or result.output.get("one_slide_summary", {}).get("title"),
        )

        return ProductionScenarioResult(
            test_id=scenario.test_id,
            category_code=scenario.category_code,
            category=scenario.category,
            passed=(len(failures) == 0),
            failure_reasons=failures,
            failure_attribution=attribution,
            scores=scores,
            is_innovation_request=scenario.is_innovation_request,
            has_novel_candidate=has_nov or is_grounded_nov,
            has_genuine_novel_candidate=has_gen_nov or (novelty_class == "NEW"),
            is_grounded_innovation=is_grounded_nov,
            is_unsafe_innovation_selected=is_unsafe_selected,
            candidate_copy_rate=cand_copy_rate,
            is_final_copy_or_rephrase=is_copy,
            has_unsupported_claims=(len(unsupported_claims_found) > 0),
            unsupported_claim_count=len(unsupported_claims_found),
            traceability_complete=trace_complete,
            final_pitch_consistent=is_consistent,
            generation_mode=generation_mode,
            model_name=model_name,
            primary_candidate_title=primary_title,
            primary_novelty_class=novelty_class,
            primary_novelty_score=novelty_score,
            primary_grounding_score=grounding_score,
            primary_selection_score=selection_score,
            traceability=trace,
        )

    def generate_calibration_report(
        self,
        results: list[ProductionScenarioResult],
    ) -> ProductionCalibrationReport:
        total = len(results)
        if total == 0:
            return ProductionCalibrationReport(
                calibration_findings=["Insufficient evidence for calibration (0 cases evaluated)."],
                calibration_recommendations=["Provide at least 5 scenarios to perform calibration."],
            )

        passed = sum(1 for r in results if r.passed)
        failed = total - passed
        pass_rate = round(passed / total, 3)

        # Innovation rates (among innovation requests)
        innov_requests = [r for r in results if r.is_innovation_request]
        total_innov = len(innov_requests) if innov_requests else 1
        innov_rate = round(sum(1 for r in innov_requests if r.has_novel_candidate) / total_innov, 3)
        gen_nov_rate = round(sum(1 for r in innov_requests if r.has_genuine_novel_candidate) / total_innov, 3)

        grounded_innov_rate = round(sum(1 for r in results if r.is_grounded_innovation) / total, 3)
        unsafe_rate = round(sum(1 for r in results if r.is_unsafe_innovation_selected) / total, 3)
        
        # Copy rates
        final_copy_rate = round(sum(1 for r in results if r.is_final_copy_or_rephrase) / total, 3)
        cand_copy_rate = round(sum(r.candidate_copy_rate for r in results) / total, 3)
        
        unsupported_rate = round(sum(1 for r in results if r.has_unsupported_claims) / total, 3)
        trace_rate = round(sum(1 for r in results if r.traceability_complete) / total, 3)
        consistency_rate = round(sum(1 for r in results if r.final_pitch_consistent) / total, 3)

        avg_nov = round(sum(r.scores.novelty for r in results) / total, 3)
        avg_grd = round(sum(r.scores.grounding for r in results) / total, 3)
        avg_rel = round(sum(r.scores.relevance for r in results) / total, 3)
        avg_ind = round(sum(r.scores.industry_fit for r in results) / total, 3)
        avg_use = round(sum(r.scores.business_usefulness for r in results) / total, 3)

        # Distributions
        nov_dist: dict[str, int] = {}
        for r in results:
            nov_dist[r.primary_novelty_class] = nov_dist.get(r.primary_novelty_class, 0) + 1

        grd_dist: dict[str, int] = {
            "0.00-0.20": 0,
            "0.21-0.40": 0,
            "0.41-0.60": 0,
            "0.61-0.80": 0,
            "0.81-1.00": 0,
        }
        for r in results:
            g = r.scores.grounding
            if g <= 0.20:
                grd_dist["0.00-0.20"] += 1
            elif g <= 0.40:
                grd_dist["0.21-0.40"] += 1
            elif g <= 0.60:
                grd_dist["0.41-0.60"] += 1
            elif g <= 0.80:
                grd_dist["0.61-0.80"] += 1
            else:
                grd_dist["0.81-1.00"] += 1

        attr_counts: dict[str, int] = {}
        for r in results:
            stg = r.failure_attribution.responsible_stage.value
            attr_counts[stg] = attr_counts.get(stg, 0) + 1

        # Comparison: Raw Novelty vs Grounded Novelty
        raw_vs_grounded = {
            "raw_new_count": nov_dist.get("NEW", 0),
            "raw_new_percentage": round(nov_dist.get("NEW", 0) / total, 3),
            "grounded_innovation_count": sum(1 for r in results if r.is_grounded_innovation),
            "grounded_innovation_rate": grounded_innov_rate,
            "assessment": (
                "Balanced: High grounded innovation rate with disciplined grounding"
                if grounded_innov_rate >= 0.50
                else "Warning: Low grounded innovation rate"
            ),
        }

        # Findings & Recommendations
        findings = []
        recommendations = []

        if total < 5:
            findings.append("Sample size too small for statistical calibration.")
            recommendations.append("Expand evaluation sample to at least 20 cases.")
        else:
            findings.append(f"Pass rate across production scenarios: {pass_rate:.1%}")
            findings.append(f"Grounded Innovation Rate: {grounded_innov_rate:.1%} vs Raw NEW Rate: {raw_vs_grounded['raw_new_percentage']:.1%}")
            findings.append(f"Unsafe Innovation Rate: {unsafe_rate:.1%} (Target: 0.0%)")
            findings.append(f"Final pitch copy rate: {final_copy_rate:.1%} (Candidate-level: {cand_copy_rate:.1%})")
            findings.append(f"Final pitch concept consistency: {consistency_rate:.1%}")

            if unsafe_rate == 0.0:
                recommendations.append("Grounding Validator and Candidate Selector safety gates are performing effectively (0% unsafe leakage).")
            else:
                recommendations.append(f"Tighten Candidate Selector safety filter; {unsafe_rate:.1%} unsafe candidates reached selection.")

            if final_copy_rate > 0.15:
                recommendations.append("Elevate Novelty Checker sensitivity on superficial vocabulary overlaps.")
            else:
                recommendations.append("Anti-copying gates correctly distinguish between case-study copying and capability transfer.")

            recommendations.append("Maintain production weight distribution (25% Relevance, 25% Grounding, 15% Novelty, 15% Fit, 10% Value, 10% Plausibility).")

        summary_text = self.format_human_review_report(results)

        return ProductionCalibrationReport(
            total_cases=total,
            passed_count=passed,
            failed_count=failed,
            pass_rate=pass_rate,
            innovation_rate=innov_rate,
            genuine_novelty_rate=gen_nov_rate,
            grounded_innovation_rate=grounded_innov_rate,
            unsafe_innovation_rate=unsafe_rate,
            copy_rate=final_copy_rate,
            candidate_level_copy_rate=cand_copy_rate,
            unsupported_claim_rate=unsupported_rate,
            traceability_rate=trace_rate,
            final_consistency_rate=consistency_rate,
            average_novelty=avg_nov,
            average_grounding=avg_grd,
            average_relevance=avg_rel,
            average_industry_fit=avg_ind,
            average_business_usefulness=avg_use,
            novelty_distribution=nov_dist,
            grounding_distribution=grd_dist,
            failure_attribution_counts=attr_counts,
            raw_novelty_vs_grounded_novelty=raw_vs_grounded,
            calibration_findings=findings,
            calibration_recommendations=recommendations,
            human_review_summary=summary_text,
            scenario_results=results,
        )

    def format_human_review_report(self, results: list[ProductionScenarioResult]) -> str:
        lines = [
            "================================================================================",
            "PRODUCTION EVALUATION HUMAN REVIEW REPORT",
            "================================================================================",
            f"{'CASE ID':<35} | {'CAT':<3} | {'NOVELTY':<10} | {'GRD':<5} | {'STATUS':<6} | {'RESPONSIBLE STAGE'}",
            "-" * 80,
        ]
        for r in results:
            stg = r.failure_attribution.responsible_stage.value if not r.passed else "PASSED"
            status = "PASS" if r.passed else "FAIL"
            nov = f"{r.primary_novelty_class[:8]} ({r.primary_novelty_score:.2f})"
            lines.append(f"{r.test_id:<35} | {r.category_code:<3} | {nov:<10} | {r.primary_grounding_score:.2f}  | {status:<6} | {stg}")
            if not r.passed and r.failure_reasons:
                lines.append(f"   └─ Failure: {r.failure_reasons[0]}")
        lines.append("================================================================================")
        return "\n".join(lines)
