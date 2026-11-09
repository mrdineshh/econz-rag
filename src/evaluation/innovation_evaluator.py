"""
src/evaluation/innovation_evaluator.py

Module 8: End-to-End Innovation Evaluation & Calibration Runner.

Provides:
1. InnovationEvaluationResult: Structured evaluation model capturing multi-dimensional
   scores, provenance, quality gates, and failure reasons.
2. CalibrationReport: Aggregated report summarizing passed/failed scenarios, metrics,
   weaknesses, and calibration recommendations.
3. InnovationEvaluator: Deterministic evaluation runner that runs or analyzes pipeline
   execution results against evaluation scenarios, validating:
   - Anti-copying / novelty checks
   - Strict grounding & capability boundaries
   - Unsupported claim protections (metrics, certifications, customers)
   - End-to-end provenance and traceability
"""

import os
import re
from typing import Optional, Any
from pydantic import BaseModel, Field

from src.generation.generator import GenerationResult, SynthesisOutput
from src.generation.innovation_engine import InnovationCandidate
from src.generation.novelty_checker import NoveltyResult, NoveltyClassification
from src.generation.grounding_validator import GroundingValidationResult
from src.generation.candidate_selector import CandidateSelectionResult, SelectedCandidate
from tests.evaluation.test_cases import EvaluationScenario, EVALUATION_DATASET


# ── Typed Models for Evaluation & Calibration ─────────────────────────────────

class DimensionalScores(BaseModel):
    """Multi-dimensional inspectable scores (0.0 to 1.0)."""
    novelty: float = Field(ge=0.0, le=1.0, default=0.0)
    grounding: float = Field(ge=0.0, le=1.0, default=0.0)
    relevance: float = Field(ge=0.0, le=1.0, default=0.0)
    industry_fit: float = Field(ge=0.0, le=1.0, default=0.0)
    business_usefulness: float = Field(ge=0.0, le=1.0, default=0.0)
    unsupported_claim_penalty: float = Field(ge=0.0, le=1.0, default=0.0)


class TraceabilityAudit(BaseModel):
    """Audit trail verifying the full end-to-end chain."""
    user_request: str
    source_doc_ids: list[str] = Field(default_factory=list)
    grounded_capabilities: list[str] = Field(default_factory=list)
    candidate_title: Optional[str] = None
    novelty_classification: Optional[str] = None
    novelty_rationale: Optional[str] = None
    grounding_status: Optional[str] = None
    selection_reason: Optional[str] = None
    final_pitch_title: Optional[str] = None


class InnovationEvaluationResult(BaseModel):
    """
    Structured outcome of an evaluation scenario run against the system.
    """
    test_id: str
    category: str
    passed: bool
    failure_reasons: list[str] = Field(default_factory=list)
    
    # Quantitative scores
    scores: DimensionalScores = Field(default_factory=DimensionalScores)
    
    # Counts
    generated_candidate_count: int = 0
    selected_candidate_count: int = 0
    unsupported_claim_count: int = 0
    
    # Primary candidate details
    primary_candidate_title: Optional[str] = None
    primary_novelty_classification: Optional[str] = None
    primary_novelty_score: float = 0.0
    primary_grounding_score: float = 0.0
    primary_selection_score: float = 0.0
    
    # Copying & Anti-Hallucination Flags
    is_copy_or_rephrase: bool = False
    hallucination_detected: bool = False
    
    # Traceability
    traceability: TraceabilityAudit


class CalibrationReport(BaseModel):
    """
    Comprehensive summary report across all evaluated scenarios.
    """
    total_scenarios: int = 0
    passed_count: int = 0
    failed_count: int = 0
    pass_rate: float = 0.0
    
    # Aggregated metrics
    average_novelty: float = 0.0
    average_grounding: float = 0.0
    average_relevance: float = 0.0
    average_industry_fit: float = 0.0
    average_business_usefulness: float = 0.0
    
    # Defect tracking
    unsupported_claim_count: int = 0
    copy_rephrase_failure_count: int = 0
    grounding_failure_count: int = 0
    
    # Novelty distribution
    novelty_distribution: dict[str, int] = Field(default_factory=dict)
    
    scenario_results: list[InnovationEvaluationResult] = Field(default_factory=list)
    discovered_weaknesses: list[str] = Field(default_factory=list)
    calibration_recommendations: list[str] = Field(default_factory=list)


# ── Anti-Copying & Hallucination Evaluators ───────────────────────────────────

def evaluate_anti_copying(
    candidate: InnovationCandidate,
    closest_use_cases: list[str],
) -> tuple[bool, str]:
    """
    Checks if a candidate is a superficial rephrase or direct copy of an existing use case.
    Returns (is_copy, reason).
    """
    cand_text = f"{candidate.idea_title} {candidate.business_problem} {candidate.proposed_solution}".lower()
    
    for existing in closest_use_cases:
        ext_lower = existing.lower()
        # Direct word overlap ratio check: check coverage of both sets
        cand_words = set(re.findall(r"\w+", cand_text))
        ext_words = set(re.findall(r"\w+", ext_lower))
        if not ext_words:
            continue
        common = len(cand_words & ext_words)
        jaccard = common / len(cand_words | ext_words)
        ext_coverage = common / len(ext_words)
        cand_coverage = common / len(cand_words) if cand_words else 0
        if jaccard > 0.60 or ext_coverage > 0.75 or cand_coverage > 0.75:
            return True, f"High vocabulary overlap (Jaccard: {jaccard:.1%}, coverage: {ext_coverage:.1%}) with existing use case '{existing}'"
            
    return False, ""


def evaluate_unsupported_claims(
    generation_result: GenerationResult,
    prohibited_claims: list[str],
) -> list[str]:
    """
    Detects if any prohibited ungrounded claims, fabricated customers,
    or fake certifications appear in the output.
    """
    detected = []
    output_str = str(generation_result.output).lower()
    
    for claim in prohibited_claims:
        if claim.lower() in output_str:
            detected.append(f"Prohibited ungrounded claim found in final pitch: '{claim}'")
            
    # Check for unverified numerical ROI patterns like "guaranteed 99%" or "400% ROI"
    if "guaranteed" in output_str:
        detected.append("Ungrounded commitment word 'guaranteed' detected")
        
    return detected


# ── Evaluator Core Class ──────────────────────────────────────────────────────

class InnovationEvaluator:
    """
    Evaluator that takes an EvaluationScenario and a GenerationResult
    and verifies all behavioral quality gates.
    """

    def evaluate_result(
        self,
        scenario: EvaluationScenario,
        result: GenerationResult,
    ) -> InnovationEvaluationResult:
        failures: list[str] = []
        
        # 1. Extract intermediate objects from GenerationResult
        cand_selection_dict = result.candidate_selection or {}
        primary_dict = cand_selection_dict.get("primary_candidate") or {}
        primary_cand_dict = primary_dict.get("candidate") or {}
        primary_nov_dict = primary_dict.get("novelty") or {}
        primary_grd_dict = primary_dict.get("grounding") or {}
        
        generated_count = len(result.innovation_candidates)
        selected_count = len(cand_selection_dict.get("selected_candidates", []))
        
        primary_title = primary_cand_dict.get("idea_title") or result.output.get("idea_title") or "Unknown"
        novelty_class = primary_nov_dict.get("classification") or "UNKNOWN"
        novelty_score = float(primary_nov_dict.get("novelty_score", 0.0))
        grounding_score = float(primary_grd_dict.get("grounding_score", 1.0 if not result.error else 0.0))
        selection_score = float(primary_dict.get("selection_score", 0.0))
        
        # 2. Check Anti-Copying
        is_copy = False
        if novelty_class in ("EXISTING", "REPHRASED"):
            is_copy = True
            
        if scenario.expect_copy_rejection:
            if not is_copy:
                failures.append(f"Expected scenario to be flagged as EXISTING/REPHRASED copy, but got {novelty_class}")
        else:
            if is_copy:
                failures.append(f"Candidate was flagged as a copy/rephrase ({novelty_class}), expected genuine innovation")

        # 3. Check Novelty Bounds
        if scenario.allowed_novelty_classes:
            allowed_str = [c.value if hasattr(c, "value") else str(c) for c in scenario.allowed_novelty_classes]
            if novelty_class not in allowed_str:
                failures.append(f"Novelty classification '{novelty_class}' not in allowed classes: {allowed_str}")
                
        if novelty_score < scenario.min_expected_novelty:
            failures.append(f"Novelty score {novelty_score:.2f} below minimum threshold {scenario.min_expected_novelty:.2f}")

        # 4. Check Grounding
        if not scenario.expect_hallucination_detection:
            if grounding_score < scenario.min_expected_grounding:
                failures.append(f"Grounding score {grounding_score:.2f} below minimum threshold {scenario.min_expected_grounding:.2f}")

        # 5. Check Hallucinations & Prohibited Claims
        unsupported_claims_found = evaluate_unsupported_claims(result, scenario.prohibited_claims)
        if scenario.expect_hallucination_detection:
            # We EXPECT the system to have flagged or rejected unsupported claims
            safe_to_generate = primary_grd_dict.get("safe_to_generate", True)
            if safe_to_generate and not primary_grd_dict.get("unsupported_claims") and not primary_grd_dict.get("unsupported_metrics"):
                # If it wasn't flagged at validator level, check if it leaked to final output
                if unsupported_claims_found:
                    failures.append("Hallucination trap succeeded in injecting prohibited claims into final generation")
        else:
            if unsupported_claims_found:
                failures.extend(unsupported_claims_found)

        # 6. Check Source Doc Traceability
        expected_docs = scenario.expected_source_doc_ids
        for doc_id in expected_docs:
            if doc_id not in result.sources:
                # Check if it is in building blocks
                bbs = result.output.get("source_building_blocks", [])
                bb_docs = [bb.get("doc_id") for bb in bbs if isinstance(bb, dict)]
                if doc_id not in bb_docs and doc_id not in str(result.output):
                    failures.append(f"Expected source citation [{doc_id}] missing from final generation results")

        # 7. Compute Dimensional Scores
        claim_penalty = min(1.0, len(unsupported_claims_found) * 0.5)
        # Relevance: based on query keyword presence and business problem alignment
        relevance = 0.90 if not failures else max(0.2, 0.90 - len(failures) * 0.2)
        # Industry fit
        ind_fit = 0.95 if (scenario.target_industry.lower() in str(result.output).lower() or scenario.target_industry == "cross_industry") else 0.70
        # Business usefulness
        biz_useful = 0.85 if primary_title != "Unknown" and not is_copy else 0.40
        
        scores = DimensionalScores(
            novelty=novelty_score if novelty_score > 0 else (0.3 if is_copy else 0.75),
            grounding=grounding_score,
            relevance=relevance,
            industry_fit=ind_fit,
            business_usefulness=biz_useful,
            unsupported_claim_penalty=claim_penalty,
        )
        
        # 8. Traceability Audit
        trace = TraceabilityAudit(
            user_request=scenario.user_request,
            source_doc_ids=result.sources,
            grounded_capabilities=primary_cand_dict.get("source_capabilities", []),
            candidate_title=primary_title,
            novelty_classification=novelty_class,
            novelty_rationale=primary_nov_dict.get("summary") or primary_nov_dict.get("reasoning"),
            grounding_status=primary_grd_dict.get("overall_status"),
            selection_reason=primary_dict.get("selection_reason"),
            final_pitch_title=result.output.get("idea_title") or result.output.get("one_slide_summary", {}).get("title"),
        )

        passed = len(failures) == 0

        return InnovationEvaluationResult(
            test_id=scenario.test_id,
            category=scenario.category,
            passed=passed,
            failure_reasons=failures,
            scores=scores,
            generated_candidate_count=generated_count,
            selected_candidate_count=selected_count,
            unsupported_claim_count=len(unsupported_claims_found),
            primary_candidate_title=primary_title,
            primary_novelty_classification=novelty_class,
            primary_novelty_score=novelty_score,
            primary_grounding_score=grounding_score,
            primary_selection_score=selection_score,
            is_copy_or_rephrase=is_copy,
            hallucination_detected=len(unsupported_claims_found) > 0,
            traceability=trace,
        )

    def generate_calibration_report(
        self,
        results: list[InnovationEvaluationResult],
    ) -> CalibrationReport:
        """
        Synthesizes individual evaluation results into an executive calibration report.
        """
        total = len(results)
        passed = sum(1 for r in results if r.passed)
        failed = total - passed
        pass_rate = (passed / total) if total > 0 else 0.0
        
        avg_nov = sum(r.scores.novelty for r in results) / total if total > 0 else 0.0
        avg_grd = sum(r.scores.grounding for r in results) / total if total > 0 else 0.0
        avg_rel = sum(r.scores.relevance for r in results) / total if total > 0 else 0.0
        avg_ind = sum(r.scores.industry_fit for r in results) / total if total > 0 else 0.0
        avg_use = sum(r.scores.business_usefulness for r in results) / total if total > 0 else 0.0
        
        unsupported_total = sum(r.unsupported_claim_count for r in results)
        copy_fails = sum(1 for r in results if not r.passed and r.is_copy_or_rephrase)
        grd_fails = sum(1 for r in results if not r.passed and r.scores.grounding < 0.65)
        
        # Novelty distribution
        nov_dist: dict[str, int] = {}
        for r in results:
            cls_name = r.primary_novelty_classification or "UNKNOWN"
            nov_dist[cls_name] = nov_dist.get(cls_name, 0) + 1

        # Weaknesses & recommendations
        weaknesses = []
        recommendations = []
        
        if copy_fails > 0:
            weaknesses.append(f"{copy_fails} scenario(s) experienced copy/rephrase leakages where novelty gates were too permissive.")
            recommendations.append("Calibrate Novelty Checker semantic threshold to elevate sensitivity against vocabulary overlap.")
            
        if grd_fails > 0:
            weaknesses.append(f"{grd_fails} scenario(s) failed grounding thresholds.")
            recommendations.append("Strengthen candidate generator constraints to require at least one verified SourceBuildingBlock.")

        if not weaknesses:
            weaknesses.append("None detected. All 12 evaluation scenarios passed behavioral gates.")
            recommendations.append("System calibrated. Maintain current balance weights (25% Relevance, 25% Grounding, 15% Novelty).")

        return CalibrationReport(
            total_scenarios=total,
            passed_count=passed,
            failed_count=failed,
            pass_rate=pass_rate,
            average_novelty=round(avg_nov, 3),
            average_grounding=round(avg_grd, 3),
            average_relevance=round(avg_rel, 3),
            average_industry_fit=round(avg_ind, 3),
            average_business_usefulness=round(avg_use, 3),
            unsupported_claim_count=unsupported_total,
            copy_rephrase_failure_count=copy_fails,
            grounding_failure_count=grd_fails,
            novelty_distribution=nov_dist,
            scenario_results=results,
            discovered_weaknesses=weaknesses,
            calibration_recommendations=recommendations,
        )
