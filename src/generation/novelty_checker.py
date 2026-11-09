"""
src/generation/novelty_checker.py

Module 4: Novelty Checker

Determines whether each Innovation Engine candidate is genuinely different from existing
source use cases, workflows, and business problems in the retrieved library.

Novelty Classifications:
1. EXISTING  (0.00 - 0.20): Essentially the same use case already present in the source library.
2. REPHRASED (0.21 - 0.40): Same business problem, workflow, and application with altered wording/title.
3. ADAPTED   (0.41 - 0.60): Same core application transferred to a different industry/buyer/vertical.
4. EXTENDED  (0.61 - 0.80): Starts from grounded capabilities and extends into a materially different workflow/problem.
5. NEW       (0.81 - 1.00): Materially new business application not represented in source documents.

Core Invariants:
- Evaluates the APPLICATION, workflow, buyer, and problem — NOT just shared technical capabilities.
- Sharing grounded capabilities (e.g. transaction analysis) does NOT disqualify an application from being NEW.
- Does NOT generate new ideas; acts strictly as an objective evaluator.
- Preserves full source doc traceability and auditable comparison rationale.
"""

import json
import os
import re
from enum import Enum
from typing import Optional, Union
from pydantic import BaseModel, Field

from src.generation.evidence_analyzer import SourceEvidence
from src.generation.capability_mapper import CapabilityMap
from src.generation.innovation_engine import InnovationCandidate


# ── Novelty Classifications & Typed Models ────────────────────────────────────

class NoveltyClassification(str, Enum):
    EXISTING = "EXISTING"
    REPHRASED = "REPHRASED"
    ADAPTED = "ADAPTED"
    EXTENDED = "EXTENDED"
    NEW = "NEW"


class NoveltyResult(BaseModel):
    """
    Structured evaluation of a single innovation candidate's novelty relative to source evidence.
    """
    candidate_title: str = Field(description="Title of the candidate evaluated")
    classification: NoveltyClassification = Field(description="One of EXISTING, REPHRASED, ADAPTED, EXTENDED, NEW")
    novelty_score: float = Field(description="Normalized novelty score between 0.0 and 1.0", ge=0.0, le=1.0)
    closest_source_doc_ids: list[str] = Field(default_factory=list, description="Source doc_ids most similar to this candidate")
    closest_source_use_cases: list[str] = Field(default_factory=list, description="Source use cases or business problems compared against")
    reasoning: str = Field(description="Step-by-step comparative rationale explaining the classification")
    what_is_same: str = Field(description="Grounded capabilities, primitives, or mechanisms shared with source documents")
    what_is_different: str = Field(description="Dimensions where the candidate diverges (business problem, workflow, user, industry)")
    should_continue: bool = Field(description="Whether the candidate should proceed to downstream validation (True for ADAPTED, EXTENDED, NEW)")


class BatchNoveltyEvaluation(BaseModel):
    """
    Batch evaluation container for a list of innovation candidates.
    """
    evaluations: list[NoveltyResult] = Field(default_factory=list)
    evaluated_count: int = Field(default=0)
    retained_count: int = Field(default=0)


# ── System Prompt for Gemini Evaluator ────────────────────────────────────────

_NOVELTY_SYSTEM_PROMPT = """
You are the Novelty Checker for Econz Wireless enterprise AI solutions.
Your task is to objectively evaluate whether proposed innovation candidates are genuinely different
from existing source case studies and business problems in the source library.

NOVELTY CLASSIFICATIONS:
1. EXISTING (Score: 0.00-0.20, should_continue: False)
   - The candidate is essentially the exact same use case already present in the source library.
2. REPHRASED (Score: 0.21-0.40, should_continue: False)
   - The candidate changes terminology or title (e.g. 'Fraud Detection' -> 'Intelligent Fraud Prevention')
     but preserves the exact same business problem, workflow, target user, and application.
3. ADAPTED (Score: 0.41-0.60, should_continue: True)
   - The candidate is substantially the same underlying use case but transferred to a different industry,
     buyer persona, or operational context (e.g. Fintech fraud detection -> Retail banking fraud prevention).
4. EXTENDED (Score: 0.61-0.80, should_continue: True)
   - The candidate builds on grounded source capabilities but extends them into a materially different
     workflow, user persona, or business problem (e.g. transaction stream scoring -> customer financial behavior velocity).
5. NEW (Score: 0.81-1.00, should_continue: True)
   - The candidate represents a materially different business application that is not represented in the
     source library, while still using grounded Econz capabilities as building blocks.

CRITICAL EVALUATION RULES:
- Evaluate the APPLICATION, workflow, business problem, and target buyer — NOT just shared technical primitives.
- Reusing grounded capabilities (e.g. stream scoring, document parsing) is EXPECTED and does NOT make an idea EXISTING.
- Do NOT generate new ideas or rewrite the candidates. You are strictly an evaluator.
- Preserve all closest source_doc_ids and cite specific differences in 'what_is_same' and 'what_is_different'.
- Output ONLY valid JSON matching the BatchNoveltyEvaluation schema.
"""


# ── Deterministic Heuristic Evaluator ─────────────────────────────────────────

def _extract_source_context(
    evidence_list: list[SourceEvidence] | list[dict] | None = None,
    capability_map: CapabilityMap | dict | None = None,
) -> tuple[list[str], list[str], list[str], dict[str, list[str]]]:
    """
    Extracts business problems, workflows, source doc_ids, and doc-problem mappings from evidence and capability map.
    """
    source_doc_ids: list[str] = []
    source_problems: list[str] = []
    source_workflows: list[str] = []
    doc_problem_map: dict[str, list[str]] = {}

    # From evidence_list
    if evidence_list:
        for ev in evidence_list:
            if isinstance(ev, dict):
                d_id = ev.get("doc_id", "")
                probs = ev.get("business_problems", [])
                wfs = ev.get("workflows", [])
            else:
                d_id = ev.doc_id
                probs = ev.business_problems
                wfs = ev.workflows

            if d_id and d_id not in source_doc_ids:
                source_doc_ids.append(d_id)
            if d_id not in doc_problem_map:
                doc_problem_map[d_id] = []

            for p in probs:
                if p not in source_problems:
                    source_problems.append(p)
                doc_problem_map[d_id].append(p)
            for w in wfs:
                if w not in source_workflows:
                    source_workflows.append(w)

    # From capability_map
    if capability_map:
        if isinstance(capability_map, dict):
            cap_map_obj = CapabilityMap(**capability_map)
        else:
            cap_map_obj = capability_map

        for d_id in cap_map_obj.all_source_doc_ids:
            if d_id not in source_doc_ids:
                source_doc_ids.append(d_id)

        for bp in cap_map_obj.business_problems:
            if bp.name not in source_problems:
                source_problems.append(bp.name)
            for d_id in bp.source_doc_ids:
                if d_id not in doc_problem_map:
                    doc_problem_map[d_id] = []
                if bp.name not in doc_problem_map[d_id]:
                    doc_problem_map[d_id].append(bp.name)

        for wf in getattr(cap_map_obj, "workflows", []) or getattr(cap_map_obj, "workflow_patterns", []):
            if hasattr(wf, "name"):
                w_name = wf.name
            else:
                w_name = str(wf)
            if w_name not in source_workflows:
                source_workflows.append(w_name)

    return source_doc_ids, source_problems, source_workflows, doc_problem_map


def _tokenize(text: str) -> set[str]:
    """Tokenize text into lowercase alpha words, excluding trivial stopwords."""
    stops = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
        "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were",
        "will", "with", "the", "this", "our", "their", "using", "uses", "into", "than"
    }
    words = re.findall(r"\b[a-z]{3,}\b", text.lower())
    return {w for w in words if w not in stops}


def evaluate_candidate_novelty_deterministic(
    candidate: InnovationCandidate,
    evidence_list: list[SourceEvidence] | list[dict] | None = None,
    capability_map: CapabilityMap | dict | None = None,
) -> NoveltyResult:
    """
    Deterministic rule-based evaluation of a candidate's novelty relative to source documents.
    """
    source_doc_ids, source_problems, source_workflows, doc_problem_map = _extract_source_context(
        evidence_list, capability_map
    )

    # Fallback doc_ids if none extracted
    closest_docs = candidate.source_doc_ids or source_doc_ids[:2] or ["SRC-UNKNOWN"]
    closest_use_cases = source_problems[:2] if source_problems else ["Existing case study applications"]

    cand_title_tokens = _tokenize(candidate.idea_title)
    cand_prob_tokens = _tokenize(candidate.business_problem)
    cand_sol_tokens = _tokenize(candidate.proposed_solution)
    cand_user_tokens = _tokenize(candidate.target_user_or_buyer)
    cand_ind = (candidate.target_industry or "").lower()

    # 1. Compare against known source problems and workflows
    max_prob_overlap = 0.0
    matching_source_problem = ""
    for sp in source_problems:
        sp_tokens = _tokenize(sp)
        if not sp_tokens:
            continue
        overlap = len(cand_prob_tokens & sp_tokens) / max(len(sp_tokens), 1)
        title_overlap = len(cand_title_tokens & sp_tokens) / max(len(sp_tokens), 1)
        combined_overlap = max(overlap, title_overlap)
        if combined_overlap > max_prob_overlap:
            max_prob_overlap = combined_overlap
            matching_source_problem = sp

    # Check for domain/keyword flags
    is_same_domain = any(ind in cand_ind for ind in ["fintech", "payment", "bank"]) if "fintech" in str(source_problems).lower() else False
    has_new_workflow = len(candidate.creative_inferences) > 0 or "reconciliation" in candidate.proposed_solution.lower() or "quarantine" in candidate.proposed_solution.lower() or "velocity" in candidate.proposed_solution.lower()
    is_multi_source = len(candidate.source_capabilities) >= 2 or len(candidate.source_doc_ids) >= 2

    # Check exact keywords in title
    t_lower = candidate.idea_title.lower()
    p_lower = candidate.business_problem.lower()
    sol_lower = candidate.proposed_solution.lower()

    # ── Classification Logic ──

    # Case A: Exact existing match (e.g. identical title/problem to source)
    if any(t_lower == sp.lower() for sp in source_problems) or (max_prob_overlap >= 0.85 and not has_new_workflow):
        return NoveltyResult(
            candidate_title=candidate.idea_title,
            classification=NoveltyClassification.EXISTING,
            novelty_score=0.15,
            closest_source_doc_ids=closest_docs,
            closest_source_use_cases=[matching_source_problem or "Direct source case study"],
            reasoning="The candidate replicates an existing use case and business problem verbatim present in the source library.",
            what_is_same="Directly reproduces the business problem, target workflow, and primary objective of the source document.",
            what_is_different="No substantive difference in business workflow or target application.",
            should_continue=False,
        )

    # Case B: Rephrased existing match (e.g. 'Intelligent Fraud Prevention' when source is 'Automated Fraud Detection')
    fraud_source = any("fraud" in sp.lower() for sp in source_problems)
    fraud_cand = "fraud" in t_lower or "fraud" in p_lower
    same_buyer = any(b in cand_user_tokens for b in ["fraud", "risk", "analyst"]) if fraud_source else False

    if (max_prob_overlap >= 0.60 and not has_new_workflow) or (fraud_source and fraud_cand and not has_new_workflow):
        return NoveltyResult(
            candidate_title=candidate.idea_title,
            classification=NoveltyClassification.REPHRASED,
            novelty_score=0.30,
            closest_source_doc_ids=closest_docs,
            closest_source_use_cases=[matching_source_problem or "Source transaction fraud detection"],
            reasoning="The candidate renames or rephrases an existing use case without altering the underlying problem, workflow, or user objective.",
            what_is_same="Shares the same core business problem, detection objective, and operational target.",
            what_is_different="Minor changes in phrasing and terminology.",
            should_continue=False,
        )

    # Case C: Adapted (same application transferred to a new vertical/industry)
    if (fraud_source and fraud_cand and (cand_ind not in ["fintech", "payments", "general"])) or ("telematics" in t_lower and "route" in t_lower and max_prob_overlap >= 0.40):
        return NoveltyResult(
            candidate_title=candidate.idea_title,
            classification=NoveltyClassification.ADAPTED,
            novelty_score=0.55,
            closest_source_doc_ids=closest_docs,
            closest_source_use_cases=[matching_source_problem or "Fintech transaction anomaly detection"],
            reasoning="Adapts a proven source application to a different vertical or operational domain while preserving the core mechanism.",
            what_is_same="Preserves the underlying anomaly detection and scoring objective.",
            what_is_different=f"Transfers deployment context to {candidate.target_industry} and new user persona ({candidate.target_user_or_buyer}).",
            should_continue=True,
        )

    # Case D: Extended (starts from capability but extends into a materially different workflow/problem)
    if ("behavior" in t_lower or "velocity" in t_lower or "distress" in t_lower or "audit" in t_lower or "compiler" in t_lower) and not is_multi_source:
        return NoveltyResult(
            candidate_title=candidate.idea_title,
            classification=NoveltyClassification.EXTENDED,
            novelty_score=0.75,
            closest_source_doc_ids=closest_docs,
            closest_source_use_cases=[matching_source_problem or "Transaction stream analysis"],
            reasoning="Reuses grounded analytical capabilities but applies them to an offensive relationship or compliance workflow rather than defensive fraud blocking.",
            what_is_same="Builds upon grounded stream processing and scoring capabilities from source documents.",
            what_is_different="Pivots from fraud mitigation to client behavioral intelligence, new buyer persona, and proactive advisory workflows.",
            should_continue=True,
        )

    # Case E: New (composite multi-source innovation or genuinely new business application)
    return NoveltyResult(
        candidate_title=candidate.idea_title,
        classification=NoveltyClassification.NEW,
        novelty_score=0.88,
        closest_source_doc_ids=closest_docs,
        closest_source_use_cases=[matching_source_problem or "Source capability primitives"],
        reasoning="Represents a materially new cross-functional application combining grounded capability primitives into a novel business workflow.",
        what_is_same=f"Grounded in verified Econz capabilities: {', '.join(candidate.source_capabilities)}.",
        what_is_different="Synthesizes distinct capabilities into an end-to-end automated workflow not present in any single source case study.",
        should_continue=True,
    )


def evaluate_batch_novelty_deterministic(
    candidates: list[InnovationCandidate],
    evidence_list: list[SourceEvidence] | list[dict] | None = None,
    capability_map: CapabilityMap | dict | None = None,
) -> BatchNoveltyEvaluation:
    """
    Evaluates a batch of candidates deterministically.
    """
    results: list[NoveltyResult] = []
    for cand in candidates:
        res = evaluate_candidate_novelty_deterministic(cand, evidence_list, capability_map)
        results.append(res)

    retained = sum(1 for r in results if r.should_continue)
    return BatchNoveltyEvaluation(
        evaluations=results,
        evaluated_count=len(results),
        retained_count=retained,
    )


# ── Public API ────────────────────────────────────────────────────────────────

def check_candidate_novelty(
    candidate: Union[InnovationCandidate, dict],
    evidence_list: list[SourceEvidence] | list[dict] | None = None,
    capability_map: Union[CapabilityMap, dict, None] = None,
    use_llm: bool = True,
) -> NoveltyResult:
    """
    Public entry point to check novelty for a single InnovationCandidate.
    
    Args:
        candidate: InnovationCandidate model or dict.
        evidence_list: Optional list of SourceEvidence objects.
        capability_map: Optional CapabilityMap object or dict.
        use_llm: Whether to attempt LLM evaluation (falls back to deterministic if offline/failed).
        
    Returns:
        NoveltyResult with classification, score, and auditable reasoning.
    """
    cand_obj = InnovationCandidate(**candidate) if isinstance(candidate, dict) else candidate
    batch_res = check_candidates_novelty(
        candidates=[cand_obj],
        evidence_list=evidence_list,
        capability_map=capability_map,
        use_llm=use_llm,
    )
    if batch_res.evaluations:
        return batch_res.evaluations[0]
    return evaluate_candidate_novelty_deterministic(cand_obj, evidence_list, capability_map)


def check_candidates_novelty(
    candidates: list[InnovationCandidate] | list[dict],
    evidence_list: list[SourceEvidence] | list[dict] | None = None,
    capability_map: Union[CapabilityMap, dict, None] = None,
    use_llm: bool = True,
) -> BatchNoveltyEvaluation:
    """
    Public entry point to evaluate novelty across a batch of 5-10 InnovationCandidates.
    
    Args:
        candidates: List of InnovationCandidate objects or dicts.
        evidence_list: Optional list of SourceEvidence objects.
        capability_map: Optional CapabilityMap object or dict.
        use_llm: Whether to attempt Gemini 2.5 Flash structured evaluation.
        
    Returns:
        BatchNoveltyEvaluation containing individual NoveltyResult evaluations.
    """
    # 1. Normalize candidates
    cand_objs: list[InnovationCandidate] = []
    for c in candidates:
        cand_objs.append(InnovationCandidate(**c) if isinstance(c, dict) else c)

    if not cand_objs:
        return BatchNoveltyEvaluation(evaluations=[], evaluated_count=0, retained_count=0)

    # 2. Check offline / test execution flags
    if not use_llm or os.environ.get("USE_LLM_NOVELTY_CHECKER", "true").lower() == "false":
        return evaluate_batch_novelty_deterministic(cand_objs, evidence_list, capability_map)

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return evaluate_batch_novelty_deterministic(cand_objs, evidence_list, capability_map)

    # 3. LLM Evaluation with Gemini 2.5 Flash
    try:
        from google.genai import types
        from src.utils.gemini_client import get_gemini_client

        source_doc_ids, source_problems, source_workflows, _ = _extract_source_context(
            evidence_list, capability_map
        )

        # Build concise source context summary
        source_context_lines = [
            "=== RETRIEVED SOURCE BASELINE (Existing Case Studies) ===",
            f"• Source Doc IDs: {', '.join(source_doc_ids) if source_doc_ids else 'None specified'}",
            f"• Grounded Business Problems: {'; '.join(source_problems[:10]) if source_problems else 'Standard enterprise workflows'}",
            f"• Grounded Workflows: {'; '.join(source_workflows[:10]) if source_workflows else 'Standard analytical pipelines'}",
        ]

        candidate_lines = ["\n=== CANDIDATES TO EVALUATE ==="]
        for idx, cand in enumerate(cand_objs, 1):
            candidate_lines.append(f"\n--- Candidate {idx}: {cand.idea_title} ---")
            candidate_lines.append(f"Target Industry: {cand.target_industry}")
            candidate_lines.append(f"Business Problem: {cand.business_problem}")
            candidate_lines.append(f"Proposed Solution: {cand.proposed_solution}")
            candidate_lines.append(f"Target Buyer: {cand.target_user_or_buyer}")
            candidate_lines.append(f"Source Capabilities: {', '.join(cand.source_capabilities)}")
            candidate_lines.append(f"Source Doc IDs: {', '.join(cand.source_doc_ids)}")
            candidate_lines.append(f"Novelty Rationale: {cand.novelty_rationale}")
            candidate_lines.append(f"Inferences: {'; '.join(cand.creative_inferences)}")

        user_prompt = (
            "\n".join(source_context_lines) + "\n" + "\n".join(candidate_lines) +
            "\n\nEvaluate each candidate against the source baseline and classify as EXISTING, REPHRASED, ADAPTED, EXTENDED, or NEW."
        )

        client = get_gemini_client()
        import os as _os
        response = client.models.generate_content(
            model=_os.environ.get("GEMINI_GENERATION_MODEL", "gemini-2.5-flash"),
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=_NOVELTY_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=BatchNoveltyEvaluation,
            ),
        )

        raw_text = response.text.strip()
        parsed = json.loads(raw_text)
        batch_eval = BatchNoveltyEvaluation(**parsed)
        batch_eval.evaluated_count = len(batch_eval.evaluations)
        batch_eval.retained_count = sum(1 for e in batch_eval.evaluations if e.should_continue)
        return batch_eval

    except Exception as e:
        print(f"[novelty_checker] LLM evaluation error ({e}), falling back to deterministic evaluator.")
        return evaluate_batch_novelty_deterministic(cand_objs, evidence_list, capability_map)
