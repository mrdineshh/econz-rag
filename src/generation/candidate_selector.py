"""
src/generation/candidate_selector.py

Module 6: Candidate Selector

Consumes:
1. Innovation Engine candidates (5-10 candidates from Module 3)
2. Novelty Checker results (from Module 4)
3. Grounding Validator results (from Module 5)
4. RequestContext / request information

Selects the best 1-3 candidates (1 primary candidate and up to 2 diverse alternatives)
for final generation.

Core Principles:
- Rejects EXISTING and REPHRASED candidates.
- Rejects candidates that fail grounding validation, contain unsupported Econz capabilities,
  fake metrics/ROI, fake customers/deployments/certifications, or lack traceable building blocks.
- ADAPTED, EXTENDED, and NEW candidates can be selected.
- Balances: Request Relevance (25%), Grounding Strength (25%), Industry/Company Fit (15%),
  Novelty (15%), Business Value (10%), Plausibility/Clarity (10%).
- Quality over quantity: selects 1 to 3 strong candidates; never forces 3 if only 1 is strong.
- Ensures selected alternatives are meaningfully diverse across problems, buyers, or workflows.
- Preserves full source traceability and explains selection/rejection reasons.
"""

import json
import os
import re
from typing import Optional, Union
from pydantic import BaseModel, Field

from src.generation.innovation_engine import InnovationCandidate, RequestContext
from src.generation.novelty_checker import NoveltyResult, NoveltyClassification
from src.generation.grounding_validator import GroundingValidationResult


# ── Typed Models for Candidate Selection ──────────────────────────────────────

class SelectedCandidate(BaseModel):
    """
    An innovation candidate selected for presentation or downstream generation.
    """
    candidate: InnovationCandidate
    novelty: NoveltyResult
    grounding: GroundingValidationResult
    selection_score: float = Field(ge=0.0, le=1.0, description="Normalized composite selection score (0.0 to 1.0)")
    selection_reason: str = Field(description="Explanation of why this candidate was selected")
    is_primary: bool = Field(default=False, description="Whether this is the top primary recommendation")


class RejectedCandidate(BaseModel):
    """
    An innovation candidate that was filtered out with an auditable rejection reason.
    """
    candidate_title: str
    rejection_reason: str
    novelty_classification: Optional[str] = None
    grounding_score: Optional[float] = None


class CandidateSelectionResult(BaseModel):
    """
    Structured outcome of the Candidate Selector module.
    """
    selected_candidates: list[SelectedCandidate] = Field(default_factory=list)
    primary_candidate: Optional[SelectedCandidate] = None
    alternative_candidates: list[SelectedCandidate] = Field(default_factory=list)
    rejected_candidates: list[RejectedCandidate] = Field(default_factory=list)
    total_evaluated: int = 0
    total_selected: int = 0
    overall_status: str = Field(
        default="candidates_selected",
        description="One of: candidates_selected, no_candidates_selected, fallback_selected",
    )


class LLMSelectionDecision(BaseModel):
    """
    Streamlined schema for Gemini LLM selection to avoid constraint state explosion.
    """
    primary_candidate_title: str = Field(description="Title of the single best primary candidate")
    primary_selection_reason: str = Field(description="Detailed reason for selecting as primary")
    alternative_candidate_titles: list[str] = Field(default_factory=list, description="Titles of up to 2 diverse alternatives")
    alternative_selection_reasons: list[str] = Field(default_factory=list, description="Reasons for selecting each alternative")


# ── System Prompt for LLM Selector ───────────────────────────────────────────

_SELECTOR_SYSTEM_PROMPT = """
You are the Candidate Selector for Econz Wireless enterprise AI solutions.
Your role is to evaluate and rank pre-generated innovation candidates based on:
1. Request Relevance (25%)
2. Grounding Strength (25%)
3. Industry & Buyer Fit (15%)
4. Genuine Novelty (15%)
5. Business Value (10%)
6. Plausibility & Clarity (10%)

STRICT REJECTION RULES:
- Reject any candidate classified as EXISTING or REPHRASED.
- Reject any candidate where safe_to_generate is False or grounding_score < 0.55.
- Reject any candidate with unsupported Econz capabilities, fake metrics/ROI, fake customers,
  or unverified certifications.
- Reject any candidate lacking traceable grounded Econz capabilities.

SELECTION RULES:
- Select 1 primary candidate and at most 2 diverse alternative candidates (1 to 3 total).
- Do NOT force 3 candidates if only 1 is genuinely strong.
- Ensure selected alternatives are meaningfully diverse (different buyers, problems, or workflows).
- Do NOT generate new ideas or alter candidate text. You are strictly a selector and ranker.

Output ONLY valid JSON matching the CandidateSelectionResult schema.
"""


# ── Scoring and Filtering Helpers ─────────────────────────────────────────────

def _tokenize(text: str) -> set[str]:
    stops = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
        "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were",
        "will", "with", "the", "this", "our", "their", "using", "uses", "into", "than"
    }
    words = re.findall(r"\b[a-z]{3,}\b", text.lower())
    return {w for w in words if w not in stops}


def compute_candidate_score(
    cand: InnovationCandidate,
    nov: NoveltyResult,
    grd: GroundingValidationResult,
    req_ctx: RequestContext,
) -> float:
    """
    Computes a deterministic composite score (0.0 to 1.0) using the recommended weighting:
    - Request relevance: 25%
    - Grounding strength: 25%
    - Target industry/company fit: 15%
    - Novelty: 15%
    - Business value: 10%
    - Plausibility/clarity: 10%
    """
    # 1. Request Relevance (25%)
    query_tokens = _tokenize(req_ctx.user_query + " " + (req_ctx.objective or ""))
    cand_text = f"{cand.idea_title} {cand.business_problem} {cand.proposed_solution}"
    cand_tokens = _tokenize(cand_text)
    relevance_score = 0.5  # baseline
    if query_tokens and cand_tokens:
        overlap = len(query_tokens & cand_tokens) / max(len(query_tokens), 1)
        relevance_score = min(1.0, 0.4 + overlap * 0.6)

    # 2. Grounding Strength (25%)
    grounding_score = grd.grounding_score

    # 3. Target Industry / Company Fit (15%)
    target_ind = (req_ctx.target_industry or "general").lower()
    cand_ind = (cand.target_industry or "general").lower()
    if target_ind == "general" or target_ind in cand_ind or cand_ind in target_ind:
        industry_fit = 0.95
    else:
        # Cross-vertical adaptation is valid but slightly discounted
        industry_fit = 0.75
    if req_ctx.company_name and req_ctx.company_name.lower() in cand_text.lower():
        industry_fit = min(1.0, industry_fit + 0.05)

    # 4. Novelty (15%)
    # Rewards NEW (0.95) and EXTENDED (0.85) over ADAPTED (0.70)
    if nov.classification == NoveltyClassification.NEW:
        novelty_component = min(1.0, 0.85 + nov.novelty_score * 0.15)
    elif nov.classification == NoveltyClassification.EXTENDED:
        novelty_component = min(0.90, 0.75 + nov.novelty_score * 0.15)
    elif nov.classification == NoveltyClassification.ADAPTED:
        novelty_component = min(0.80, 0.60 + nov.novelty_score * 0.15)
    else:
        novelty_component = 0.20

    # 5. Business Value (10%)
    val_count = len(cand.potential_business_value)
    has_specific_buyer = bool(cand.target_user_or_buyer and len(cand.target_user_or_buyer) > 5)
    business_value_score = min(1.0, (val_count * 0.3) + (0.4 if has_specific_buyer else 0.1))

    # 6. Plausibility / Clarity (10%)
    unsupported_count = len(cand.unsupported_or_extrapolated_elements)
    plausibility_score = max(0.2, 1.0 - (unsupported_count * 0.15))

    # Composite weighted formula
    composite = (
        0.25 * relevance_score +
        0.25 * grounding_score +
        0.15 * industry_fit +
        0.15 * novelty_component +
        0.10 * business_value_score +
        0.10 * plausibility_score
    )

    return round(max(0.0, min(1.0, composite)), 3)


def is_meaningfully_diverse(
    candidate: InnovationCandidate,
    selected: list[SelectedCandidate],
) -> bool:
    """
    Checks if a candidate is sufficiently diverse compared to already selected candidates
    in terms of buyer persona, business problem, or workflow.
    """
    if not selected:
        return True

    cand_buyer = (candidate.target_user_or_buyer or "").lower()
    cand_prob_tokens = _tokenize(candidate.business_problem)

    for sel in selected:
        sel_cand = sel.candidate
        sel_buyer = (sel_cand.target_user_or_buyer or "").lower()
        sel_prob_tokens = _tokenize(sel_cand.business_problem)

        # If buyers are nearly identical AND problems overlap heavily (>70%), it's too redundant
        buyer_identical = (cand_buyer == sel_buyer) and len(cand_buyer) > 3
        prob_overlap = len(cand_prob_tokens & sel_prob_tokens) / max(len(cand_prob_tokens | sel_prob_tokens), 1)

        if buyer_identical and prob_overlap > 0.60:
            return False
        if prob_overlap > 0.75:
            return False

    return True


# ── Deterministic Candidate Selector ──────────────────────────────────────────

def select_candidates_deterministic(
    candidates: list[InnovationCandidate],
    novelty_results: list[NoveltyResult],
    grounding_results: list[GroundingValidationResult],
    request_context: RequestContext,
    max_candidates: int = 3,
) -> CandidateSelectionResult:
    """
    Deterministic implementation of candidate filtering, scoring, ranking, and diversity selection.
    """
    if not candidates:
        return CandidateSelectionResult(
            selected_candidates=[],
            primary_candidate=None,
            alternative_candidates=[],
            rejected_candidates=[],
            total_evaluated=0,
            total_selected=0,
            overall_status="no_candidates_selected",
        )

    # Match evaluations by index or title
    matched_items: list[tuple[InnovationCandidate, NoveltyResult, GroundingValidationResult]] = []
    
    # Fast index alignment with title fallback
    nov_by_title = {n.candidate_title: n for n in novelty_results}
    grd_by_title = {g.candidate_title: g for g in grounding_results}

    for idx, c in enumerate(candidates):
        nov = nov_by_title.get(c.idea_title) or (novelty_results[idx] if idx < len(novelty_results) else None)
        grd = grd_by_title.get(c.idea_title) or (grounding_results[idx] if idx < len(grounding_results) else None)
        if nov and grd:
            matched_items.append((c, nov, grd))

    rejected_candidates: list[RejectedCandidate] = []
    viable_candidates: list[tuple[InnovationCandidate, NoveltyResult, GroundingValidationResult, float]] = []

    # 1. Filter and evaluate rejection rules
    for c, nov, grd in matched_items:
        # Rule 1: Reject EXISTING
        if nov.classification == NoveltyClassification.EXISTING:
            rejected_candidates.append(RejectedCandidate(
                candidate_title=c.idea_title,
                rejection_reason="Rejected because the concept is essentially an existing source case study.",
                novelty_classification=nov.classification.value,
                grounding_score=grd.grounding_score,
            ))
            continue

        # Rule 2: Reject REPHRASED
        if nov.classification == NoveltyClassification.REPHRASED:
            rejected_candidates.append(RejectedCandidate(
                candidate_title=c.idea_title,
                rejection_reason="Rejected because the concept is primarily a cosmetic rephrasing of an existing source case.",
                novelty_classification=nov.classification.value,
                grounding_score=grd.grounding_score,
            ))
            continue

        # Rule 3: Reject unsupported Econz capabilities
        if grd.unsupported_econz_claims:
            rejected_candidates.append(RejectedCandidate(
                candidate_title=c.idea_title,
                rejection_reason=f"Rejected because candidate claimed unsupported Econz capabilities: {'; '.join(grd.unsupported_econz_claims)}.",
                novelty_classification=nov.classification.value,
                grounding_score=grd.grounding_score,
            ))
            continue

        # Rule 4: Reject fake metrics, customers, deployments, certifications
        if grd.unsupported_metrics or grd.unsupported_customers or grd.unsupported_deployments or grd.unsupported_certifications:
            rejected_candidates.append(RejectedCandidate(
                candidate_title=c.idea_title,
                rejection_reason="Rejected due to unverified empirical metrics, customers, deployments, or certifications.",
                novelty_classification=nov.classification.value,
                grounding_score=grd.grounding_score,
            ))
            continue

        # Rule 5: Severe citation mismatches
        if len(grd.citation_mismatches) > 1:
            rejected_candidates.append(RejectedCandidate(
                candidate_title=c.idea_title,
                rejection_reason=f"Rejected due to citation mismatches: {'; '.join(m.reason for m in grd.citation_mismatches)}.",
                novelty_classification=nov.classification.value,
                grounding_score=grd.grounding_score,
            ))
            continue

        # Rule 6: Reject general failed grounding
        if not grd.safe_to_generate or grd.grounding_score < 0.55:
            rejected_candidates.append(RejectedCandidate(
                candidate_title=c.idea_title,
                rejection_reason=f"Rejected because grounding validation failed (score: {grd.grounding_score:.2f}, safe_to_generate={grd.safe_to_generate}).",
                novelty_classification=nov.classification.value,
                grounding_score=grd.grounding_score,
            ))
            continue

        # Rule 7: Must have at least 1 traceable grounded capability
        if not grd.grounded_capabilities:
            rejected_candidates.append(RejectedCandidate(
                candidate_title=c.idea_title,
                rejection_reason="Rejected because candidate lacks traceable grounded Econz capabilities.",
                novelty_classification=nov.classification.value,
                grounding_score=grd.grounding_score,
            ))
            continue

        # Candidate passed hard rejection rules -> compute ranking score
        score = compute_candidate_score(c, nov, grd, request_context)
        viable_candidates.append((c, nov, grd, score))

    # 2. Sort viable candidates by score descending
    viable_candidates.sort(key=lambda item: item[3], reverse=True)

    # 3. Select Primary and Diverse Alternatives (up to max_candidates, usually 1 to 3)
    selected_list: list[SelectedCandidate] = []
    
    # We enforce a minimum quality score threshold for selection (0.55)
    quality_viable = [v for v in viable_candidates if v[3] >= 0.55]
    # If nothing passes 0.55 threshold, relax to take the top-scoring candidate
    # so SYNTHESIS never returns an empty selection when at least one viable candidate exists.
    if not quality_viable and viable_candidates:
        quality_viable = viable_candidates[:1]
        print(f"[candidate_selector] All candidates below 0.55 threshold — selecting top-1 by score (relaxed fallback)")

    for c, nov, grd, score in quality_viable:
        if len(selected_list) >= max_candidates:
            break

        is_primary = (len(selected_list) == 0)
        
        # Primary candidate is always selected if viable; alternatives must be diverse
        if is_primary or is_meaningfully_diverse(c, selected_list):
            num_caps = len(grd.grounded_capabilities)
            reasons = [
                f"Grounding score {grd.grounding_score:.2f} supported by {num_caps} grounded Econz building blocks ({', '.join(c.source_capabilities)})",
                f"Classified as {nov.classification.value} with novelty score {nov.novelty_score:.2f}",
                f"Directly addresses target workflow for buyer persona '{c.target_user_or_buyer}' in {c.target_industry}",
            ]
            if is_primary:
                selection_reason = f"Selected as Primary Candidate (Score: {score:.2f}): " + "; ".join(reasons) + "."
            else:
                selection_reason = f"Selected as Alternative Candidate (Score: {score:.2f}): " + "; ".join(reasons) + "."

            selected_list.append(SelectedCandidate(
                candidate=c,
                novelty=nov,
                grounding=grd,
                selection_score=score,
                selection_reason=selection_reason,
                is_primary=is_primary,
            ))
        else:
            # Dropped due to redundancy with higher-scoring selected candidate
            rejected_candidates.append(RejectedCandidate(
                candidate_title=c.idea_title,
                rejection_reason="Rejected as redundant with a higher-scoring candidate addressing similar workflows and buyer personas.",
                novelty_classification=nov.classification.value,
                grounding_score=grd.grounding_score,
            ))

    primary = selected_list[0] if selected_list else None
    alternatives = selected_list[1:] if len(selected_list) > 1 else []

    status = "candidates_selected" if selected_list else "no_candidates_selected"

    return CandidateSelectionResult(
        selected_candidates=selected_list,
        primary_candidate=primary,
        alternative_candidates=alternatives,
        rejected_candidates=rejected_candidates,
        total_evaluated=len(matched_items),
        total_selected=len(selected_list),
        overall_status=status,
    )


# ── Public API ────────────────────────────────────────────────────────────────

def select_candidates(
    candidates: list[InnovationCandidate] | list[dict],
    novelty_results: list[NoveltyResult] | list[dict],
    grounding_results: list[GroundingValidationResult] | list[dict],
    request_context: Optional[Union[RequestContext, dict, str]] = None,
    max_candidates: int = 3,
    use_llm: bool = True,
) -> CandidateSelectionResult:
    """
    Public entry point for Module 6: Candidate Selector.
    Ranks, filters, and selects 1-3 best innovation candidates based on multi-dimensional scoring.
    
    Args:
        candidates: List of InnovationCandidate objects or dicts from Module 3.
        novelty_results: List of NoveltyResult objects or dicts from Module 4.
        grounding_results: List of GroundingValidationResult objects or dicts from Module 5.
        request_context: Optional RequestContext object, dict, or raw user query string.
        max_candidates: Maximum candidates to select (default 3, range 1-3).
        use_llm: Whether to invoke Gemini 2.5 Flash for semantic ranking (falls back to deterministic).
        
    Returns:
        CandidateSelectionResult containing primary_candidate, alternative_candidates, and rejected_candidates.
    """
    # 1. Normalize RequestContext
    if request_context is None:
        req_ctx = RequestContext(user_query="Innovate enterprise solution")
    elif isinstance(request_context, str):
        req_ctx = RequestContext(user_query=request_context)
    elif isinstance(request_context, dict):
        req_ctx = RequestContext(**request_context)
    else:
        req_ctx = request_context

    # 2. Normalize candidate objects
    cand_objs: list[InnovationCandidate] = []
    for c in candidates:
        cand_objs.append(InnovationCandidate(**c) if isinstance(c, dict) else c)

    nov_objs: list[NoveltyResult] = []
    for n in novelty_results:
        nov_objs.append(NoveltyResult(**n) if isinstance(n, dict) else n)

    grd_objs: list[GroundingValidationResult] = []
    for g in grounding_results:
        grd_objs.append(GroundingValidationResult(**g) if isinstance(g, dict) else g)

    if not cand_objs:
        return CandidateSelectionResult(
            selected_candidates=[],
            primary_candidate=None,
            alternative_candidates=[],
            rejected_candidates=[],
            total_evaluated=0,
            total_selected=0,
            overall_status="no_candidates_selected",
        )

    # 3. Check for offline / test execution flags
    if not use_llm or os.environ.get("USE_LLM_CANDIDATE_SELECTOR", "true").lower() == "false":
        return select_candidates_deterministic(cand_objs, nov_objs, grd_objs, req_ctx, max_candidates)

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return select_candidates_deterministic(cand_objs, nov_objs, grd_objs, req_ctx, max_candidates)

    # 4. LLM Selection via Gemini 2.5 Flash
    try:
        from google.genai import types
        from src.utils.gemini_client import get_gemini_client

        # Fast deterministic pre-filter for hard violations
        det_result = select_candidates_deterministic(cand_objs, nov_objs, grd_objs, req_ctx, max_candidates)
        
        # If deterministic already produced a clean selection or filtered everything, use it
        if not det_result.selected_candidates or len(det_result.selected_candidates) == 1:
            return det_result

        # Format candidates for LLM fine-grained ranking
        summary_lines = [
            f"USER QUERY: {req_ctx.user_query}",
            f"TARGET INDUSTRY: {req_ctx.target_industry}",
            f"COMPANY: {req_ctx.company_name or 'N/A'}",
            "\n=== CANDIDATES TO RANK AND SELECT (Max 3) ===",
        ]
        for sel in det_result.selected_candidates:
            c = sel.candidate
            summary_lines.append(
                f"\n• Title: {c.idea_title}\n"
                f"  Buyer: {c.target_user_or_buyer} | Industry: {c.target_industry}\n"
                f"  Problem: {c.business_problem}\n"
                f"  Solution: {c.proposed_solution}\n"
                f"  Novelty: {sel.novelty.classification.value} (score: {sel.novelty.novelty_score:.2f})\n"
                f"  Grounding Score: {sel.grounding.grounding_score:.2f} (Grounded Caps: {len(sel.grounding.grounded_capabilities)})\n"
            )

        user_prompt = (
            "\n".join(summary_lines) +
            "\n\nEvaluate the candidates above. Pick exactly 1 primary candidate and up to 2 diverse alternative candidates. "
            "Explain the selection reason for each. Retain all rejected candidates and reasons."
        )

        client = get_gemini_client()
        import os as _os
        response = client.models.generate_content(
            model=_os.environ.get("GEMINI_GENERATION_MODEL", "gemini-2.5-flash"),
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=_SELECTOR_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=LLMSelectionDecision,
            ),
        )

        raw_text = response.text.strip()
        decision = LLMSelectionDecision(**json.loads(raw_text))

        # Map LLM decision back to SelectedCandidate objects from quality_viable pool
        cand_by_title = {s.candidate.idea_title.strip().lower(): s for s in det_result.selected_candidates}
        primary_match = cand_by_title.get(decision.primary_candidate_title.strip().lower())
        if not primary_match and det_result.selected_candidates:
            primary_match = det_result.selected_candidates[0]

        if primary_match:
            primary_match.is_primary = True
            if decision.primary_selection_reason:
                primary_match.selection_reason = decision.primary_selection_reason

        alt_matches = []
        for alt_title, alt_reason in zip(decision.alternative_candidate_titles, decision.alternative_selection_reasons):
            m = cand_by_title.get(alt_title.strip().lower())
            if m and m != primary_match and m not in alt_matches:
                m.is_primary = False
                if alt_reason:
                    m.selection_reason = alt_reason
                alt_matches.append(m)

        # If LLM didn't return alternatives, keep deterministic alternatives
        if not alt_matches and len(det_result.selected_candidates) > 1:
            alt_matches = [s for s in det_result.selected_candidates if s != primary_match]

        all_selected = ([primary_match] if primary_match else []) + alt_matches
        all_selected = all_selected[:max_candidates]

        return CandidateSelectionResult(
            selected_candidates=all_selected,
            primary_candidate=primary_match,
            alternative_candidates=alt_matches[:max_candidates-1],
            rejected_candidates=det_result.rejected_candidates,
            total_evaluated=len(cand_objs),
            total_selected=len(all_selected),
            overall_status="candidates_selected" if all_selected else "no_candidates_selected",
        )

    except Exception as e:
        print(f"[candidate_selector] LLM selection error ({e}), falling back to deterministic selector.")
        return select_candidates_deterministic(cand_objs, nov_objs, grd_objs, req_ctx, max_candidates)
