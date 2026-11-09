"""
src/generation/innovation_trace.py

Module 9: Innovation Observability & Explainability.

Provides a structured, programmatic audit and explainability layer for the
Grounded RAG Pitch Engine. Allows developers, evaluators, and client applications
to understand exactly how an innovation pitch was produced without mutating or
collapsing the categories:
- SOURCE FACT (grounded in source documents with citations)
- DOMAIN KNOWLEDGE (general industry/buyer context)
- CREATIVE INFERENCE (reasoning connecting primitives to applications)
- PROPOSED IDEA (the novel application/workflow concept)
- ASSUMPTION (implementation or data prerequisites)
- UNSUPPORTED CLAIM (prohibited: fabricated metrics, ROI, customers, certifications)

No additional LLM calls are made to generate this trace; it is built purely from
intermediate artifacts already produced during pipeline execution.
"""

import uuid
from enum import Enum
from typing import Optional, Any
from pydantic import BaseModel, Field

from src.generation.innovation_engine import InnovationCandidate
from src.generation.novelty_checker import NoveltyResult, NoveltyClassification
from src.generation.grounding_validator import GroundingValidationResult
from src.generation.candidate_selector import CandidateSelectionResult, SelectedCandidate, RejectedCandidate


# ── Claim Classification Enum & Typed Models ─────────────────────────────────

class ClaimType(str, Enum):
    VERIFIED_SOURCE_CLAIM = "VERIFIED_SOURCE_CLAIM"
    DOMAIN_REASONING = "DOMAIN_REASONING"
    PROPOSED_IDEA = "PROPOSED_IDEA"
    ASSUMPTION = "ASSUMPTION"
    UNSUPPORTED_CLAIM = "UNSUPPORTED_CLAIM"


class ClaimTrace(BaseModel):
    """
    An auditable claim extracted from the final pitch with its classification
    and supporting provenance.
    """
    claim_text: str
    claim_type: ClaimType
    source_doc_ids: list[str] = Field(default_factory=list)
    grounded_capability: Optional[str] = None
    audit_note: Optional[str] = None


class FinalPitchClaimAudit(BaseModel):
    """
    Structured summary of claims present in the final generated pitch.
    """
    claims: list[ClaimTrace] = Field(default_factory=list)
    verified_claim_count: int = 0
    domain_reasoning_count: int = 0
    proposed_idea_count: int = 0
    assumption_count: int = 0
    unsupported_claim_count: int = 0
    has_unsupported_claims: bool = False


# ── Stage Summaries ───────────────────────────────────────────────────────────

class RetrievalSummary(BaseModel):
    """Observability summary of the retrieval phase."""
    document_count: int = 0
    source_doc_ids: list[str] = Field(default_factory=list)
    source_verticals: list[str] = Field(default_factory=list)
    retrieval_verdict: str = "MATCH"
    topic_cluster_count: int = 0


class EvidenceSummary(BaseModel):
    """Observability summary of extracted source evidence and capability mapping."""
    grounded_business_problems: list[str] = Field(default_factory=list)
    grounded_capabilities: list[str] = Field(default_factory=list)
    technical_mechanisms: list[str] = Field(default_factory=list)
    workflow_patterns: list[str] = Field(default_factory=list)
    proof_points: list[str] = Field(default_factory=list)
    source_doc_ids: list[str] = Field(default_factory=list)


class CandidateTraceItem(BaseModel):
    """Audit record for an individual candidate produced by the Innovation Engine."""
    idea_title: str
    target_industry: str
    business_problem: str
    proposed_solution: str
    target_user_or_buyer: str
    source_capabilities: list[str] = Field(default_factory=list)
    source_doc_ids: list[str] = Field(default_factory=list)
    novelty_classification: Optional[str] = None
    novelty_score: Optional[float] = None
    grounding_score: Optional[float] = None
    selection_status: str = "EVALUATED"  # "PRIMARY" | "ALTERNATIVE" | "REJECTED" | "EVALUATED"
    selection_reason: Optional[str] = None
    rejection_reason: Optional[str] = None
    assumptions: list[str] = Field(default_factory=list)
    creative_inferences: list[str] = Field(default_factory=list)
    unsupported_elements: list[str] = Field(default_factory=list)


class CandidateSelectionTrace(BaseModel):
    """Observability trace of ranking, primary selection, and rejected candidates."""
    total_evaluated: int = 0
    total_selected: int = 0
    primary_candidate_title: Optional[str] = None
    primary_selection_score: Optional[float] = None
    primary_selection_reason: Optional[str] = None
    alternative_candidate_titles: list[str] = Field(default_factory=list)
    rejected_candidate_count: int = 0
    rejected_candidates: list[dict] = Field(default_factory=list)


class FinalGenerationSummary(BaseModel):
    """Observability summary of the final output delivery."""
    output_type: str = "synthesis"
    generation_mode: str = "llm"  # "llm" | "deterministic"
    pitch_title: str = ""
    target_buyer: Optional[str] = None
    source_doc_ids_used: list[str] = Field(default_factory=list)
    alternative_count: int = 0
    success: bool = True
    error: Optional[str] = None


# ── Top-Level InnovationTrace Model ───────────────────────────────────────────

class InnovationTrace(BaseModel):
    """
    Top-level end-to-end audit trace for an innovation pitch generation.
    """
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_request: str
    intent_type: str = "SYNTHESIS"
    target_industry: str = "general"
    company_context: Optional[dict] = None
    
    # Pipeline stages
    retrieval_summary: RetrievalSummary = Field(default_factory=RetrievalSummary)
    evidence_summary: EvidenceSummary = Field(default_factory=EvidenceSummary)
    candidates: list[CandidateTraceItem] = Field(default_factory=list)
    candidate_selection: CandidateSelectionTrace = Field(default_factory=CandidateSelectionTrace)
    final_generation: FinalGenerationSummary = Field(default_factory=FinalGenerationSummary)
    claim_audit: FinalPitchClaimAudit = Field(default_factory=FinalPitchClaimAudit)
    overall_status: str = "trace_completed"


# ── Claim Audit Extractor Function ────────────────────────────────────────────

def audit_final_pitch_claims(
    output_dict: dict,
    candidate_selection_data: Optional[dict] = None,
    grounding_data: Optional[list[dict]] = None,
) -> FinalPitchClaimAudit:
    """
    Analyzes final pitch output and candidate selection to classify every identifiable
    claim into its proper epistemic tier:
    - VERIFIED_SOURCE_CLAIM: Grounded Econz capabilities cited with doc_ids
    - DOMAIN_REASONING: Target industry/buyer problem context
    - PROPOSED_IDEA: The new application workflow concept
    - ASSUMPTION: Data or operational assumptions
    - UNSUPPORTED_CLAIM: Prohibited ungrounded claims (metrics, certifications, fake customers)
    """
    claims: list[ClaimTrace] = []
    
    # 1. Verified Source Claims from building blocks
    bbs = output_dict.get("source_building_blocks", [])
    for bb in bbs:
        if isinstance(bb, dict):
            doc_id = bb.get("doc_id", "UNKNOWN")
            fact = bb.get("fact_used", "Grounded capability")
            claims.append(
                ClaimTrace(
                    claim_text=f"Econz capability: {fact}",
                    claim_type=ClaimType.VERIFIED_SOURCE_CLAIM,
                    source_doc_ids=[doc_id],
                    grounded_capability=fact,
                    audit_note="Verified against retrieved source documentation.",
                )
            )

    # 2. Domain Reasoning from problem statement
    prob = output_dict.get("business_problem")
    if prob:
        claims.append(
            ClaimTrace(
                claim_text=f"Industry problem: {prob}",
                claim_type=ClaimType.DOMAIN_REASONING,
                source_doc_ids=[],
                audit_note="Domain reasoning regarding target industry workflow bottlenecks.",
            )
        )

    # 3. Proposed Idea from new use case description & solution
    desc = output_dict.get("new_use_case_description")
    if desc:
        claims.append(
            ClaimTrace(
                claim_text=f"Proposed workflow: {desc}",
                claim_type=ClaimType.PROPOSED_IDEA,
                source_doc_ids=[],
                audit_note="Novel business application synthesized from grounded primitives. Not claimed as existing deployment.",
            )
        )

    # 4. Assumptions
    assumptions = output_dict.get("assumptions", [])
    for asm in assumptions:
        claims.append(
            ClaimTrace(
                claim_text=f"Assumption: {asm}",
                claim_type=ClaimType.ASSUMPTION,
                source_doc_ids=[],
                audit_note="Identified prerequisite or operational assumption for implementation.",
            )
        )

    # 5. Unsupported Claims from flagged extrapolations or grounding results
    flagged = output_dict.get("flagged_extrapolations", [])
    for flg in flagged:
        claims.append(
            ClaimTrace(
                claim_text=f"Unsupported claim: {flg}",
                claim_type=ClaimType.UNSUPPORTED_CLAIM,
                source_doc_ids=[],
                audit_note="Prohibited claim: unsupported capability, metric, deployment, or certification.",
            )
        )

    # If grounding data has unsupported claims for the primary candidate, record them
    prim_candidate = (candidate_selection_data or {}).get("primary_candidate") or {}
    prim_title = prim_candidate.get("candidate", {}).get("idea_title")

    if grounding_data:
        target_validations = [
            gd for gd in grounding_data
            if isinstance(gd, dict) and (not prim_title or gd.get("candidate_title") == prim_title)
        ]
        if not target_validations:
            target_validations = [gd for gd in grounding_data if isinstance(gd, dict)]

        for gd in target_validations:
            for un_c in gd.get("unsupported_econz_claims", []):
                claims.append(
                    ClaimTrace(
                        claim_text=f"Unsupported capability: {un_c}",
                        claim_type=ClaimType.UNSUPPORTED_CLAIM,
                        source_doc_ids=[],
                        audit_note="Ungrounded Econz capability flagged by Grounding Validator.",
                    )
                )
            for un_r in gd.get("unsupported_capability_requirements", []):
                claims.append(
                    ClaimTrace(
                        claim_text=f"Unsupported capability requirement: {un_r}",
                        claim_type=ClaimType.UNSUPPORTED_CLAIM,
                        source_doc_ids=[],
                        audit_note="Ungrounded requirement flagged by Grounding Validator.",
                    )
                )
            for un_m in gd.get("unsupported_metrics", []):
                claims.append(
                    ClaimTrace(
                        claim_text=f"Unsupported metric: {un_m}",
                        claim_type=ClaimType.UNSUPPORTED_CLAIM,
                        source_doc_ids=[],
                        audit_note="Ungrounded metric/ROI flagged by Grounding Validator.",
                    )
                )
            for un_cust in gd.get("unsupported_customers", []):
                claims.append(
                    ClaimTrace(
                        claim_text=f"Unsupported customer: {un_cust}",
                        claim_type=ClaimType.UNSUPPORTED_CLAIM,
                        source_doc_ids=[],
                        audit_note="Ungrounded customer claim flagged by Grounding Validator.",
                    )
                )
            for un_dep in gd.get("unsupported_deployments", []):
                claims.append(
                    ClaimTrace(
                        claim_text=f"Unsupported deployment: {un_dep}",
                        claim_type=ClaimType.UNSUPPORTED_CLAIM,
                        source_doc_ids=[],
                        audit_note="Ungrounded deployment claim flagged by Grounding Validator.",
                    )
                )
            for un_cert in gd.get("unsupported_certifications", []):
                claims.append(
                    ClaimTrace(
                        claim_text=f"Unsupported certification: {un_cert}",
                        claim_type=ClaimType.UNSUPPORTED_CLAIM,
                        source_doc_ids=[],
                        audit_note="Ungrounded certification claim flagged by Grounding Validator.",
                    )
                )
            for mm in gd.get("citation_mismatches", []):
                doc = mm.get("cited_doc_id", "UNKNOWN") if isinstance(mm, dict) else "UNKNOWN"
                cap = mm.get("claimed_capability", "") if isinstance(mm, dict) else str(mm)
                claims.append(
                    ClaimTrace(
                        claim_text=f"Citation mismatch: [{doc}] does not support '{cap}'",
                        claim_type=ClaimType.UNSUPPORTED_CLAIM,
                        source_doc_ids=[doc] if doc != "UNKNOWN" else [],
                        audit_note="Invalid citation doc_id mismatch flagged by Grounding Validator.",
                    )
                )

    v_count = sum(1 for c in claims if c.claim_type == ClaimType.VERIFIED_SOURCE_CLAIM)
    d_count = sum(1 for c in claims if c.claim_type == ClaimType.DOMAIN_REASONING)
    p_count = sum(1 for c in claims if c.claim_type == ClaimType.PROPOSED_IDEA)
    a_count = sum(1 for c in claims if c.claim_type == ClaimType.ASSUMPTION)
    u_count = sum(1 for c in claims if c.claim_type == ClaimType.UNSUPPORTED_CLAIM)

    return FinalPitchClaimAudit(
        claims=claims,
        verified_claim_count=v_count,
        domain_reasoning_count=d_count,
        proposed_idea_count=p_count,
        assumption_count=a_count,
        unsupported_claim_count=u_count,
        has_unsupported_claims=u_count > 0,
    )


# ── Trace Builder Function ────────────────────────────────────────────────────

def build_innovation_trace(
    user_query: str,
    output_type: str,
    output_dict: dict,
    sources: list[str],
    retrieval_verdict: str = "MATCH",
    topic_cluster_count: int = 0,
    structured_evidence: Optional[list[dict]] = None,
    capability_map: Optional[dict] = None,
    innovation_candidates: Optional[list[dict]] = None,
    novelty_results: Optional[list[dict]] = None,
    grounding_validations: Optional[list[dict]] = None,
    candidate_selection: Optional[dict] = None,
    company_context: Optional[dict] = None,
    error: str = "",
    generation_mode: str = "llm",
) -> InnovationTrace:
    """
    Constructs a lightweight, fully-populated InnovationTrace from intermediate
    data structures produced during generation.
    """
    _evidence = structured_evidence or []
    _candidates = innovation_candidates or []
    _novelty = novelty_results or []
    _grounding = grounding_validations or []
    _selection = candidate_selection or {}

    # 1. Retrieval Summary
    retrieval_sum = RetrievalSummary(
        document_count=len(sources),
        source_doc_ids=list(set(sources)),
        retrieval_verdict=retrieval_verdict,
        topic_cluster_count=topic_cluster_count,
    )

    # 2. Evidence Summary
    cap_list = []
    prob_list = []
    mech_list = []
    wf_list = []
    proof_list = []
    
    if capability_map:
        for c in capability_map.get("capabilities", []):
            if isinstance(c, dict):
                cap_list.append(c.get("name", ""))
        for p in capability_map.get("business_problems", []):
            if isinstance(p, dict):
                prob_list.append(p.get("name", ""))
        for m in capability_map.get("technical_mechanisms", []):
            if isinstance(m, dict):
                mech_list.append(m.get("name", ""))
        for w in capability_map.get("workflow_patterns", []):
            if isinstance(w, dict):
                wf_list.append(w.get("name", ""))
    else:
        for ev in _evidence:
            if isinstance(ev, dict):
                for c in ev.get("econz_capabilities", []):
                    if isinstance(c, dict):
                        cap_list.append(c.get("name", ""))
                prob_list.extend(ev.get("business_problems", []))
                mech_list.extend(ev.get("technical_mechanisms", []))
                wf_list.extend(ev.get("workflows", []))
                proof_list.extend(ev.get("proof_points", []))

    ev_summary = EvidenceSummary(
        grounded_business_problems=list(set(prob_list)),
        grounded_capabilities=list(set(cap_list)),
        technical_mechanisms=list(set(mech_list)),
        workflow_patterns=list(set(wf_list)),
        proof_points=list(set(proof_list)),
        source_doc_ids=list(set(sources)),
    )

    # 3. Candidate Traces (mapping novelty, grounding, selection per candidate)
    nov_map = {n.get("candidate_title"): n for n in _novelty if isinstance(n, dict)}
    grd_map = {g.get("candidate_title"): g for g in _grounding if isinstance(g, dict)}
    
    prim_candidate = _selection.get("primary_candidate") or {}
    prim_title = prim_candidate.get("candidate", {}).get("idea_title")
    alt_candidates = _selection.get("alternative_candidates") or []
    alt_titles = [a.get("candidate", {}).get("idea_title") for a in alt_candidates if isinstance(a, dict)]
    rej_candidates = _selection.get("rejected_candidates") or []
    rej_map = {r.get("candidate_title"): r.get("rejection_reason") for r in rej_candidates if isinstance(r, dict)}

    candidate_traces: list[CandidateTraceItem] = []
    for cand in _candidates:
        if not isinstance(cand, dict):
            continue
        title = cand.get("idea_title", "")
        nov = nov_map.get(title, {})
        grd = grd_map.get(title, {})

        if title == prim_title:
            status = "PRIMARY"
            sel_reason = prim_candidate.get("selection_reason")
            rej_reason = None
        elif title in alt_titles:
            status = "ALTERNATIVE"
            # Find the alternative reason
            matching_alt = next((a for a in alt_candidates if a.get("candidate", {}).get("idea_title") == title), {})
            sel_reason = matching_alt.get("selection_reason")
            rej_reason = None
        elif title in rej_map:
            status = "REJECTED"
            sel_reason = None
            rej_reason = rej_map.get(title)
        else:
            status = "EVALUATED"
            sel_reason = None
            rej_reason = None

        candidate_traces.append(
            CandidateTraceItem(
                idea_title=title,
                target_industry=cand.get("target_industry", "general"),
                business_problem=cand.get("business_problem", ""),
                proposed_solution=cand.get("proposed_solution", ""),
                target_user_or_buyer=cand.get("target_user_or_buyer", ""),
                source_capabilities=cand.get("source_capabilities", []),
                source_doc_ids=cand.get("source_doc_ids", []),
                novelty_classification=nov.get("classification"),
                novelty_score=nov.get("novelty_score"),
                grounding_score=grd.get("grounding_score"),
                selection_status=status,
                selection_reason=sel_reason,
                rejection_reason=rej_reason,
                assumptions=cand.get("assumptions", []),
                creative_inferences=cand.get("creative_inferences", []),
                unsupported_elements=cand.get("unsupported_or_extrapolated_elements", []),
            )
        )

    # 4. Candidate Selection Trace
    sel_trace = CandidateSelectionTrace(
        total_evaluated=len(_candidates),
        total_selected=1 + len(alt_titles) if prim_title else 0,
        primary_candidate_title=prim_title,
        primary_selection_score=prim_candidate.get("selection_score"),
        primary_selection_reason=prim_candidate.get("selection_reason"),
        alternative_candidate_titles=alt_titles,
        rejected_candidate_count=len(rej_candidates),
        rejected_candidates=rej_candidates,
    )

    # 5. Final Generation Summary
    final_pitch_title = output_dict.get("idea_title") or output_dict.get("one_slide_summary", {}).get("title", "")
    alts_in_output = output_dict.get("alternative_ideas", [])
    
    final_gen_summary = FinalGenerationSummary(
        output_type=output_type,
        generation_mode=generation_mode,
        pitch_title=final_pitch_title,
        target_buyer=output_dict.get("target_user_or_buyer"),
        source_doc_ids_used=list(set(sources)),
        alternative_count=len(alts_in_output),
        success=not bool(error),
        error=error if error else None,
    )

    # 6. Final Pitch Claim Audit
    claim_audit = audit_final_pitch_claims(
        output_dict=output_dict,
        candidate_selection_data=_selection,
        grounding_data=_grounding,
    )

    target_ind = output_dict.get("target_industry") or (prim_candidate.get("candidate", {}).get("target_industry") if prim_title else "general")

    return InnovationTrace(
        user_request=user_query,
        intent_type="SYNTHESIS" if output_type == "synthesis" else "GENERATE",
        target_industry=target_ind,
        company_context=company_context,
        retrieval_summary=retrieval_sum,
        evidence_summary=ev_summary,
        candidates=candidate_traces,
        candidate_selection=sel_trace,
        final_generation=final_gen_summary,
        claim_audit=claim_audit,
        overall_status="error" if error else "trace_completed",
    )


# ── Developer Debug Formatter ─────────────────────────────────────────────────

def format_innovation_trace(trace: InnovationTrace) -> str:
    """
    Produces a concise, human-readable terminal/log representation of an InnovationTrace.
    """
    lines = [
        "==================================================",
        f"INNOVATION OBSERVABILITY TRACE ({trace.trace_id[:8]})",
        "==================================================",
        f"User Request: {trace.user_request}",
        f"Target Industry: {trace.target_industry}",
        f"Retrieval Verdict: {trace.retrieval_summary.retrieval_verdict} (Docs: {', '.join(trace.retrieval_summary.source_doc_ids)})",
        "",
        "Grounded Capabilities:",
    ]
    if trace.evidence_summary.grounded_capabilities:
        for cap in trace.evidence_summary.grounded_capabilities[:5]:
            lines.append(f"  - {cap}")
    else:
        lines.append("  (None extracted or sparse)")

    lines.append("")
    lines.append(f"Innovation Candidates ({len(trace.candidates)} generated):")
    for i, c in enumerate(trace.candidates, 1):
        nov_str = f"{c.novelty_classification or 'N/A'} ({c.novelty_score or 0.0:.2f})"
        grd_str = f"{c.grounding_score or 0.0:.2f}"
        lines.append(f"  {i}. {c.idea_title}")
        lines.append(f"     Status: {c.selection_status} | Novelty: {nov_str} | Grounding: {grd_str}")
        if c.selection_reason:
            lines.append(f"     Selection Reason: {c.selection_reason}")
        if c.rejection_reason:
            lines.append(f"     Rejection Reason: {c.rejection_reason}")

    lines.append("")
    lines.append("Final Generation:")
    lines.append(f"  Primary Pitch: {trace.final_generation.pitch_title}")
    lines.append(f"  Generation Mode: {trace.final_generation.generation_mode}")
    lines.append(f"  Output Type: {trace.final_generation.output_type}")
    lines.append(f"  Source Docs Cited: {', '.join(trace.final_generation.source_doc_ids_used)}")

    lines.append("")
    lines.append("Final Claim Audit:")
    lines.append(f"  Verified Claims: {trace.claim_audit.verified_claim_count}")
    lines.append(f"  Domain Context: {trace.claim_audit.domain_reasoning_count}")
    lines.append(f"  Proposed Workflows: {trace.claim_audit.proposed_idea_count}")
    lines.append(f"  Assumptions: {trace.claim_audit.assumption_count}")
    lines.append(f"  Unsupported Claims: {trace.claim_audit.unsupported_claim_count}")
    lines.append("==================================================")
    
    return "\n".join(lines)
