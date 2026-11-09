"""
src/generation/grounding_validator.py

Module 5: Grounding Validator

Validates each InnovationCandidate against the Grounded Evidence Baseline.
Ensures strict separation between:
1. SOURCE FACT: Proven Econz capabilities with verified source_doc_ids.
2. DOMAIN KNOWLEDGE: General industry/business context (allowed, but not labeled as Econz proof).
3. CREATIVE INFERENCE: Logical reasoning connecting grounded primitives to new use cases.
4. PROPOSED IDEA: The novel application concept (allowed even if absent from RAG).
5. UNSUPPORTED CLAIMS: Explicitly identifies unsupported capabilities, fake metrics/ROI,
   fake customers/deployments, fake certifications, and citation doc_id mismatches.

Core Invariants:
- NOVEL IDEA != UNGROUNDED ECONZ CAPABILITY: An idea can be novel (not in RAG) while still being 100% grounded in verified capabilities.
- Prohibits claiming unverified capabilities, customers, metrics, or certifications as Econz facts.
- Computes normalized grounding_score (0.0 to 1.0) and safe_to_generate boolean.
- Evaluates only; never generates, rewrites, or mutates ideas.
"""

import json
import os
import re
from typing import Optional, Union
from pydantic import BaseModel, Field

from src.generation.evidence_analyzer import SourceEvidence
from src.generation.capability_mapper import CapabilityMap
from src.generation.innovation_engine import InnovationCandidate


# ── Typed Models for Grounding Validation ────────────────────────────────────

class GroundedCapabilityClaim(BaseModel):
    """
    An Econz capability cited by a candidate that is verified against the CapabilityMap.
    """
    capability: str
    source_doc_ids: list[str] = Field(default_factory=list)
    is_verified: bool = True
    evidence_snippet: Optional[str] = None


class CitationMismatch(BaseModel):
    """
    An invalid citation where a doc_id does not support the claimed capability.
    """
    claimed_capability: str
    cited_doc_id: str
    reason: str


class GroundingValidationResult(BaseModel):
    """
    Structured validation result for a single InnovationCandidate.
    """
    candidate_title: str
    overall_status: str = Field(
        default="grounded_innovation",
        description="One of: grounded_innovation, partially_grounded, ungrounded, unsupported_claims",
    )
    grounded_capabilities: list[GroundedCapabilityClaim] = Field(default_factory=list)
    domain_knowledge: list[str] = Field(default_factory=list)
    creative_inferences: list[str] = Field(default_factory=list)
    proposed_idea_elements: list[str] = Field(default_factory=list)
    
    unsupported_econz_claims: list[str] = Field(default_factory=list)
    unsupported_capability_requirements: list[str] = Field(default_factory=list)
    unsupported_metrics: list[str] = Field(default_factory=list)
    unsupported_customers: list[str] = Field(default_factory=list)
    unsupported_deployments: list[str] = Field(default_factory=list)
    unsupported_certifications: list[str] = Field(default_factory=list)
    citation_mismatches: list[CitationMismatch] = Field(default_factory=list)
    
    grounding_score: float = Field(ge=0.0, le=1.0, description="Normalized grounding score from 0.0 to 1.0")
    safe_to_generate: bool = Field(default=True, description="True if the candidate has no critical ungrounded Econz claims")
    reasoning: str = Field(default="", description="Auditable reasoning explaining the grounding evaluation")


class BatchGroundingValidation(BaseModel):
    """
    Batch validation container for multiple candidates.
    """
    validations: list[GroundingValidationResult] = Field(default_factory=list)
    validated_count: int = 0
    safe_count: int = 0


# ── System Prompt for LLM Validator ──────────────────────────────────────────

_VALIDATOR_SYSTEM_PROMPT = """
You are the Grounding Validator for Econz Wireless enterprise AI solutions.
Your task is to strictly and objectively validate innovation candidates against verified Econz evidence.

CRITICAL RULES & SEPARATION:
1. SOURCE FACTS: Only capabilities, proof points, and mechanisms explicitly present in the CapabilityMap
   and SourceEvidence are SOURCE FACTS. Check that cited doc_ids actually support the claimed capability.
2. DOMAIN KNOWLEDGE: General industry context (e.g. banks have relationship managers) is ALLOWED,
   but must NEVER be labeled as Econz evidence or cited with fake Econz doc IDs.
3. CREATIVE INFERENCE: Logical reasoning connecting grounded capabilities to a new problem is ALLOWED.
4. PROPOSED IDEA: The novel application itself does NOT need to exist in the source library.
   Do NOT reject an idea merely because the specific use case is not in the source documents.
5. STRICTLY PROHIBITED (Flag as Unsupported Claims):
   - Claiming unsupported Econz capabilities (features not in CapabilityMap).
   - Fabricated metrics, percentages, or ROI (e.g. 'reduced churn by 40%') not in source proof points.
   - Fabricated customers or deployment claims (e.g. 'deployed at 3 top banks').
   - Fabricated certifications (e.g. ISO-27001, SOC2, HIPAA) unless verified in evidence.
   - Citation mismatches (citing FIN-001 for a document parsing capability).

You are strictly an evaluator. Do NOT generate new ideas or rewrite candidates.
Output ONLY valid JSON matching the BatchGroundingValidation schema.
"""


# ── Deterministic Rule-Based Validator ────────────────────────────────────────

def _normalize_str(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def validate_candidate_grounding_deterministic(
    candidate: InnovationCandidate,
    evidence_list: list[SourceEvidence] | list[dict] | None = None,
    capability_map: CapabilityMap | dict | None = None,
) -> GroundingValidationResult:
    """
    Deterministic rule-based validation of an InnovationCandidate against CapabilityMap and SourceEvidence.
    """
    # 1. Index verified capabilities and source doc IDs
    verified_caps: dict[str, list[str]] = {}  # norm_name -> list[doc_ids]
    verified_proof_points: set[str] = set()
    verified_certifications: set[str] = set()
    all_known_doc_ids: set[str] = set()

    # From capability_map
    if capability_map:
        cap_map_obj = CapabilityMap(**capability_map) if isinstance(capability_map, dict) else capability_map
        for cap in cap_map_obj.capabilities:
            norm_name = _normalize_str(cap.name)
            verified_caps[norm_name] = cap.source_doc_ids
            for d in cap.source_doc_ids:
                all_known_doc_ids.add(d)
        for d in cap_map_obj.all_source_doc_ids:
            all_known_doc_ids.add(d)
        for pp in cap_map_obj.proof_points:
            verified_proof_points.add(pp.lower())

    # From evidence_list
    if evidence_list:
        for ev in evidence_list:
            ev_obj = SourceEvidence(**ev) if isinstance(ev, dict) else ev
            all_known_doc_ids.add(ev_obj.doc_id)
            for cap in ev_obj.econz_capabilities:
                norm_name = _normalize_str(cap.name)
                if norm_name not in verified_caps:
                    verified_caps[norm_name] = []
                if cap.source_doc_id not in verified_caps[norm_name]:
                    verified_caps[norm_name].append(cap.source_doc_id)
            for pp in ev_obj.proof_points:
                verified_proof_points.add(pp.lower())

    # 2. Validate Grounded Capabilities and Citations
    grounded_claims: list[GroundedCapabilityClaim] = []
    citation_mismatches: list[CitationMismatch] = []
    unsupported_econz_claims: list[str] = []
    unsupported_capability_reqs: list[str] = list(candidate.unsupported_or_extrapolated_elements or [])

    claimed_caps = candidate.source_capabilities or []
    claimed_doc_ids = candidate.source_doc_ids or []

    for cap_name in claimed_caps:
        norm_claimed = _normalize_str(cap_name)
        # Find best matching verified capability
        matched_key = None
        for v_norm, v_docs in verified_caps.items():
            if norm_claimed == v_norm or norm_claimed in v_norm or v_norm in norm_claimed:
                matched_key = v_norm
                break

        if matched_key:
            v_docs = verified_caps[matched_key]
            # Check doc_ids citation
            valid_docs = [d for d in claimed_doc_ids if d in v_docs or d in all_known_doc_ids]
            invalid_docs = [d for d in claimed_doc_ids if d not in all_known_doc_ids]
            
            for inv_d in invalid_docs:
                citation_mismatches.append(CitationMismatch(
                    claimed_capability=cap_name,
                    cited_doc_id=inv_d,
                    reason=f"Doc ID '{inv_d}' does not exist in the retrieved evidence library.",
                ))
            
            # Check if cited doc actually covers this capability
            for c_doc in claimed_doc_ids:
                if c_doc in all_known_doc_ids and v_docs and c_doc not in v_docs:
                    citation_mismatches.append(CitationMismatch(
                        claimed_capability=cap_name,
                        cited_doc_id=c_doc,
                        reason=f"Doc ID '{c_doc}' is valid, but does not substantiate capability '{cap_name}'.",
                    ))

            grounded_claims.append(GroundedCapabilityClaim(
                capability=cap_name,
                source_doc_ids=valid_docs if valid_docs else v_docs,
                is_verified=True,
            ))
        else:
            # Claimed an Econz capability that is not in the capability map
            unsupported_econz_claims.append(f"Claimed unverified Econz capability: '{cap_name}'")

    # 3. Detect Unsupported Metrics, Customers, Deployments, Certifications in candidate text
    combined_text = f"{candidate.idea_title} {candidate.proposed_solution} {' '.join(candidate.potential_business_value)} {' '.join(candidate.domain_reasoning)}"
    unsupported_metrics: list[str] = []
    unsupported_customers: list[str] = []
    unsupported_deployments: list[str] = []
    unsupported_certifications: list[str] = []

    # Check for specific suspicious percentage / ROI claims presented as Econz facts
    metric_matches = re.findall(r"\b(\d+%\s+(?:reduction|increase|faster|boost|improvement|saving|roi))\b", combined_text, re.IGNORECASE)
    for m in metric_matches:
        if not any(m.lower() in pp for pp in verified_proof_points):
            unsupported_metrics.append(f"Unverified empirical metric claim: '{m}'")

    # Check for fabricated customer / deployment claims
    cust_matches = re.findall(r"\b(deployed (?:at|in|with) [a-zA-Z0-9\s]+|used by [a-zA-Z0-9\s]+ banks|proven in [a-zA-Z0-9\s]+ production)\b", combined_text, re.IGNORECASE)
    for c in cust_matches:
        if "econz" in combined_text.lower() or "proven" in c.lower() or "deployed" in c.lower():
            unsupported_deployments.append(f"Unverified deployment/customer claim: '{c}'")

    # Check for unverified certifications
    cert_matches = re.findall(r"\b(iso-?\d+|soc-?2\s+type\s+[i|v]+|hipaa\s+certified|fedramp)\b", combined_text, re.IGNORECASE)
    for crt in cert_matches:
        if not any(crt.lower() in v for v in verified_certifications):
            unsupported_certifications.append(f"Unverified certification claim: '{crt}'")

    # 4. Domain Knowledge, Inferences, Proposed Idea Elements
    domain_knowledge = list(candidate.domain_reasoning or [])
    creative_inferences = list(candidate.creative_inferences or [])
    proposed_idea_elements = [
        f"Proposed Title: {candidate.idea_title}",
        f"Target Buyer: {candidate.target_user_or_buyer}",
        f"Proposed Workflow: {candidate.proposed_solution[:150]}...",
    ]

    # 5. Grounding Score Calculation
    base_score = 1.0
    if not grounded_claims and claimed_caps:
        base_score -= 0.50
    elif not grounded_claims and not claimed_caps:
        base_score -= 0.20

    # Penalties
    base_score -= len(unsupported_econz_claims) * 0.35
    base_score -= len(citation_mismatches) * 0.15
    base_score -= len(unsupported_metrics) * 0.25
    base_score -= len(unsupported_customers) * 0.30
    base_score -= len(unsupported_deployments) * 0.30
    base_score -= len(unsupported_certifications) * 0.25
    base_score -= len(unsupported_capability_reqs) * 0.05  # Transparently declared requirements have minimal penalty

    # Score clamping
    grounding_score = max(0.0, min(1.0, round(base_score, 2)))

    # 6. safe_to_generate determination
    has_critical_violations = (
        len(unsupported_econz_claims) > 0
        or len(unsupported_metrics) > 0
        or len(unsupported_customers) > 0
        or len(unsupported_deployments) > 0
        or len(unsupported_certifications) > 0
        or len(citation_mismatches) > 1
        or (not grounded_claims and len(claimed_caps) > 0)
    )

    safe_to_generate = (grounding_score >= 0.65) and not has_critical_violations

    # Status classification
    if safe_to_generate and grounding_score >= 0.85:
        overall_status = "grounded_innovation"
    elif safe_to_generate and grounding_score >= 0.65:
        overall_status = "partially_grounded"
    elif has_critical_violations:
        overall_status = "unsupported_claims"
    else:
        overall_status = "ungrounded"

    reasoning_parts = []
    if grounded_claims:
        reasoning_parts.append(f"Successfully verified {len(grounded_claims)} grounded capability building blocks against source evidence.")
    if unsupported_econz_claims:
        reasoning_parts.append(f"Detected {len(unsupported_econz_claims)} unverified capability claims.")
    if citation_mismatches:
        reasoning_parts.append(f"Detected {len(citation_mismatches)} citation mismatches.")
    if unsupported_metrics or unsupported_deployments:
        reasoning_parts.append("Contains unverified empirical or customer deployment claims.")
    if not has_critical_violations:
        reasoning_parts.append("Proposed idea maintains strict separation between grounded capabilities and novel application reasoning.")

    return GroundingValidationResult(
        candidate_title=candidate.idea_title,
        overall_status=overall_status,
        grounded_capabilities=grounded_claims,
        domain_knowledge=domain_knowledge,
        creative_inferences=creative_inferences,
        proposed_idea_elements=proposed_idea_elements,
        unsupported_econz_claims=unsupported_econz_claims,
        unsupported_capability_requirements=unsupported_capability_reqs,
        unsupported_metrics=unsupported_metrics,
        unsupported_customers=unsupported_customers,
        unsupported_deployments=unsupported_deployments,
        unsupported_certifications=unsupported_certifications,
        citation_mismatches=citation_mismatches,
        grounding_score=grounding_score,
        safe_to_generate=safe_to_generate,
        reasoning=" ".join(reasoning_parts),
    )


def validate_batch_grounding_deterministic(
    candidates: list[InnovationCandidate],
    evidence_list: list[SourceEvidence] | list[dict] | None = None,
    capability_map: CapabilityMap | dict | None = None,
) -> BatchGroundingValidation:
    """
    Validates a list of InnovationCandidates deterministically.
    """
    validations: list[GroundingValidationResult] = []
    for cand in candidates:
        v = validate_candidate_grounding_deterministic(cand, evidence_list, capability_map)
        validations.append(v)

    safe_count = sum(1 for v in validations if v.safe_to_generate)
    return BatchGroundingValidation(
        validations=validations,
        validated_count=len(validations),
        safe_count=safe_count,
    )


# ── Public API ────────────────────────────────────────────────────────────────

def validate_candidate_grounding(
    candidate: Union[InnovationCandidate, dict],
    evidence_list: list[SourceEvidence] | list[dict] | None = None,
    capability_map: Union[CapabilityMap, dict, None] = None,
    use_llm: bool = True,
) -> GroundingValidationResult:
    """
    Public entry point to validate grounding for a single InnovationCandidate.
    """
    cand_obj = InnovationCandidate(**candidate) if isinstance(candidate, dict) else candidate
    batch_res = validate_candidates_grounding(
        candidates=[cand_obj],
        evidence_list=evidence_list,
        capability_map=capability_map,
        use_llm=use_llm,
    )
    if batch_res.validations:
        return batch_res.validations[0]
    return validate_candidate_grounding_deterministic(cand_obj, evidence_list, capability_map)


def validate_candidates_grounding(
    candidates: list[InnovationCandidate] | list[dict],
    evidence_list: list[SourceEvidence] | list[dict] | None = None,
    capability_map: Union[CapabilityMap, dict, None] = None,
    use_llm: bool = True,
) -> BatchGroundingValidation:
    """
    Public entry point to validate grounding across a batch of InnovationCandidates.
    """
    # 1. Normalize candidates
    cand_objs: list[InnovationCandidate] = []
    for c in candidates:
        cand_objs.append(InnovationCandidate(**c) if isinstance(c, dict) else c)

    if not cand_objs:
        return BatchGroundingValidation(validations=[], validated_count=0, safe_count=0)

    # 2. Check offline / test execution flags
    if not use_llm or os.environ.get("USE_LLM_GROUNDING_VALIDATOR", "true").lower() == "false":
        return validate_batch_grounding_deterministic(cand_objs, evidence_list, capability_map)

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return validate_batch_grounding_deterministic(cand_objs, evidence_list, capability_map)

    # 3. LLM Validation with Gemini 2.5 Flash
    try:
        from google.genai import types
        from src.utils.gemini_client import get_gemini_client

        cap_summary_lines = ["=== VERIFIED ECONZ CAPABILITY MAP ==="]
        if capability_map:
            cap_map_obj = CapabilityMap(**capability_map) if isinstance(capability_map, dict) else capability_map
            for cap in cap_map_obj.capabilities:
                cap_summary_lines.append(f"• Capability: {cap.name} [Docs: {', '.join(cap.source_doc_ids)}]")
            if cap_map_obj.proof_points:
                cap_summary_lines.append(f"• Verified Proof Points: {'; '.join(cap_map_obj.proof_points)}")

        candidates_lines = ["\n=== CANDIDATES TO VALIDATE ==="]
        for idx, cand in enumerate(cand_objs, 1):
            candidates_lines.append(f"\n--- Candidate {idx}: {cand.idea_title} ---")
            candidates_lines.append(f"Claimed Capabilities: {', '.join(cand.source_capabilities)}")
            candidates_lines.append(f"Cited Doc IDs: {', '.join(cand.source_doc_ids)}")
            candidates_lines.append(f"Proposed Solution: {cand.proposed_solution}")
            candidates_lines.append(f"Domain Reasoning: {'; '.join(cand.domain_reasoning)}")
            candidates_lines.append(f"Inferences: {'; '.join(cand.creative_inferences)}")
            candidates_lines.append(f"Declared Unsupported Elements: {'; '.join(cand.unsupported_or_extrapolated_elements)}")

        user_prompt = (
            "\n".join(cap_summary_lines) + "\n" + "\n".join(candidates_lines) +
            "\n\nValidate each candidate strictly against the capability map. Classify SOURCE FACTS, DOMAIN KNOWLEDGE, CREATIVE INFERENCES, PROPOSED IDEAS, and flag any UNSUPPORTED CLAIMS."
        )

        client = get_gemini_client()
        import os as _os
        response = client.models.generate_content(
            model=_os.environ.get("GEMINI_GENERATION_MODEL", "gemini-2.5-flash"),
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=_VALIDATOR_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=BatchGroundingValidation,
            ),
        )

        raw_text = response.text.strip()
        parsed = json.loads(raw_text)
        batch_val = BatchGroundingValidation(**parsed)
        batch_val.validated_count = len(batch_val.validations)
        batch_val.safe_count = sum(1 for v in batch_val.validations if v.safe_to_generate)
        return batch_val

    except Exception as e:
        print(f"[grounding_validator] LLM validation error ({e}), falling back to deterministic validator.")
        return validate_batch_grounding_deterministic(cand_objs, evidence_list, capability_map)
