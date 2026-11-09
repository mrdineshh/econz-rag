"""
src/generation/innovation_engine.py

Module 3: Innovation Engine

Generates diverse, novel business use-case candidates (5-10 candidates) from
grounded Econz capabilities and domain reasoning.

Architectural Principle:
- RAG = Evidence & Grounded Capabilities (Strict Invariant)
- LLM = Domain Reasoning, Industry Context & Solution Ideation (Creative / Generative)
- Retains complete source_doc_id traceability for all grounded building blocks.
- Prohibits inventing fake Econz capabilities, fake case studies, fake customers, fake metrics/ROI, or certifications.
- Explores novel business workflows, buyer personas, cross-source combinations, and cross-vertical applications.
"""

import json
import os
import re
from typing import Optional, Union
from pydantic import BaseModel, Field

from src.generation.evidence_analyzer import SourceEvidence
from src.generation.capability_mapper import CapabilityMap, MappedCapability, ReusableCrossSourcePattern


# ── Typed Models for Innovation Engine ────────────────────────────────────────

class RequestContext(BaseModel):
    """
    Context for the innovation request extracted from user input and pipeline metadata.
    """
    user_query: str
    target_industry: str = "general"
    client_name: Optional[str] = None
    company_name: Optional[str] = None
    company_description: Optional[str] = None
    objective: Optional[str] = None


class InnovationCandidate(BaseModel):
    """
    A single novel business use-case candidate formulated from grounded Econz capabilities
    combined with industry domain reasoning.
    """
    idea_title: str = Field(description="Punchy, specific title for the proposed use case")
    target_industry: str = Field(description="The buyer vertical/industry addressed by this idea")
    business_problem: str = Field(description="The specific industry challenge or operational bottleneck addressed")
    proposed_solution: str = Field(description="How the grounded Econz capabilities solve this problem in a new workflow")
    target_user_or_buyer: str = Field(description="Primary user role, team, or executive buyer persona")
    source_capabilities: list[str] = Field(default_factory=list, description="Names of verified Econz capabilities used as building blocks")
    source_doc_ids: list[str] = Field(default_factory=list, description="Source document IDs proving the relied-upon capabilities")
    domain_reasoning: list[str] = Field(default_factory=list, description="Step-by-step business and domain reasoning explaining the opportunity")
    novelty_rationale: str = Field(description="Why this is a new application beyond existing case studies")
    potential_business_value: list[str] = Field(default_factory=list, description="Anticipated business value, efficiency gain, or strategic benefit")
    assumptions: list[str] = Field(default_factory=list, description="Prerequisites or data access assumptions required for this concept")
    creative_inferences: list[str] = Field(default_factory=list, description="How capabilities were extended or adapted from their original context")
    unsupported_or_extrapolated_elements: list[str] = Field(default_factory=list, description="Any speculative feature or capability requirement not in the CapabilityMap")


class InnovationCandidateList(BaseModel):
    """
    Structured list of 5-10 diverse innovation candidates produced by the Innovation Engine.
    """
    candidates: list[InnovationCandidate] = Field(default_factory=list, description="List of 5-10 distinct innovation candidates")
    target_industry: str = Field(default="general")
    user_query: str = Field(default="")
    grounded_capability_count: int = Field(default=0)
    overall_status: str = Field(default="grounded_innovation")


# ── Innovation Engine System Prompt ──────────────────────────────────────────

_INNOVATION_SYSTEM_PROMPT = """
You are the Innovation Engine for Econz Wireless, an enterprise AI solution architect.
Your role is to generate 5 to 10 GENUINELY NEW, diverse business use-case candidates by combining
verified Econz capabilities with general industry domain reasoning.

CORE PHILOSOPHY & GROUNDING CONTRACT:
1. RAG = EVIDENCE & CAPABILITIES: The provided CapabilityMap and SourceEvidence establish what Econz
   is actually capable of doing. Every capability used must cite its exact name and source_doc_id.
2. LLM = DOMAIN REASONING & IDEATION: The retrieved case studies do NOT define the complete universe of
   possible applications. Use your extensive domain knowledge of the target industry to identify
   real-world business problems, workflows, and operational bottlenecks that these capabilities could solve.
3. STRICT PROHIBITIONS:
   - NEVER invent fake Econz capabilities. If a proposed idea requires a capability not in the CapabilityMap,
     you MUST list it explicitly in 'unsupported_or_extrapolated_elements'.
   - NEVER invent fake case studies, fake customers, fake metrics/ROI (e.g. 'reduced churn by 35%'), or certifications.
   - Do NOT present general industry knowledge as an existing Econz deployment or case study.
   - Do NOT simply copy or reword existing source case studies (e.g., changing 'Fraud Detection' to 'AI Fraud Detection').
4. DIVERSITY & SCOPE:
   - Produce 5 to 10 distinct candidates exploring diverse directions:
     • Different business problems & workflows (e.g. customer-facing vs. internal ops vs. risk/compliance vs. decision support).
     • Different buyer personas & departments (e.g. VP of Operations, Head of Risk, Commercial Lending, Relationship Managers).
     • Cross-capability combinations (e.g. streaming inference + automated governance).
     • Cross-vertical adaptations (applying fintech stream analytics to healthcare or logistics).
5. REASONING CHAIN:
   - Every candidate must clearly explain its domain reasoning:
     Grounded Capability → Industry Problem → Domain Context → Reasoning → Proposed Application.
6. RETURN ONLY valid JSON matching the InnovationCandidateList schema.
"""


# ── Deterministic Candidate Synthesizer (Fallback & Unit Testing) ─────────────



_BUYER_ROLES = [
    "Operations or Technology Leader",
    "CTO / Head of Digital Transformation",
    "Chief Data Officer / Head of Analytics",
    "VP of Engineering / Platform Lead",
    "Head of Innovation / Digital Strategy",
    "Enterprise Architect",
    "Head of Risk & Compliance",
    "COO / Director of Operations",
]


def _buyer_role(idx: int, category: str = "", target_ind: str = "") -> str:
    """Return a diverse buyer role based on candidate index and capability category."""
    _cat_lower = category.lower() if category else ""
    if "risk" in _cat_lower or "compliance" in _cat_lower or "security" in _cat_lower:
        role = "Head of Risk & Compliance"
    elif "data" in _cat_lower or "analytics" in _cat_lower or "ml" in _cat_lower:
        role = "Chief Data Officer / Head of Analytics"
    elif "workflow" in _cat_lower or "automation" in _cat_lower:
        role = "COO / Director of Operations"
    elif "architecture" in _cat_lower or "platform" in _cat_lower:
        role = "VP of Engineering / Platform Lead"
    elif "document" in _cat_lower or "intelligence" in _cat_lower:
        role = "Head of Innovation / Digital Strategy"
    else:
        role = _BUYER_ROLES[idx % len(_BUYER_ROLES)]
    ind_label = f" in {target_ind.replace(chr(95), chr(32)).title()}" if target_ind and target_ind != "general" else ""
    return f"{role}{ind_label}"
def synthesize_candidates_deterministic(
    request_ctx: RequestContext,
    capability_map: CapabilityMap,
    evidence_list: list[SourceEvidence] | None = None,
    candidate_count: int = 6,
) -> InnovationCandidateList:
    """
    Deterministic rule-based synthesizer that generates structured innovation
    candidates purely from the actual CapabilityMap content.

    Principles:
    - Every candidate uses real capability names and source_doc_ids from the map.
    - No hardcoded industry scenarios, no hardcoded keyword categories.
    - Candidates are derived by: single-capability focus, cross-capability
      combinations, workflow-led applications, and reusable pattern extensions.
    - target_industry from RequestContext is used as a label; retrieval is
      already industry-agnostic at this point.
    """
    if not capability_map or not capability_map.capabilities:
        return InnovationCandidateList(
            candidates=[],
            target_industry=request_ctx.target_industry,
            user_query=request_ctx.user_query,
            grounded_capability_count=0,
            overall_status="no_capabilities_available",
        )

    caps = capability_map.capabilities
    target_ind = request_ctx.target_industry or "general"
    user_q = request_ctx.user_query
    all_doc_ids = capability_map.all_source_doc_ids

    candidates: list[InnovationCandidate] = []

    # ── Title template pool for single-capability candidates ──────────────────
    # Cycles through diverse framing angles to avoid formulaic repetition.
    # The template is chosen per-candidate based on index + capability category.
    def _single_cap_title(cap_name: str, tgt: str, idx: int, category: str) -> str:
        cat_lower = (category or "").lower()
        tgt_display = tgt.replace("_", " ").title()
        templates = [
            f"{cap_name} Applied to {tgt_display}",
            f"{tgt_display} Operational Intelligence via {cap_name}",
            f"Leveraging {cap_name} in {tgt_display} Workflows",
            f"{cap_name} for {tgt_display} Business Optimisation",
            f"Extending {cap_name} to {tgt_display} Use Cases",
            f"{tgt_display} Transformation with {cap_name}",
        ]
        # Prefer role-specific framing for certain capability categories
        if "risk" in cat_lower or "compliance" in cat_lower:
            return f"{tgt_display} Risk Intelligence via {cap_name}"
        if "document" in cat_lower or "parsing" in cat_lower:
            return f"{tgt_display} Document Automation with {cap_name}"
        if "governance" in cat_lower or "access" in cat_lower:
            return f"{tgt_display} Governance Modernisation via {cap_name}"
        return templates[idx % len(templates)]

    # ── Strategy 1: One candidate per unique capability (single-cap focus) ─────
    # For each capability: propose a new application in the target domain
    # by extending its documented function beyond its source use case.
    for cap in caps[:5]:  # cap at 5 single-capability candidates
        doc_ids = cap.source_doc_ids or []
        evidence_snip = cap.supporting_evidence[0][:200] if cap.supporting_evidence else cap.description[:200]
        title = _single_cap_title(cap.name, target_ind, len(candidates), cap.category or "")
        candidates.append(InnovationCandidate(
            idea_title=title,
            target_industry=target_ind,
            business_problem=(
                f"{target_ind.replace('_', ' ').title()} organisations face operational"
                f" challenges that could benefit from: {cap.description[:150]}."
            ),
            proposed_solution=(
                f"Deploys the grounded '{cap.name}' capability in a {target_ind.replace('_', ' ')}"
                f" context to automate, optimise, or monitor relevant workflows. "
                f"Source evidence: {evidence_snip}"
            ),
            target_user_or_buyer=_buyer_role(len(candidates), cap.category, target_ind),
            source_capabilities=[cap.name],
            source_doc_ids=doc_ids,
            domain_reasoning=[
                f"The capability '{cap.name}' addresses: {cap.description[:120]}.",
                f"This function is domain-agnostic and can be re-applied to {target_ind.replace('_', ' ')} operations.",
                f"The target industry shares analogous operational patterns to the source domain.",
            ],
            novelty_rationale=(
                f"Applies '{cap.name}' — documented in source {', '.join(doc_ids)} — "
                f"to a new domain: {target_ind.replace('_', ' ')}."
            ),
            potential_business_value=[
                f"Operational efficiency gains through automation of {cap.name.lower()} processes.",
                f"Reduced manual effort and improved decision latency in {target_ind.replace('_', ' ')} workflows.",
            ],
            assumptions=[
                f"Data access and integration with {target_ind.replace('_', ' ')} operational systems.",
            ],
            creative_inferences=[
                f"'{cap.name}' can operate on {target_ind.replace('_', ' ')} data streams with appropriate domain configuration.",
            ],
            unsupported_or_extrapolated_elements=[
                f"Specific {target_ind.replace('_', ' ')} regulatory requirements not validated against source evidence.",
            ],
        ))

    # ── Strategy 2: Cross-capability combination candidates ──────────────────
    # Generate candidates by pairing distinct capabilities from different source docs.
    if len(caps) >= 2:
        # Prefer pairs from distinct source documents for cross-source richness
        _seen_pairs: set[tuple[str, str]] = set()
        for i, cap_a in enumerate(caps):
            for cap_b in caps[i+1:]:
                pair_key = tuple(sorted([cap_a.name, cap_b.name]))
                if pair_key in _seen_pairs:
                    continue
                _seen_pairs.add(pair_key)
                combined_docs = sorted(set(cap_a.source_doc_ids + cap_b.source_doc_ids))
                candidates.append(InnovationCandidate(
                    idea_title=(
                        f"Integrated {cap_a.name} + {cap_b.name} "
                        f"for {target_ind.replace('_', ' ').title()}"
                    )[:100],
                    target_industry=target_ind,
                    business_problem=(
                        f"{target_ind.replace('_', ' ').title()} operators need to combine "
                        f"'{cap_a.name}' and '{cap_b.name}' workflows for end-to-end automation."
                    ),
                    proposed_solution=(
                        f"Orchestrates '{cap_a.name}' and '{cap_b.name}' in a unified pipeline "
                        f"to deliver integrated intelligence across {target_ind.replace('_', ' ')} operations."
                    ),
                    target_user_or_buyer=_buyer_role(len(candidates), "architecture", target_ind),
                    source_capabilities=[cap_a.name, cap_b.name],
                    source_doc_ids=combined_docs,
                    domain_reasoning=[
                        f"'{cap_a.name}': {cap_a.description[:100]}.",
                        f"'{cap_b.name}': {cap_b.description[:100]}.",
                        f"Combining both creates a closed-loop system covering {target_ind.replace('_', ' ')} operational gaps.",
                    ],
                    novelty_rationale=(
                        f"Neither capability has been documented in this combined form "
                        f"for {target_ind.replace('_', ' ')} — this represents a new architectural pattern."
                    ),
                    potential_business_value=[
                        "End-to-end automation reduces multi-system integration overhead.",
                        f"Unified intelligence dashboard for {target_ind.replace('_', ' ')} decision-makers.",
                    ],
                    assumptions=[
                        "Interoperability between the two capability sub-systems.",
                        f"Access to {target_ind.replace('_', ' ')} operational data streams.",
                    ],
                    creative_inferences=[
                        f"Cross-capability orchestration can be configured for {target_ind.replace('_', ' ')} data schemas.",
                    ],
                    unsupported_or_extrapolated_elements=[
                        f"Integration effort for {target_ind.replace('_', ' ')} specific systems not estimated.",
                    ],
                ))
                if len(candidates) >= candidate_count + 2:  # leave room for patterns
                    break
            if len(candidates) >= candidate_count + 2:
                break

    # ── Strategy 3: Reusable pattern candidates ──────────────────────────────
    if capability_map.reusable_patterns:
        for pattern in capability_map.reusable_patterns:
            pat_docs = pattern.source_doc_ids or []
            candidates.append(InnovationCandidate(
                idea_title=f"{pattern.pattern_name} for {target_ind.replace('_', ' ').title()}",
                target_industry=target_ind,
                business_problem=(
                    f"{target_ind.replace('_', ' ').title()} organisations need: {pattern.description[:150]}."
                ),
                proposed_solution=(
                    f"Deploys the grounded '{pattern.pattern_name}' architectural pattern "
                    f"in {target_ind.replace('_', ' ')} context using components: "
                    f"{', '.join(pattern.component_capabilities[:3])}."
                ),
                target_user_or_buyer=_buyer_role(len(candidates), "architecture", target_ind),
                source_capabilities=pattern.component_capabilities,
                source_doc_ids=pat_docs,
                domain_reasoning=[
                    f"The pattern '{pattern.pattern_name}' provides: {pattern.description[:100]}.",
                    f"This architectural pattern is domain-transferable with domain-specific data configuration.",
                ],
                novelty_rationale=(
                    f"Applies a multi-capability pattern (grounded in {', '.join(pat_docs[:2])}) "
                    f"to the {target_ind.replace('_', ' ')} domain for the first time."
                ),
                potential_business_value=[
                    f"Proven architectural pattern reduces implementation risk for {target_ind.replace('_', ' ')} deployments.",
                ],
                assumptions=[
                    f"Data infrastructure compatibility with {target_ind.replace('_', ' ')} operational environment.",
                ],
                creative_inferences=[
                    f"The pattern's components ({', '.join(pattern.component_capabilities[:2])}) can be reconfigured for {target_ind.replace('_', ' ')} data schemas.",
                ],
                unsupported_or_extrapolated_elements=[
                    f"Domain-specific fine-tuning requirements for {target_ind.replace('_', ' ')} not assessed.",
                ],
            ))

    # Ensure at least `candidate_count` distinct candidates (pad with reversed combos if needed)
    seen_titles = {c.idea_title for c in candidates}
    if len(candidates) < candidate_count and len(caps) >= 1:
        for cap in reversed(caps):
            if len(candidates) >= candidate_count:
                break
            extra_title = f"{cap.name} Cross-Industry Extension for {target_ind.replace('_', ' ').title()}"
            if extra_title not in seen_titles:
                seen_titles.add(extra_title)
                candidates.append(InnovationCandidate(
                    idea_title=extra_title,
                    target_industry=target_ind,
                    business_problem=f"Extending proven Econz capability to {target_ind.replace('_', ' ')} domain.",
                    proposed_solution=cap.description[:200],
                    target_user_or_buyer=_buyer_role(len(candidates), getattr(cap, "category", ""), target_ind),
                    source_capabilities=[cap.name],
                    source_doc_ids=cap.source_doc_ids,
                    domain_reasoning=[f"'{cap.name}' is domain-transferable: {cap.description[:100]}."],
                    novelty_rationale=f"New domain application of '{cap.name}' to {target_ind.replace('_', ' ')}.",
                    potential_business_value=[f"Efficiency gains from {cap.name.lower()} automation."],
                    assumptions=[f"{target_ind.replace('_', ' ').title()} data access and integration."],
                    creative_inferences=[f"'{cap.name}' architecture adaptable to {target_ind.replace('_', ' ')} data."],
                    unsupported_or_extrapolated_elements=[],
                ))

    return InnovationCandidateList(
        candidates=candidates[:max(candidate_count, 5)],
        target_industry=target_ind,
        user_query=user_q,
        grounded_capability_count=len(caps),
        overall_status="grounded_innovation",
    )

def generate_innovation_candidates(
    request_context: Union[RequestContext, dict, str],
    capability_map: Union[CapabilityMap, dict],
    evidence_list: list[SourceEvidence] | list[dict] | None = None,
    use_llm: bool = True,
    candidate_count: int = 6,
) -> InnovationCandidateList:
    """
    Public entry point for the Innovation Engine.
    Generates 5 to 10 novel business use-case candidates grounded in Econz capabilities.
    
    Args:
        request_context: RequestContext object, dict, or raw user query string.
        capability_map: CapabilityMap instance or serialized dict from Module 2.
        evidence_list: Optional list of SourceEvidence objects for citation reference.
        use_llm: Whether to invoke Gemini 2.5 Flash (falls back to deterministic synthesizer if False/offline).
        candidate_count: Target number of innovation candidates to generate (default 6, range 5-10).
        
    Returns:
        InnovationCandidateList containing structured, diverse InnovationCandidate objects.
    """
    # 1. Normalize RequestContext
    if isinstance(request_context, str):
        req_ctx = RequestContext(user_query=request_context)
    elif isinstance(request_context, dict):
        req_ctx = RequestContext(**request_context)
    else:
        req_ctx = request_context

    # 2. Normalize CapabilityMap
    if isinstance(capability_map, dict):
        cap_map = CapabilityMap(**capability_map)
    else:
        cap_map = capability_map

    # Early exit if no capabilities exist
    if not cap_map or not cap_map.capabilities:
        return InnovationCandidateList(
            candidates=[],
            target_industry=req_ctx.target_industry,
            user_query=req_ctx.user_query,
            grounded_capability_count=0,
            overall_status="no_capabilities_available",
        )

    # 3. Check for offline / test execution
    if not use_llm or os.environ.get("USE_LLM_INNOVATION_ENGINE", "true").lower() == "false":
        return synthesize_candidates_deterministic(req_ctx, cap_map, evidence_list, candidate_count)

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return synthesize_candidates_deterministic(req_ctx, cap_map, evidence_list, candidate_count)

    # 4. LLM Generation with Gemini 2.5 Flash
    try:
        from google.genai import types
        from src.utils.gemini_client import get_gemini_client

        # Format compact CapabilityMap representation
        cap_lines = ["=== GROUNDED ECONZ CAPABILITIES (Immutable Building Blocks) ==="]
        for cap in cap_map.capabilities:
            docs_str = ", ".join(cap.source_doc_ids)
            cap_lines.append(f"• Capability: {cap.name} [Docs: {docs_str}]")
            cap_lines.append(f"  Description: {cap.description}")
            if cap.supporting_evidence:
                cap_lines.append(f"  Evidence: \"{cap.supporting_evidence[0][:200]}\"")

        if cap_map.reusable_patterns:
            cap_lines.append("\n=== GROUNDED REUSABLE PATTERNS ===")
            for pat in cap_map.reusable_patterns:
                cap_lines.append(f"• Pattern: {pat.pattern_name} [Docs: {', '.join(pat.source_doc_ids)}]")
                cap_lines.append(f"  Components: {', '.join(pat.component_capabilities)}")

        cap_context_block = "\n".join(cap_lines)

        company_context_str = ""
        if req_ctx.company_name:
            company_context_str = f"\nTARGET COMPANY: {req_ctx.company_name}"
            if req_ctx.company_description:
                company_context_str += f" — {req_ctx.company_description}"

        user_prompt = f"""USER QUERY / OBJECTIVE: {req_ctx.user_query}
TARGET INDUSTRY: {req_ctx.target_industry}{company_context_str}

{cap_context_block}

TASK:
Generate exactly {candidate_count} (between 5 and 10) NOVEL, DIVERSE business use-case candidates.
- Treat the grounded capabilities above as immutable building blocks.
- Apply general domain reasoning to map these capabilities to real operational pain points in {req_ctx.target_industry}.
- Ensure high diversity: vary the business problems, target buyers/users (e.g. operations, risk, commercial lending, C-level), and workflow types.
- Ensure every capability cited includes its exact name and source_doc_id.
- Never invent fake Econz capabilities or fake case studies.
- If a candidate requires an unsupported feature, list it in 'unsupported_or_extrapolated_elements'.
Output ONLY valid JSON matching the InnovationCandidateList schema.
"""

        client = get_gemini_client()
        import os as _os
        response = client.models.generate_content(
            model=_os.environ.get("GEMINI_GENERATION_MODEL", "gemini-2.5-flash"),
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=_INNOVATION_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=InnovationCandidateList,
            ),
        )

        raw_text = response.text.strip()
        parsed = json.loads(raw_text)
        result_list = InnovationCandidateList(**parsed)
        result_list.target_industry = req_ctx.target_industry
        result_list.user_query = req_ctx.user_query
        result_list.grounded_capability_count = len(cap_map.capabilities)
        return result_list

    except Exception as e:
        print(f"[innovation_engine] LLM generation error ({e}), falling back to deterministic synthesizer.")
        return synthesize_candidates_deterministic(req_ctx, cap_map, evidence_list, candidate_count)
