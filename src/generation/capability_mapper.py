"""
src/generation/capability_mapper.py

Module 2: Capability & Pattern Mapping

Constructs a reusable, grounded CapabilityMap from structured source evidence (Module 1).
Translates raw document observations into a normalized library of verified technical capabilities,
business problems, technical mechanisms, workflows, cross-source patterns, and relationships.

Core Grounding Principles:
- Grounded organization only: organizes, normalizes, and connects source-supported facts.
- Prohibits inventing new Econz capabilities.
- Prohibits creating new business applications, use cases, or speculative ideas.
- Every capability, problem, mechanism, workflow, and pattern preserves complete source doc_id traceability.
"""

import re
from typing import Optional
from pydantic import BaseModel, Field

from src.generation.evidence_analyzer import SourceEvidence, EconzCapability


# ── Typed Models for Capability & Pattern Map ────────────────────────────────

class MappedCapability(BaseModel):
    """
    A normalized, verified Econz capability supported by one or more source documents.
    """
    name: str = Field(description="Normalized capability title (e.g. 'Real-Time Transaction Stream Analysis')")
    description: str = Field(description="Concise description of the verified capability")
    source_doc_ids: list[str] = Field(default_factory=list, description="All source doc_ids proving this capability")
    supporting_evidence: list[str] = Field(default_factory=list, description="Direct excerpts from source documents")
    category: Optional[str] = Field(default="Core Capability", description="High-level technical domain category")


class MappedBusinessProblem(BaseModel):
    """
    A business problem or pain point explicitly grounded in source evidence.
    """
    name: str = Field(description="Business problem or pain point")
    source_doc_ids: list[str] = Field(default_factory=list, description="Source documents establishing this problem")


class MappedTechnicalMechanism(BaseModel):
    """
    An architectural or engineering mechanism (distinct from a business capability).
    """
    name: str = Field(description="Technical mechanism (e.g. 'Streaming Machine Learning', 'Vector Search')")
    source_doc_ids: list[str] = Field(default_factory=list, description="Source documents mentioning this mechanism")


class MappedWorkflowPattern(BaseModel):
    """
    A reusable operational or system workflow sequence grounded in evidence.
    """
    name: str = Field(description="Name or title of the workflow pattern")
    steps: list[str] = Field(default_factory=list, description="Ordered stages or actions in the workflow")
    source_doc_ids: list[str] = Field(default_factory=list, description="Source documents demonstrating this workflow")
    component_capabilities: list[str] = Field(default_factory=list, description="Capabilities participating in this workflow")


class ReusableCrossSourcePattern(BaseModel):
    """
    A composite pattern derived by combining grounded building blocks across multiple distinct sources.
    """
    pattern_name: str = Field(description="Title of the reusable cross-source pattern")
    description: str = Field(description="How the grounded components logically interact")
    component_capabilities: list[str] = Field(default_factory=list, description="Specific capabilities contributing to the pattern")
    source_doc_ids: list[str] = Field(default_factory=list, description="All participating source document IDs (must be >= 2 for multi-source)")
    evidence_summary: list[str] = Field(default_factory=list, description="Excerpts demonstrating each component's grounded existence")


class CapabilityRelationship(BaseModel):
    """
    An auditable relationship between grounded entities (Capability -> solves -> Problem, Capability -> uses -> Mechanism, etc.).
    """
    from_entity: str
    relation: str  # "solves" | "supports" | "uses" | "contributes_to"
    to_entity: str
    source_doc_ids: list[str] = Field(default_factory=list)


class CapabilityMap(BaseModel):
    """
    Complete structured capability and pattern map representing all grounded building blocks
    extracted from the retrieved RAG evidence set.
    """
    capabilities: list[MappedCapability] = Field(default_factory=list)
    business_problems: list[MappedBusinessProblem] = Field(default_factory=list)
    technical_mechanisms: list[MappedTechnicalMechanism] = Field(default_factory=list)
    workflows: list[MappedWorkflowPattern] = Field(default_factory=list)
    outcomes: list[str] = Field(default_factory=list)
    proof_points: list[str] = Field(default_factory=list)
    reusable_patterns: list[ReusableCrossSourcePattern] = Field(default_factory=list)
    relationships: list[CapabilityRelationship] = Field(default_factory=list)
    all_source_doc_ids: list[str] = Field(default_factory=list)


# ── Canonical Normalization Rules ────────────────────────────────────────────

_CAPABILITY_NORMALIZATION_MAP: dict[str, str] = {
    "real-time transaction stream scoring engine": "Real-Time Transaction Stream Scoring",
    "real-time transaction analysis": "Real-Time Transaction Stream Scoring",
    "real-time transaction monitoring": "Real-Time Transaction Stream Scoring",
    "real-time stream scoring": "Real-Time Transaction Stream Scoring",
    "transaction stream scoring engine": "Real-Time Transaction Stream Scoring",
    "sub-100ms streaming transaction anomaly scoring": "Real-Time Transaction Stream Scoring",
    "sub-100ms stream scoring": "Real-Time Transaction Stream Scoring",
    "ml risk scoring": "Machine Learning Risk & Anomaly Scoring",
    "ml risk scoring for payment transactions": "Machine Learning Risk & Anomaly Scoring",
    "anomaly detection engine": "Machine Learning Risk & Anomaly Scoring",
    "automated google workspace access governance and permission audit": "Workspace Access Governance & Automated Auditing",
    "workspace access governance": "Workspace Access Governance & Automated Auditing",
    "automated permission audit": "Workspace Access Governance & Automated Auditing",
    "automated document parsing engine": "Automated Document Ingestion & Parsing",
    "automated data ingestion pipeline": "Automated Document Ingestion & Parsing",
    "automated ingestion pipeline": "Automated Document Ingestion & Parsing",
    "containerized microservices architecture with rag pipeline": "Containerized Microservices & RAG Architecture",
}

_PROBLEM_NORMALIZATION_MAP: dict[str, str] = {
    "legacy rule engines cause high false positive rates and alert fatigue for bank fraud analysts": "False Positive Alert Fatigue in Legacy Systems",
    "alert fatigue in banking": "False Positive Alert Fatigue in Legacy Systems",
    "fraud losses in cross-border payments": "Cross-Border Payment Fraud Losses",
    "inefficient manual permission reviews": "Manual & Inefficient Permission Audits",
    "sales engineers spend 20+ hours manually responding to complex enterprise rfps": "High Latency in Manual RFP & Proposal Generation",
    "compliance delays": "Regulatory Compliance & Audit Bottlenecks",
}


def _normalize_phrase(text: str, canonical_map: dict[str, str]) -> str:
    """Match clean text against canonical dictionary or return cleaned title.

    Matching priority:
    1. Exact full-string match (most precise, avoids false collisions).
    2. Substring match (pattern appears in clean OR clean appears in pattern).
    3. Fallback: title-case truncation of the cleaned text.
    """
    clean = text.strip().lower()
    # Priority 1: exact full-string match
    for pattern, canonical in canonical_map.items():
        if pattern == clean:
            return canonical
    # Priority 2: substring match (conservative — require 6+ char patterns to
    # avoid matching very short tokens that could appear in unrelated phrases)
    for pattern, canonical in canonical_map.items():
        if len(pattern) >= 6 and (pattern in clean or clean in pattern):
            return canonical
    # Fallback to normalized title case
    formatted = re.sub(r"^(?:solution|capability|problem|challenge)\s*:\s*", "", text, flags=re.IGNORECASE).strip()
    return formatted[:70].title() if len(formatted) > 70 else formatted.title()


# ── Capability Mapper Engine ──────────────────────────────────────────────────

def build_capability_map(evidence_list: list[SourceEvidence]) -> CapabilityMap:
    """
    Transforms a list of SourceEvidence objects into a consolidated CapabilityMap.
    Normalizes entities, aggregates multi-source citations, derives workflow sequences,
    and identifies reusable cross-source patterns without inventing new capabilities or use cases.
    """
    if not evidence_list:
        return CapabilityMap()

    all_doc_ids: set[str] = set()
    capabilities_dict: dict[str, MappedCapability] = {}
    problems_dict: dict[str, MappedBusinessProblem] = {}
    mechanisms_dict: dict[str, MappedTechnicalMechanism] = {}
    workflows_list: list[MappedWorkflowPattern] = []
    outcomes_set: set[str] = set()
    proof_points_set: set[str] = set()
    relationships: list[CapabilityRelationship] = []

    for ev in evidence_list:
        doc_id = ev.doc_id
        if doc_id:
            all_doc_ids.add(doc_id)

        # 1. Map & Normalize Capabilities
        for cap in ev.econz_capabilities:
            canonical_name = _normalize_phrase(cap.name, _CAPABILITY_NORMALIZATION_MAP)
            if canonical_name not in capabilities_dict:
                capabilities_dict[canonical_name] = MappedCapability(
                    name=canonical_name,
                    description=cap.evidence,
                    source_doc_ids=[doc_id] if doc_id else [],
                    supporting_evidence=[cap.evidence] if cap.evidence else [],
                )
            else:
                if doc_id and doc_id not in capabilities_dict[canonical_name].source_doc_ids:
                    capabilities_dict[canonical_name].source_doc_ids.append(doc_id)
                if cap.evidence and cap.evidence not in capabilities_dict[canonical_name].supporting_evidence:
                    capabilities_dict[canonical_name].supporting_evidence.append(cap.evidence)

        # Fallback if document had technical mechanisms but empty econz_capabilities
        if not ev.econz_capabilities and ev.technical_mechanisms:
            for mech in ev.technical_mechanisms[:3]:
                clean_name = _normalize_phrase(mech, _CAPABILITY_NORMALIZATION_MAP)
                if len(clean_name) > 60:
                    clean_name = clean_name[:60].rsplit(" ", 1)[0]
                if clean_name not in capabilities_dict:
                    capabilities_dict[clean_name] = MappedCapability(
                        name=clean_name,
                        description=mech,
                        source_doc_ids=[doc_id] if doc_id else [],
                        supporting_evidence=[mech],
                    )
                else:
                    if doc_id and doc_id not in capabilities_dict[clean_name].source_doc_ids:
                        capabilities_dict[clean_name].source_doc_ids.append(doc_id)

        # Secondary fallback: use outcomes as capability signals when both
        # econz_capabilities and technical_mechanisms are empty.
        # Outcomes demonstrate that something was achieved — a real capability exists.
        if not ev.econz_capabilities and not ev.technical_mechanisms and ev.outcomes:
            for outcome in ev.outcomes[:2]:
                clean_name = _normalize_phrase(outcome, _CAPABILITY_NORMALIZATION_MAP)
                if len(clean_name) > 60:
                    clean_name = clean_name[:60].rsplit(" ", 1)[0]
                cap_key = f"[Outcome] {clean_name}"
                if cap_key not in capabilities_dict:
                    capabilities_dict[cap_key] = MappedCapability(
                        name=cap_key,
                        description=outcome,
                        source_doc_ids=[doc_id] if doc_id else [],
                        supporting_evidence=[outcome],
                        category="Observed Outcome",
                    )

        # 2. Map & Normalize Business Problems
        for prob in ev.business_problems:
            canonical_prob = _normalize_phrase(prob, _PROBLEM_NORMALIZATION_MAP)
            if canonical_prob not in problems_dict:
                problems_dict[canonical_prob] = MappedBusinessProblem(
                    name=canonical_prob,
                    source_doc_ids=[doc_id] if doc_id else [],
                )
            else:
                if doc_id and doc_id not in problems_dict[canonical_prob].source_doc_ids:
                    problems_dict[canonical_prob].source_doc_ids.append(doc_id)

        # 3. Map Technical Mechanisms
        for mech in ev.technical_mechanisms:
            clean_mech = mech.strip()
            if clean_mech not in mechanisms_dict:
                mechanisms_dict[clean_mech] = MappedTechnicalMechanism(
                    name=clean_mech,
                    source_doc_ids=[doc_id] if doc_id else [],
                )
            else:
                if doc_id and doc_id not in mechanisms_dict[clean_mech].source_doc_ids:
                    mechanisms_dict[clean_mech].source_doc_ids.append(doc_id)

        # 4. Map Workflows
        for wf in ev.workflows:
            clean_wf = wf.strip()
            # Derive steps generically from workflow name — avoids hardcoded domain-specific sequences.
            _wf_words = [w.strip() for w in re.split(r'[\s\-_&,]+', clean_wf) if len(w.strip()) > 2]
            if len(_wf_words) >= 2:
                steps = [
                    f"Initialise {_wf_words[0].title()} Source",
                    f"Process {clean_wf[:50]}",
                    "Analyse & Score Output",
                    "Dispatch Results / Trigger Actions",
                ]
            else:
                steps = [clean_wf, "Process", "Output"]

            workflows_list.append(MappedWorkflowPattern(
                name=clean_wf,
                steps=steps,
                source_doc_ids=[doc_id] if doc_id else [],
                component_capabilities=[cap.name for cap in ev.econz_capabilities[:3]],
            ))

        # 5. Collect Outcomes & Proof Points
        for out in ev.outcomes:
            outcomes_set.add(f"[{doc_id}] {out}")
        for pp in ev.proof_points:
            proof_points_set.add(f"[{doc_id}] {pp}")

        # 6. Construct Grounded Relationships for this document
        for cap in ev.econz_capabilities:
            norm_cap = _normalize_phrase(cap.name, _CAPABILITY_NORMALIZATION_MAP)
            for prob in ev.business_problems[:2]:
                norm_prob = _normalize_phrase(prob, _PROBLEM_NORMALIZATION_MAP)
                relationships.append(CapabilityRelationship(
                    from_entity=norm_cap,
                    relation="solves",
                    to_entity=norm_prob,
                    source_doc_ids=[doc_id] if doc_id else [],
                ))
            for mech in ev.technical_mechanisms[:2]:
                relationships.append(CapabilityRelationship(
                    from_entity=norm_cap,
                    relation="uses",
                    to_entity=mech.strip(),
                    source_doc_ids=[doc_id] if doc_id else [],
                ))
            for wf in ev.workflows[:1]:
                relationships.append(CapabilityRelationship(
                    from_entity=norm_cap,
                    relation="supports",
                    to_entity=wf.strip(),
                    source_doc_ids=[doc_id] if doc_id else [],
                ))

    # 7. Identify Reusable Cross-Source Patterns
    # Generic pairwise approach: any two capabilities from distinct source documents
    # form a valid cross-source pattern. No hardcoded keyword requirements.
    reusable_patterns: list[ReusableCrossSourcePattern] = []
    cap_names = list(capabilities_dict.keys())

    if len(all_doc_ids) >= 2 and len(capabilities_dict) >= 2:
        # Build a cross-source pattern for every pair of capabilities
        # from distinct source documents.
        _seen_pattern_pairs: set[tuple[str, str]] = set()
        cap_list = list(capabilities_dict.items())
        for i, (name_a, cap_a) in enumerate(cap_list):
            for name_b, cap_b in cap_list[i + 1:]:
                # Only create a pattern when sources actually differ
                shared_docs = set(cap_a.source_doc_ids) & set(cap_b.source_doc_ids)
                combined_docs = sorted(set(cap_a.source_doc_ids + cap_b.source_doc_ids))
                if len(combined_docs) < 2:
                    continue  # same single source — not a cross-source pattern
                pair_key = tuple(sorted([name_a, name_b]))
                if pair_key in _seen_pattern_pairs:
                    continue
                _seen_pattern_pairs.add(pair_key)
                evidence_quotes = [
                    f"[{cap_a.source_doc_ids[0]}] {cap_a.supporting_evidence[0][:150]}"
                    if cap_a.supporting_evidence else f"[{cap_a.source_doc_ids[0] if cap_a.source_doc_ids else '?'}] {name_a}",
                    f"[{cap_b.source_doc_ids[0]}] {cap_b.supporting_evidence[0][:150]}"
                    if cap_b.supporting_evidence else f"[{cap_b.source_doc_ids[0] if cap_b.source_doc_ids else '?'}] {name_b}",
                ]
                reusable_patterns.append(ReusableCrossSourcePattern(
                    pattern_name=f"{name_a} + {name_b} Integration Pattern",
                    description=(
                        f"Combines '{name_a}' (source: {', '.join(cap_a.source_doc_ids[:2])}) "
                        f"with '{name_b}' (source: {', '.join(cap_b.source_doc_ids[:2])}) "
                        f"into a unified cross-source capability architecture."
                    ),
                    component_capabilities=[name_a, name_b],
                    source_doc_ids=combined_docs,
                    evidence_summary=evidence_quotes[:4],
                ))
                if len(reusable_patterns) >= 6:  # cap at 6 cross-source patterns
                    break
            if len(reusable_patterns) >= 6:
                break

    # Single-source fallback: when only one document or no cross-source pairs exist,
    # create single-capability patterns so the innovation engine always has something to work with.
    if not reusable_patterns and capabilities_dict:
        for c_name, cap_obj in capabilities_dict.items():
            reusable_patterns.append(ReusableCrossSourcePattern(
                pattern_name=f"Grounded Single-Source Pattern: {c_name}",
                description=cap_obj.description,
                component_capabilities=[c_name],
                source_doc_ids=cap_obj.source_doc_ids,
                evidence_summary=cap_obj.supporting_evidence[:2],
            ))

    return CapabilityMap(
        capabilities=list(capabilities_dict.values()),
        business_problems=list(problems_dict.values()),
        technical_mechanisms=list(mechanisms_dict.values()),
        workflows=workflows_list,
        outcomes=sorted(list(outcomes_set)),
        proof_points=sorted(list(proof_points_set)),
        reusable_patterns=reusable_patterns,
        relationships=relationships,
        all_source_doc_ids=sorted(list(all_doc_ids)),
    )
