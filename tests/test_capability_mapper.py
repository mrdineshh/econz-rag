"""
tests/test_capability_mapper.py

Unit tests for Module 2: Capability & Pattern Mapping.
Validates:
1. Single evidence document produces capabilities.
2. Multiple evidence documents produce a combined capability map.
3. Duplicate/similar capabilities are normalized when appropriate.
4. Source document IDs are preserved after normalization.
5. Business problems retain source traceability.
6. Technical mechanisms remain separate from business capabilities.
7. Workflow patterns retain source traceability.
8. Cross-source patterns correctly reference multiple source documents.
9. Unsupported capabilities are NOT created.
10. Generic industry knowledge is NOT automatically inserted.
11. New business use cases are NOT generated.
12. Empty or incomplete evidence is handled safely.
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generation.evidence_analyzer import SourceEvidence, EconzCapability
from src.generation.capability_mapper import (
    CapabilityMap,
    MappedCapability,
    MappedBusinessProblem,
    MappedTechnicalMechanism,
    MappedWorkflowPattern,
    ReusableCrossSourcePattern,
    CapabilityRelationship,
    build_capability_map,
)


# ── 1. Single Evidence Document ───────────────────────────────────────────────

def test_single_evidence_document_mapping():
    """Verify capabilities, problems, and mechanisms are mapped from a single SourceEvidence."""
    ev = SourceEvidence(
        doc_id="FIN-001",
        filename="01_fintech_fraud.pdf",
        source_vertical="fintech",
        business_problems=["False positive alert fatigue in banking"],
        econz_capabilities=[
            EconzCapability(
                name="Real-time transaction stream scoring engine",
                evidence="Sub-100ms stream scoring engine detects anomalous transactions.",
                source_doc_id="FIN-001",
            )
        ],
        technical_mechanisms=["Streaming Machine Learning", "Webhook Integration"],
        workflows=["Transaction Monitoring Workflow"],
        outcomes=["Reduced false positives by 42%"],
        proof_points=["Saved $1.2M annually"],
    )

    cap_map = build_capability_map([ev])

    assert isinstance(cap_map, CapabilityMap)
    assert len(cap_map.capabilities) == 1
    assert cap_map.capabilities[0].name == "Real-Time Transaction Stream Scoring"
    assert cap_map.capabilities[0].source_doc_ids == ["FIN-001"]
    assert len(cap_map.business_problems) == 1
    assert cap_map.business_problems[0].source_doc_ids == ["FIN-001"]
    assert len(cap_map.technical_mechanisms) == 2
    assert cap_map.all_source_doc_ids == ["FIN-001"]


# ── 2. Multiple Evidence Documents ────────────────────────────────────────────

def test_multiple_evidence_documents_mapping():
    """Verify distinct evidence documents are aggregated into a unified CapabilityMap."""
    ev1 = SourceEvidence(
        doc_id="FIN-001",
        source_vertical="fintech",
        econz_capabilities=[
            EconzCapability(
                name="Real-time transaction stream scoring",
                evidence="Analyzes transactions in real-time.",
                source_doc_id="FIN-001",
            )
        ],
        business_problems=["Payment fraud losses"],
    )
    ev2 = SourceEvidence(
        doc_id="GW-002",
        source_vertical="google_workspace",
        econz_capabilities=[
            EconzCapability(
                name="Automated Google Workspace access governance and permission audit",
                evidence="Scans and remediates Workspace permissions automatically.",
                source_doc_id="GW-002",
            )
        ],
        business_problems=["Inefficient manual permission reviews"],
    )

    cap_map = build_capability_map([ev1, ev2])

    assert len(cap_map.capabilities) == 2
    cap_names = [c.name for c in cap_map.capabilities]
    assert "Real-Time Transaction Stream Scoring" in cap_names
    assert "Workspace Access Governance & Automated Auditing" in cap_names
    assert set(cap_map.all_source_doc_ids) == {"FIN-001", "GW-002"}


# ── 3. Capability Normalization & Merging ─────────────────────────────────────

def test_capability_normalization_and_merging():
    """Verify similar capabilities across multiple docs are normalized to a canonical capability."""
    ev1 = SourceEvidence(
        doc_id="FIN-001",
        econz_capabilities=[
            EconzCapability(
                name="Real-time transaction monitoring",
                evidence="Monitors transactions continuously.",
                source_doc_id="FIN-001",
            )
        ],
    )
    ev2 = SourceEvidence(
        doc_id="FIN-008",
        econz_capabilities=[
            EconzCapability(
                name="Sub-100ms streaming transaction anomaly scoring",
                evidence="Provides sub-100ms stream scoring.",
                source_doc_id="FIN-008",
            )
        ],
    )

    cap_map = build_capability_map([ev1, ev2])

    # Should be normalized into a single canonical capability
    assert len(cap_map.capabilities) == 1
    canonical_cap = cap_map.capabilities[0]
    assert canonical_cap.name == "Real-Time Transaction Stream Scoring"


# ── 4. Source Document IDs Preserved After Normalization ───────────────────────

def test_source_doc_ids_preservation():
    """Verify all source doc_ids are preserved when capabilities are merged."""
    ev1 = SourceEvidence(
        doc_id="FIN-001",
        econz_capabilities=[
            EconzCapability(
                name="Real-time stream scoring",
                evidence="Evidence A",
                source_doc_id="FIN-001",
            )
        ],
    )
    ev2 = SourceEvidence(
        doc_id="FIN-008",
        econz_capabilities=[
            EconzCapability(
                name="Transaction stream scoring engine",
                evidence="Evidence B",
                source_doc_id="FIN-008",
            )
        ],
    )

    cap_map = build_capability_map([ev1, ev2])
    cap = cap_map.capabilities[0]

    assert set(cap.source_doc_ids) == {"FIN-001", "FIN-008"}
    assert len(cap.supporting_evidence) == 2


# ── 5. Business Problems Source Traceability ──────────────────────────────────

def test_business_problems_traceability():
    """Verify business problems retain precise source document IDs."""
    ev1 = SourceEvidence(
        doc_id="FIN-001",
        business_problems=["Alert fatigue in banking"],
    )
    ev2 = SourceEvidence(
        doc_id="FIN-003",
        business_problems=["Alert fatigue in banking", "Cross-border payment fraud losses"],
    )

    cap_map = build_capability_map([ev1, ev2])

    alert_prob = next(p for p in cap_map.business_problems if "Alert Fatigue" in p.name)
    assert set(alert_prob.source_doc_ids) == {"FIN-001", "FIN-003"}


# ── 6. Technical Mechanisms Separation ────────────────────────────────────────

def test_technical_mechanisms_separation():
    """Verify technical mechanisms are tracked separately from business capabilities."""
    ev = SourceEvidence(
        doc_id="CLD-003",
        econz_capabilities=[
            EconzCapability(
                name="Automated data ingestion pipeline",
                evidence="Ingests data automatically.",
                source_doc_id="CLD-003",
            )
        ],
        technical_mechanisms=["Streaming Machine Learning", "Vector Search", "API Gateway"],
    )

    cap_map = build_capability_map([ev])

    cap_names = [c.name for c in cap_map.capabilities]
    mech_names = [m.name for m in cap_map.technical_mechanisms]

    assert "Automated Document Ingestion & Parsing" in cap_names
    assert "Streaming Machine Learning" not in cap_names
    assert "Vector Search" in mech_names
    assert "API Gateway" in mech_names


# ── 7. Workflow Patterns Traceability ─────────────────────────────────────────

def test_workflow_patterns_traceability():
    """Verify workflow patterns contain ordered steps and source traceability."""
    ev = SourceEvidence(
        doc_id="FIN-001",
        workflows=["Transaction Monitoring Workflow"],
    )

    cap_map = build_capability_map([ev])

    assert len(cap_map.workflows) == 1
    wf = cap_map.workflows[0]
    assert wf.name == "Transaction Monitoring Workflow"
    assert len(wf.steps) > 1
    assert "FIN-001" in wf.source_doc_ids


# ── 8. Cross-Source Patterns Multi-Document Reference ─────────────────────────

def test_cross_source_patterns_multi_document_reference():
    """Verify cross-source patterns combine capabilities across distinct source documents."""
    ev1 = SourceEvidence(
        doc_id="FIN-001",
        econz_capabilities=[
            EconzCapability(
                name="Real-time transaction stream scoring",
                evidence="Real-time stream scoring.",
                source_doc_id="FIN-001",
            )
        ],
    )
    ev2 = SourceEvidence(
        doc_id="GW-002",
        econz_capabilities=[
            EconzCapability(
                name="Workspace access governance",
                evidence="Automated workspace permission alert.",
                source_doc_id="GW-002",
            )
        ],
    )

    cap_map = build_capability_map([ev1, ev2])

    assert len(cap_map.reusable_patterns) > 0
    multi_doc_patterns = [p for p in cap_map.reusable_patterns if len(p.source_doc_ids) >= 2]
    assert len(multi_doc_patterns) > 0
    pattern = multi_doc_patterns[0]
    assert "FIN-001" in pattern.source_doc_ids
    assert "GW-002" in pattern.source_doc_ids
    assert len(pattern.component_capabilities) >= 2


# ── 9. Unsupported Capabilities are NOT Created ───────────────────────────────

def test_unsupported_capabilities_not_created():
    """Verify unmentioned capabilities are never hallucinated into the map."""
    ev = SourceEvidence(
        doc_id="FIN-001",
        econz_capabilities=[
            EconzCapability(
                name="Real-time transaction stream scoring",
                evidence="Real-time stream scoring.",
                source_doc_id="FIN-001",
            )
        ],
    )

    cap_map = build_capability_map([ev])

    all_names = " ".join([c.name.lower() for c in cap_map.capabilities])
    assert "blockchain ledger" not in all_names
    assert "autonomous drone control" not in all_names
    assert "quantum cryptography" not in all_names


# ── 10. Generic Industry Knowledge NOT Automatically Inserted ─────────────────

def test_generic_industry_knowledge_not_inserted():
    """Verify business problems only come from explicit evidence, not generic assumptions."""
    ev = SourceEvidence(
        doc_id="FIN-001",
        business_problems=["Payment fraud losses"],
    )

    cap_map = build_capability_map([ev])

    prob_names = [p.name.lower() for p in cap_map.business_problems]
    assert not any("hospital wait times" in p for p in prob_names)
    assert not any("supply chain shipping delays" in p for p in prob_names)


# ── 11. New Business Use Cases NOT Generated ──────────────────────────────────

def test_no_new_business_use_cases_generated():
    """Verify the capability mapper does not output business recommendations or pitches."""
    ev = SourceEvidence(
        doc_id="FIN-001",
        econz_capabilities=[
            EconzCapability(
                name="Real-time transaction stream scoring",
                evidence="Real-time stream scoring.",
                source_doc_id="FIN-001",
            )
        ],
    )

    cap_map = build_capability_map([ev])

    # CapabilityMap should not contain pitch decks, emails, or speculative use cases
    assert not hasattr(cap_map, "pitch_deck")
    assert not hasattr(cap_map, "cold_email")
    assert not hasattr(cap_map, "new_use_cases")
    for pattern in cap_map.reusable_patterns:
        assert not "pitch this to" in pattern.description.lower()
        assert not "our price is" in pattern.description.lower()


# ── 12. Empty or Incomplete Evidence Handled Safely ───────────────────────────

def test_empty_or_incomplete_evidence_handling():
    """Verify empty list or evidence with missing fields produces a valid empty CapabilityMap."""
    empty_map = build_capability_map([])
    assert isinstance(empty_map, CapabilityMap)
    assert len(empty_map.capabilities) == 0
    assert len(empty_map.business_problems) == 0
    assert len(empty_map.all_source_doc_ids) == 0

    incomplete_ev = SourceEvidence(doc_id="INC-001")
    inc_map = build_capability_map([incomplete_ev])
    assert isinstance(inc_map, CapabilityMap)
    assert len(inc_map.capabilities) == 0
    assert inc_map.all_source_doc_ids == ["INC-001"]


if __name__ == "__main__":
    test_single_evidence_document_mapping()
    test_multiple_evidence_documents_mapping()
    test_capability_normalization_and_merging()
    test_source_doc_ids_preservation()
    test_business_problems_traceability()
    test_technical_mechanisms_separation()
    test_workflow_patterns_traceability()
    test_cross_source_patterns_multi_document_reference()
    test_unsupported_capabilities_not_created()
    test_generic_industry_knowledge_not_inserted()
    test_no_new_business_use_cases_generated()
    test_empty_or_incomplete_evidence_handling()
    print("All unit tests in test_capability_mapper.py PASSED!")
