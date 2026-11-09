"""
tests/test_evidence_analyzer.py

Unit tests for Module 1: Structured Evidence Extraction.
Validates:
1. Single document with explicit capabilities.
2. Multiple documents.
3. Technical mechanisms extraction.
4. Business problems extraction.
5. Outcomes and proof points extraction.
6. Missing metadata handling.
7. Source traceability (every capability retains source_doc_id).
8. No fabricated capabilities (only text-supported capabilities).
9. No fabricated metrics (only text-supported numbers/percentages).
10. No accidental ideation (factual extraction only).
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generation.evidence_analyzer import (
    SourceEvidence,
    EconzCapability,
    StructuredEvidenceReport,
    extract_evidence_heuristic,
    analyze_evidence,
)
from src.retrieval.retriever import RetrievalResult


# ── 1. Test Single Document with Explicit Capabilities ────────────────────────

def test_single_document_explicit_capabilities():
    """Verify capabilities and evidence quotes are extracted from a single document."""
    chunks = [
        {
            "doc_id": "FIN-001",
            "filename": "01_fintech_fraud.pdf",
            "industry": "fintech",
            "doc_type": "use_case",
            "text": (
                "Problem: Legacy rule engines cause high false positive rates and alert fatigue for bank fraud analysts. "
                "Capability: Real-time transaction stream scoring engine detects suspicious payment anomalies in sub-100ms. "
                "Technical mechanism: Streaming machine learning pipeline on Google Cloud with Webhook integration. "
                "Result: Achieved 42% reduction in false positives and saved $1.2M in annual fraud losses."
            ),
        }
    ]
    evidences = extract_evidence_heuristic(chunks)
    assert len(evidences) == 1
    ev = evidences[0]
    assert ev.doc_id == "FIN-001"
    assert ev.filename == "01_fintech_fraud.pdf"
    assert ev.source_vertical == "fintech"
    assert len(ev.econz_capabilities) > 0
    cap = ev.econz_capabilities[0]
    assert cap.source_doc_id == "FIN-001"
    assert "real-time transaction stream scoring" in cap.evidence.lower() or "sub-100ms" in cap.evidence.lower()


# ── 2. Test Multiple Documents ────────────────────────────────────────────────

def test_multiple_documents_aggregation():
    """Verify distinct source documents are aggregated without blending or cross-contamination."""
    chunks = [
        {
            "doc_id": "FIN-001",
            "filename": "01_fintech_fraud.pdf",
            "industry": "fintech",
            "text": "Capability: ML risk scoring for payment transactions. Problem: Fraud losses in cross-border payments.",
        },
        {
            "doc_id": "GW-002",
            "filename": "02_workspace_security.pdf",
            "industry": "google_workspace",
            "text": "Capability: Automated Google Workspace access governance and permission audit. Problem: Inefficient manual permission reviews.",
        },
    ]
    evidences = extract_evidence_heuristic(chunks)
    assert len(evidences) == 2
    doc_ids = {ev.doc_id for ev in evidences}
    assert doc_ids == {"FIN-001", "GW-002"}
    
    fin_ev = next(ev for ev in evidences if ev.doc_id == "FIN-001")
    gw_ev = next(ev for ev in evidences if ev.doc_id == "GW-002")
    
    assert fin_ev.source_vertical == "fintech"
    assert gw_ev.source_vertical == "google_workspace"
    for cap in fin_ev.econz_capabilities:
        assert cap.source_doc_id == "FIN-001"
    for cap in gw_ev.econz_capabilities:
        assert cap.source_doc_id == "GW-002"


# ── 3. Test Technical Mechanisms ──────────────────────────────────────────────

def test_technical_mechanisms_extraction():
    """Verify architectural and technical mechanisms are captured accurately."""
    chunks = [
        {
            "doc_id": "CLD-003",
            "filename": "03_cloud_modernization.pdf",
            "industry": "cloud",
            "text": (
                "Solution: Containerized microservices architecture with RAG pipeline and Vector search. "
                "Integrates Webhook integration, API Gateway, and OAuth & Access Governance for multi-cloud deployment."
            ),
        }
    ]
    evidences = extract_evidence_heuristic(chunks)
    assert len(evidences) == 1
    mechanisms = evidences[0].technical_mechanisms
    assert any("RAG" in m or "Vector" in m or "Webhook" in m or "API" in m for m in mechanisms)


# ── 4. Test Business Problems ─────────────────────────────────────────────────

def test_business_problems_extraction():
    """Verify business pain points are extracted without inferring unmentioned problems."""
    chunks = [
        {
            "doc_id": "AI-004",
            "filename": "04_ai_rfp.pdf",
            "industry": "ai_genai",
            "text": "Problem: Sales engineers spend 20+ hours manually responding to complex enterprise RFPs.",
        }
    ]
    evidences = extract_evidence_heuristic(chunks)
    assert len(evidences) == 1
    problems = evidences[0].business_problems
    assert len(problems) > 0
    assert any("20+ hours" in p or "rfp" in p.lower() for p in problems)


# ── 5. Test Outcomes and Proof Points ─────────────────────────────────────────

def test_outcomes_and_proof_points():
    """Verify explicit empirical metrics and qualitative outcomes are captured."""
    chunks = [
        {
            "doc_id": "FIN-005",
            "filename": "05_fintech_aml.pdf",
            "industry": "fintech",
            "text": "Result: Achieved 99.4% accuracy in transaction screening and reduced review time by 65%.",
        }
    ]
    evidences = extract_evidence_heuristic(chunks)
    assert len(evidences) == 1
    proof_points = evidences[0].proof_points
    assert len(proof_points) > 0
    assert any("99.4%" in pp or "65%" in pp for pp in proof_points)


# ── 6. Test Missing Metadata Handling ─────────────────────────────────────────

def test_missing_metadata_graceful_fallback():
    """Verify chunk with minimal/missing metadata does not crash."""
    chunks = [
        {
            "doc_id": "GEN-999",
            "text": "Solution: Automated document parsing engine.",
        }
    ]
    evidences = extract_evidence_heuristic(chunks)
    assert len(evidences) == 1
    assert evidences[0].doc_id == "GEN-999"
    assert evidences[0].source_vertical == "general"


# ── 7. Test Source Traceability ───────────────────────────────────────────────

def test_source_traceability():
    """Verify every extracted capability maintains strict traceability to its doc_id."""
    chunks = [
        {"doc_id": "DOC-A", "text": "Capability: Automated data ingestion pipeline."},
        {"doc_id": "DOC-B", "text": "Capability: Real-time anomaly detection engine."},
    ]
    evidences = extract_evidence_heuristic(chunks)
    for ev in evidences:
        for cap in ev.econz_capabilities:
            assert cap.source_doc_id == ev.doc_id


# ── 8. Test No Fabricated Capabilities ────────────────────────────────────────

def test_no_fabricated_capabilities():
    """Verify that absent capabilities are not fabricated into the evidence list."""
    chunks = [
        {
            "doc_id": "FIN-001",
            "text": "Problem: Compliance delays. Capability: Real-time fraud detection engine.",
        }
    ]
    evidences = extract_evidence_heuristic(chunks)
    all_cap_names = " ".join([c.name.lower() for c in evidences[0].econz_capabilities])
    # Unmentioned capabilities must not appear
    assert "blockchain" not in all_cap_names
    assert "autonomous drone navigation" not in all_cap_names


# ── 9. Test No Fabricated Metrics ─────────────────────────────────────────────

def test_no_fabricated_metrics():
    """Verify proof points are empty when no explicit numbers/stats exist in text."""
    chunks = [
        {
            "doc_id": "DOC-NOMP",
            "text": "The platform provides flexible access control and improves operational oversight.",
        }
    ]
    evidences = extract_evidence_heuristic(chunks)
    assert len(evidences[0].proof_points) == 0


# ── 10. Test No Accidental Ideation in Public API ─────────────────────────────

def test_analyze_evidence_public_api():
    """Verify analyze_evidence returns structured SourceEvidence without creative extrapolation."""
    chunks = [
        {
            "doc_id": "FIN-001",
            "filename": "fintech_fraud.pdf",
            "industry": "fintech",
            "text": "Problem: Alert fatigue in banking. Capability: Sub-100ms streaming transaction anomaly scoring.",
        }
    ]
    ret_res = RetrievalResult(query="fraud detection", chunks=chunks, context="")
    evidences = analyze_evidence(ret_res, use_llm=False)
    assert isinstance(evidences, list)
    assert len(evidences) == 1
    assert isinstance(evidences[0], SourceEvidence)
    assert evidences[0].doc_id == "FIN-001"
    assert len(evidences[0].econz_capabilities) > 0


if __name__ == "__main__":
    test_single_document_explicit_capabilities()
    test_multiple_documents_aggregation()
    test_technical_mechanisms_extraction()
    test_business_problems_extraction()
    test_outcomes_and_proof_points()
    test_missing_metadata_graceful_fallback()
    test_source_traceability()
    test_no_fabricated_capabilities()
    test_no_fabricated_metrics()
    test_analyze_evidence_public_api()
    print("All unit tests in test_evidence_analyzer.py PASSED!")
