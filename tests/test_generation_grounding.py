"""
tests/test_generation_grounding.py

Tests verifying the Grounded RAG Pitch Engine philosophy:
- RAG = Evidence & Capabilities (Strict Invariant)
- LLM = Domain Reasoning, Industry Context & Solution Ideation (Permissive / Creative)

Validates:
1. Prohibition of fake capabilities, fake clients, fake metrics, fake ROI, and fake certifications in prompts.
2. Authorization of new business applications, workflows, and cross-capability synthesis.
3. Schema validation for SynthesisOutput and GenerationOutput.
4. Intent routing and flag extraction for synthesis, consult, and deliverable requests.
"""

import os
import sys
from pathlib import Path

import pytest

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generation.prompt_builder import (
    _GROUNDING_RULES,
    SYSTEM_PROMPT_SUMMARY_ONLY,
    SYSTEM_PROMPT_WITH_EMAIL,
    SYSTEM_PROMPT_CONSULT,
    SYSTEM_PROMPT_SYNTHESIS,
    SYSTEM_PROMPT_TOPIC_INFORMED,
    build_prompt,
)
from src.generation.generator import (
    SummaryCard,
    EmailCard,
    FlaggedClaim,
    SourceBuildingBlock,
    SynthesisOutput,
    GenerationOutput,
)
from src.generation.classifier import (
    classify_intent_full,
    extract_client_info,
)
from src.retrieval.retriever import RetrievalResult


# ── 1. Test Prompt Grounding & Ideation Contracts ─────────────────────────────

def test_grounding_rules_prohibitions_and_permissions():
    """Verify that _GROUNDING_RULES enforces strict prohibitions and allows creative ideation."""
    rules = _GROUNDING_RULES.lower()

    # Strict prohibitions
    assert "fake econz capabilities" in rules or "fake capabilities" in rules
    assert "fake case studies" in rules
    assert "fake customers" in rules
    assert "fake roi" in rules or "fake metrics" in rules
    assert "fake certifications" in rules

    # Permitted ideation & domain reasoning
    assert "new business applications" in rules or "workflows" in rules
    assert "combine" in rules
    assert "domain reasoning" in rules


def test_system_prompts_contract():
    """Verify system prompts explicitly embody the dual-tier philosophy."""
    assert "RAG = Evidence & Capabilities" in SYSTEM_PROMPT_CONSULT
    assert "LLM = Domain Reasoning & Ideation" in SYSTEM_PROMPT_CONSULT

    assert "RAG = EVIDENCE & CAPABILITIES" in SYSTEM_PROMPT_SYNTHESIS
    assert "LLM = REASONING & NOVEL IDEATION" in SYSTEM_PROMPT_SYNTHESIS

    assert "Econz technical capabilities" in SYSTEM_PROMPT_SUMMARY_ONLY
    assert "domain reasoning" in SYSTEM_PROMPT_SUMMARY_ONLY


def test_build_prompt_synthesis_task():
    """Verify build_prompt creates a valid synthesis prompt with building block rules."""
    dummy_chunks = [
        {
            "doc_id": "FIN-001",
            "filename": "fintech_fraud.pdf",
            "industry": "fintech",
            "doc_type": "use_case",
            "text": "Real-time streaming transaction anomaly detection engine.",
            "rerank_score": 0.88,
        },
        {
            "doc_id": "GW-002",
            "filename": "workspace_alerts.pdf",
            "industry": "google_workspace",
            "doc_type": "use_case",
            "text": "Automated security posture notification and access governance in Google Workspace.",
            "rerank_score": 0.82,
        },
    ]
    retrieval_res = RetrievalResult(query="synthesize fraud alerts", chunks=dummy_chunks, context="")
    
    sys_prompt, user_prompt = build_prompt(
        user_request="synthesize a new real-time fraud alert bot for workspace",
        retrieval_result=retrieval_res,
        output_type="synthesis",
        intent_type="SYNTHESIS",
    )
    
    assert sys_prompt == SYSTEM_PROMPT_SYNTHESIS
    assert "[FIN-001]" in user_prompt
    assert "[GW-002]" in user_prompt
    assert "source_building_blocks" in user_prompt
    assert "PROHIBITION" in user_prompt


# ── 2. Test Generator Output Schemas ──────────────────────────────────────────

def test_synthesis_output_schema():
    """Verify SynthesisOutput model parses valid building blocks and optional cards."""
    data = {
        "idea_title": "Autonomous Stream Fraud Guardian for Google Workspace",
        "rationale": "Combines sub-100ms stream scoring with automated Workspace access alerts.",
        "new_use_case_description": "An autonomous agent that monitors financial streams and notifies ops in Workspace.",
        "source_building_blocks": [
            {"doc_id": "FIN-001", "fact_used": "Real-time transaction stream scoring engine"},
            {"doc_id": "GW-002", "fact_used": "Workspace webhook notification & access governance"},
        ],
        "flagged_extrapolations": [],
        "overall_status": "grounded_synthesis",
        "one_slide_summary": {
            "title": "Autonomous Stream Fraud Guardian",
            "body": "Problem: Latency in fraud alerts. Solution: Real-time scoring [FIN-001]. Why different: Sub-100ms [FIN-001]. Proof point: Proven architecture [FIN-001].",
            "citation": "FIN-001",
            "verified": True,
        },
        "email_draft": None,
    }
    validated = SynthesisOutput(**data)
    assert validated.idea_title == "Autonomous Stream Fraud Guardian for Google Workspace"
    assert len(validated.source_building_blocks) == 2
    assert validated.one_slide_summary is not None
    assert validated.one_slide_summary.citation == "FIN-001"
    assert validated.overall_status == "grounded_synthesis"


def test_generation_output_schema():
    """Verify GenerationOutput model handles structured verified pitch cards."""
    data = {
        "matched_source_label": "Matched FIN-001 · Fintech Fraud Detection",
        "one_slide_summary": {
            "title": "Real-Time Transaction Protection",
            "body": "Problem: Legacy fraud systems. Solution: Stream scoring [FIN-001]. Why different: Sub-100ms latency [FIN-001]. Proof point: Tier-1 bank deployment [FIN-001].",
            "citation": "FIN-001",
            "verified": True,
        },
        "email_draft": None,
        "overall_status": "verified",
        "flagged_claims": [],
    }
    validated = GenerationOutput(**data)
    assert validated.overall_status == "verified"
    assert validated.one_slide_summary.verified is True
    assert len(validated.flagged_claims) == 0


# ── 3. Test Intent Classification & Entity Extraction ─────────────────────────

# One of its queries is not matched by the rules and goes to the real model (found when real model calls became an error).
@pytest.mark.allow_real_model
@pytest.mark.skipif(not os.environ.get("GEMINI_API_KEY"), reason="reaches the real model: GEMINI_API_KEY not set")
def test_classifier_synthesis_intent():
    """Verify synthesis queries route to SYNTHESIS intent."""
    queries = [
        "synthesize a new use case combining cloud migration and genai",
        "brainstorm creative ideas for logistics using our streaming AI",
        "what new use cases can we build by combining our fintech and workspace capabilities",
        "ideate a novel application for insurance claim processing",
    ]
    for q in queries:
        res = classify_intent_full(q)
        assert res.intent_type == "SYNTHESIS", f"Failed for query: {q}"
        assert res.output_type == "synthesis"


def test_classifier_consult_intent():
    """Verify consultative queries route to CONSULT intent."""
    queries = [
        "what is a good angle to pitch our fraud detection to a retail bank",
        "how should we position our cloud modernization capabilities for a hospital",
        "tell me about our experience with kubernetes and finops",
    ]
    for q in queries:
        res = classify_intent_full(q)
        assert res.intent_type == "CONSULT", f"Failed for query: {q}"
        assert res.output_type == "chat"


def test_classifier_generate_with_entities():
    """Verify generate queries extract deliverable flags and client context."""
    q = "draft a cold email / client: Vaibhav / company: PayPal — global payments provider / to pitch real-time fraud detection"
    res = classify_intent_full(q)
    assert res.intent_type == "GENERATE"
    assert res.output_type == "email"
    assert res.include_email is True
    assert res.client_info is not None
    assert res.client_info.client_name == "Vaibhav"
    assert res.client_info.company_name == "PayPal"
    assert res.client_info.company_description == "global payments provider"


if __name__ == "__main__":
    test_grounding_rules_prohibitions_and_permissions()
    test_system_prompts_contract()
    test_build_prompt_synthesis_task()
    test_synthesis_output_schema()
    test_generation_output_schema()
    test_classifier_synthesis_intent()
    test_classifier_consult_intent()
    test_classifier_generate_with_entities()
    print("All unit tests in test_generation_grounding.py PASSED!")
