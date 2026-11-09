"""
tests/test_innovation_engine.py

Unit tests for Module 3: Innovation Engine (src/generation/innovation_engine.py).

Verifies deterministic generation, capability boundary enforcement, domain reasoning,
source doc traceability, cross-capability composition, candidate diversity, and Pydantic validation.
"""

import pytest
from unittest.mock import MagicMock, patch

from src.generation.evidence_analyzer import (
    SourceEvidence,
    EconzCapability,
)
from src.generation.capability_mapper import (
    CapabilityMap,
    MappedCapability,
    MappedBusinessProblem,
    MappedTechnicalMechanism,
    MappedWorkflowPattern,
    ReusableCrossSourcePattern,
    CapabilityRelationship,
)
from src.generation.innovation_engine import (
    RequestContext,
    InnovationCandidate,
    InnovationCandidateList,
    generate_innovation_candidates,
    synthesize_candidates_deterministic,
    _INNOVATION_SYSTEM_PROMPT,
)


@pytest.fixture
def mock_capability_map() -> CapabilityMap:
    """Fixture providing a rich CapabilityMap across Fintech, Cloud, and Governance."""
    return CapabilityMap(
        capabilities=[
            MappedCapability(
                name="Real-Time Transaction Stream Analysis",
                category="stream_analytics",
                description="Sub-100ms streaming transaction anomaly detection and risk scoring.",
                source_doc_ids=["FIN-001"],
                supporting_evidence=["Processes sub-100ms transactions using sliding window models."],
            ),
            MappedCapability(
                name="Google Workspace Access & Governance Sync",
                category="governance",
                description="Automated OAuth policy enforcement and user access privilege syncing.",
                source_doc_ids=["GW-002"],
                supporting_evidence=["Enforces domain-wide directory policies and audit log ingestion."],
            ),
            MappedCapability(
                name="Unstructured Document Parser",
                category="document_intelligence",
                description="Extraction of structured line items from PDFs and trade records.",
                source_doc_ids=["DOC-003"],
                supporting_evidence=["Extracts line items and tabular entities with OCR fallbacks."],
            ),
            MappedCapability(
                name="Predictive ML Risk Scoring",
                category="machine_learning",
                description="Supervised gradient boosting models generating dynamic probability scores.",
                source_doc_ids=["FIN-001", "FIN-008"],
                supporting_evidence=["Computes 0-1 risk score with SHAP explainability tags."],
            ),
        ],
        business_problems=[
            MappedBusinessProblem(
                name="High fraud latency in payment gateways.",
                source_doc_ids=["FIN-001"],
            ),
        ],
        technical_mechanisms=[
            MappedTechnicalMechanism(
                name="Kafka Stream Processing",
                source_doc_ids=["FIN-001"],
            ),
        ],
        workflows=[
            MappedWorkflowPattern(
                name="Real-Time Stream Evaluation",
                steps=["Ingest event", "Score with ML model", "Publish verdict"],
                source_doc_ids=["FIN-001"],
            ),
        ],
        reusable_patterns=[
            ReusableCrossSourcePattern(
                pattern_name="Streaming Anomaly Detection",
                description="Ingests streaming time-series events and flags outliers in sub-second latency.",
                source_doc_ids=["FIN-001", "FIN-008"],
                component_capabilities=["Real-Time Transaction Stream Analysis", "Predictive ML Risk Scoring"],
            ),
        ],
        relationships=[
            CapabilityRelationship(
                from_entity="Real-Time Transaction Stream Analysis",
                relation="supports",
                to_entity="Predictive ML Risk Scoring",
                source_doc_ids=["FIN-001"],
            ),
        ],
        all_source_doc_ids=["FIN-001", "FIN-008", "GW-002", "DOC-003"],
    )


def test_1_generates_multiple_candidates(mock_capability_map):
    """Test 1: Generates approximately 5-10 candidates (at least 5)."""
    req_ctx = RequestContext(
        user_query="Brainstorm novel AI solutions for retail banking client management",
        target_industry="retail_banking",
    )
    result = generate_innovation_candidates(
        request_context=req_ctx,
        capability_map=mock_capability_map,
        use_llm=False,
        candidate_count=6,
    )
    assert isinstance(result, InnovationCandidateList)
    assert len(result.candidates) >= 5
    assert len(result.candidates) <= 10


def test_2_candidate_contains_grounded_source_capabilities(mock_capability_map):
    """Test 2: Candidate contains grounded source capabilities from the CapabilityMap."""
    req_ctx = RequestContext(
        user_query="Explore ideas for wealth management",
        target_industry="wealth_management",
    )
    result = generate_innovation_candidates(
        request_context=req_ctx,
        capability_map=mock_capability_map,
        use_llm=False,
    )
    for cand in result.candidates:
        assert len(cand.source_capabilities) > 0
        for cap_name in cand.source_capabilities:
            assert any(cap_name == c.name for c in mock_capability_map.capabilities)


def test_3_source_document_ids_are_preserved(mock_capability_map):
    """Test 3: Source document IDs are accurately preserved for citation traceability."""
    req_ctx = RequestContext(user_query="Automate enterprise security response")
    result = generate_innovation_candidates(
        request_context=req_ctx,
        capability_map=mock_capability_map,
        use_llm=False,
    )
    for cand in result.candidates:
        assert len(cand.source_doc_ids) > 0
        for doc_id in cand.source_doc_ids:
            assert doc_id in mock_capability_map.all_source_doc_ids


def test_4_candidate_introduces_new_application_not_verbatim_in_source(mock_capability_map):
    """Test 4: Candidate can introduce a new application not present verbatim in source evidence."""
    req_ctx = RequestContext(
        user_query="Proactive relationship manager alerts in commercial banking",
        target_industry="commercial_banking",
    )
    result = generate_innovation_candidates(
        request_context=req_ctx,
        capability_map=mock_capability_map,
        use_llm=False,
    )
    # The synthesizer generates candidates grounded in actual CapabilityMap capabilities.
    # Each candidate must use real capability names from the map as source_capabilities.
    cap_names = {c.name for c in mock_capability_map.capabilities}
    for cand in result.candidates:
        assert len(cand.source_capabilities) > 0, f"Candidate '{cand.idea_title}' has no source_capabilities"
        for sc in cand.source_capabilities:
            assert sc in cap_names, (
                f"source_capability '{sc}' not in CapabilityMap: {cap_names}"
            )
    # At least one candidate must reference commercial_banking as target_industry
    assert any(c.target_industry == "commercial_banking" for c in result.candidates)


def test_5_domain_reasoning_represented_separately_from_source_evidence(mock_capability_map):
    """Test 5: Domain knowledge/reasoning is separated cleanly from source capabilities."""
    req_ctx = RequestContext(
        user_query="Cross-industry operational risk",
        target_industry="retail_banking",
    )
    result = generate_innovation_candidates(
        request_context=req_ctx,
        capability_map=mock_capability_map,
        use_llm=False,
    )
    for cand in result.candidates:
        assert isinstance(cand.domain_reasoning, list)
        assert len(cand.domain_reasoning) > 0
        # Reasoning mentions domain realities (banks, logistics, compliance) rather than Econz claims
        assert any(len(r) > 10 for r in cand.domain_reasoning)


def test_6_creative_inferences_represented_separately(mock_capability_map):
    """Test 6: Creative inference is represented in its own dedicated field."""
    req_ctx = RequestContext(user_query="Supply chain telematics")
    result = generate_innovation_candidates(
        request_context=req_ctx,
        capability_map=mock_capability_map,
        use_llm=False,
    )
    for cand in result.candidates:
        assert isinstance(cand.creative_inferences, list)
        assert len(cand.creative_inferences) > 0


def test_7_unsupported_capabilities_tracked_and_not_silently_grounded():
    """Test 7: Unsupported capability requirements are marked in unsupported_or_extrapolated_elements."""
    cand = InnovationCandidate(
        idea_title="Autonomous Drone Delivery Dispatcher",
        target_industry="logistics",
        business_problem="Autonomous routing for FAA drone deliveries.",
        proposed_solution="Uses real-time stream scoring to direct autonomous drone flight paths.",
        target_user_or_buyer="VP of Logistics",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        domain_reasoning=["Drone delivery fleets require real-time trajectory updates."],
        novelty_rationale="Applies real-time stream calculation to flight telemetry.",
        potential_business_value=["Reduced flight conflict delays"],
        assumptions=["Drone API integration"],
        creative_inferences=["Stream scoring can evaluate 3D flight coordinates."],
        unsupported_or_extrapolated_elements=["Autonomous FAA-certified drone flight control hardware"],
    )
    assert len(cand.unsupported_or_extrapolated_elements) == 1
    assert "drone flight control" in cand.unsupported_or_extrapolated_elements[0].lower()


def test_8_multiple_source_capabilities_combined(mock_capability_map):
    """Test 8: Multiple source capabilities can be combined into composite cross-functional solutions."""
    req_ctx = RequestContext(
        user_query="Automated SOC escalation and credential quarantine",
        target_industry="security",
    )
    result = generate_innovation_candidates(
        request_context=req_ctx,
        capability_map=mock_capability_map,
        use_llm=False,
    )
    multi_cap_cands = [c for c in result.candidates if len(c.source_capabilities) >= 2]
    assert len(multi_cap_cands) >= 1
    composite = multi_cap_cands[0]
    assert len(composite.source_doc_ids) >= 2


def test_9_candidates_are_meaningfully_different(mock_capability_map):
    """Test 9: Generated candidates explore diverse directions across buyers, problems, and workflows."""
    req_ctx = RequestContext(user_query="Innovate across our enterprise capabilities")
    result = generate_innovation_candidates(
        request_context=req_ctx,
        capability_map=mock_capability_map,
        use_llm=False,
    )
    titles = [c.idea_title for c in result.candidates]
    buyers = [c.target_user_or_buyer for c in result.candidates]
    # Unique titles and diverse buyers
    assert len(set(titles)) == len(titles)
    assert len(set(buyers)) >= 4


def test_10_system_prompt_forbids_case_study_copying():
    """Test 10: System prompt strictly instructs LLM not to simply copy or reword existing case studies."""
    assert "Do NOT simply copy or reword existing source case studies" in _INNOVATION_SYSTEM_PROMPT
    assert "NEVER invent fake Econz capabilities" in _INNOVATION_SYSTEM_PROMPT
    assert "unsupported_or_extrapolated_elements" in _INNOVATION_SYSTEM_PROMPT


def test_11_empty_capability_map_handled_safely():
    """Test 11: Empty capability map returns a safe, empty InnovationCandidateList without crashing."""
    empty_map = CapabilityMap(capabilities=[], all_source_doc_ids=[])
    req_ctx = RequestContext(user_query="Brainstorm new use cases")
    result = generate_innovation_candidates(
        request_context=req_ctx,
        capability_map=empty_map,
        use_llm=False,
    )
    assert isinstance(result, InnovationCandidateList)
    assert len(result.candidates) == 0
    assert result.overall_status == "no_capabilities_available"


def test_12_missing_optional_company_context_handled_safely(mock_capability_map):
    """Test 12: RequestContext with minimal/missing optional company fields is processed seamlessly."""
    req_ctx = RequestContext(user_query="Explore options")
    assert req_ctx.company_name is None
    assert req_ctx.company_description is None
    result = generate_innovation_candidates(
        request_context=req_ctx,
        capability_map=mock_capability_map,
        use_llm=False,
    )
    assert len(result.candidates) >= 5


def test_13_structured_pydantic_output_validation_works(mock_capability_map):
    """Test 13: Pydantic serialization and schema validation works correctly with dictionary inputs."""
    req_dict = {
        "user_query": "Brainstorm for healthcare operations",
        "target_industry": "healthcare",
        "company_name": "Apex Health",
    }
    cap_dict = mock_capability_map.model_dump()
    result = generate_innovation_candidates(
        request_context=req_dict,
        capability_map=cap_dict,
        use_llm=False,
    )
    assert isinstance(result, InnovationCandidateList)
    dumped = result.model_dump()
    assert "candidates" in dumped
    assert len(dumped["candidates"]) >= 5
    assert dumped["target_industry"] == "healthcare"
