"""
tests/test_grounding_validator.py

Unit tests for Module 5: Grounding Validator (src/generation/grounding_validator.py).

Verifies validation of SOURCE FACTS, DOMAIN KNOWLEDGE, CREATIVE INFERENCES, PROPOSED IDEAS,
and detection of UNSUPPORTED CLAIMS (unverified capabilities, fake metrics, fake customers,
fake certifications, and citation mismatches).
"""

import pytest
from unittest.mock import patch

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
)
from src.generation.innovation_engine import InnovationCandidate
from src.generation.grounding_validator import (
    GroundingValidationResult,
    BatchGroundingValidation,
    GroundedCapabilityClaim,
    CitationMismatch,
    validate_candidate_grounding,
    validate_candidates_grounding,
    validate_candidate_grounding_deterministic,
    _VALIDATOR_SYSTEM_PROMPT,
)


@pytest.fixture
def sample_evidence() -> list[SourceEvidence]:
    return [
        SourceEvidence(
            doc_id="FIN-001",
            filename="Fintech_Fraud_Case_Study.pdf",
            source_vertical="Fintech",
            business_problems=["High transaction fraud latency in payment processing"],
            econz_capabilities=[
                EconzCapability(
                    name="Real-Time Transaction Stream Analysis",
                    evidence="Evaluates payment events sub-100ms for fraud prevention.",
                    source_doc_id="FIN-001",
                ),
                EconzCapability(
                    name="Predictive ML Risk Scoring",
                    evidence="Generates 0-1 risk probability scores with gradient boosting.",
                    source_doc_id="FIN-001",
                ),
            ],
            technical_mechanisms=["Streaming ML inference", "Kafka integration"],
            workflows=["Ingest payment -> Score risk -> Block fraudulent transaction"],
            outcomes=["Reduced fraud losses by 42%"],
            proof_points=["sub-100ms latency", "reduced fraud losses by 42%"],
        ),
        SourceEvidence(
            doc_id="GW-002",
            filename="Workspace_Security_Governance.pdf",
            source_vertical="Cloud",
            business_problems=["Delayed deprovisioning of compromised user credentials"],
            econz_capabilities=[
                EconzCapability(
                    name="Workspace Policy & Access Sync",
                    evidence="Automated OAuth permission management across directory.",
                    source_doc_id="GW-002",
                )
            ],
            technical_mechanisms=["Google Admin SDK", "OAuth token revocation"],
            workflows=["Detect privilege escalation -> Revoke active session"],
            outcomes=["Automated compliance reporting"],
        ),
    ]


@pytest.fixture
def sample_capability_map() -> CapabilityMap:
    return CapabilityMap(
        capabilities=[
            MappedCapability(
                name="Real-Time Transaction Stream Analysis",
                category="stream_analytics",
                description="Sub-100ms streaming transaction anomaly detection.",
                source_doc_ids=["FIN-001"],
                supporting_evidence=["Evaluates payment events sub-100ms."],
            ),
            MappedCapability(
                name="Predictive ML Risk Scoring",
                category="machine_learning",
                description="Supervised gradient boosting models generating dynamic probability scores.",
                source_doc_ids=["FIN-001"],
                supporting_evidence=["Generates 0-1 risk probability scores."],
            ),
            MappedCapability(
                name="Workspace Policy & Access Sync",
                category="governance",
                description="Automated OAuth permission management.",
                source_doc_ids=["GW-002"],
                supporting_evidence=["Automated OAuth permission management."],
            ),
        ],
        business_problems=[
            MappedBusinessProblem(
                name="High transaction fraud latency in payment processing",
                source_doc_ids=["FIN-001"],
            ),
            MappedBusinessProblem(
                name="Delayed deprovisioning of compromised user credentials",
                source_doc_ids=["GW-002"],
            ),
        ],
        technical_mechanisms=[
            MappedTechnicalMechanism(name="Streaming ML inference", source_doc_ids=["FIN-001"]),
            MappedTechnicalMechanism(name="Google Admin SDK", source_doc_ids=["GW-002"]),
        ],
        workflows=[
            MappedWorkflowPattern(
                name="Real-Time Fraud Blocking",
                steps=["Ingest payment", "Score risk", "Block fraudulent transaction"],
                source_doc_ids=["FIN-001"],
            )
        ],
        proof_points=["sub-100ms latency", "reduced fraud losses by 42%"],
        all_source_doc_ids=["FIN-001", "GW-002"],
    )


def test_1_fully_grounded_candidate_has_high_score_and_safe_to_generate(sample_evidence, sample_capability_map):
    """Test 1: A candidate adhering strictly to grounded capabilities receives a high score and safe_to_generate=True."""
    cand = InnovationCandidate(
        idea_title="Customer Financial Velocity Intelligence",
        target_industry="retail_banking",
        business_problem="Relationship managers need real-time signals of changing corporate liquidity velocity.",
        proposed_solution="Applies real-time transaction stream analysis to client accounts to surface behavioral trends.",
        target_user_or_buyer="Head of Relationship Management",
        source_capabilities=["Real-Time Transaction Stream Analysis", "Predictive ML Risk Scoring"],
        source_doc_ids=["FIN-001"],
        domain_reasoning=["Commercial banks process daily transaction volume.", "Velocity changes signify growth or distress."],
        novelty_rationale="Extends stream scoring to proactive relationship management.",
        creative_inferences=["Transaction scoring algorithms can be calibrated for liquidity velocity."],
    )
    res = validate_candidate_grounding(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert isinstance(res, GroundingValidationResult)
    assert res.safe_to_generate is True
    assert res.grounding_score >= 0.90
    assert len(res.grounded_capabilities) == 2
    assert len(res.unsupported_econz_claims) == 0
    assert len(res.citation_mismatches) == 0


def test_2_novel_idea_using_grounded_capabilities_is_valid(sample_evidence, sample_capability_map):
    """Test 2: A novel use-case concept that does not exist in RAG is valid if its capabilities are grounded."""
    cand = InnovationCandidate(
        idea_title="Proactive Corporate Cashflow Distress Sentinel",
        target_industry="commercial_lending",
        business_problem="Loan officers identify credit distress only after payments are missed.",
        proposed_solution="Monitors borrower account streams to flag sudden drops in operating receivables.",
        target_user_or_buyer="VP of Commercial Credit Risk",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        domain_reasoning=["Lending portfolios require pre-default behavioral signals."],
        novelty_rationale="Novel credit monitoring workflow.",
        creative_inferences=["Stream scoring provides leading indicators of borrower cashflow distress."],
    )
    res = validate_candidate_grounding(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert res.safe_to_generate is True
    assert res.overall_status == "grounded_innovation"


def test_3_creative_inferences_clearly_separated_from_source_facts(sample_evidence, sample_capability_map):
    """Test 3: Creative inference is categorized in creative_inferences, not conflated with source facts."""
    cand = InnovationCandidate(
        idea_title="Automated SOC Quarantine Agent",
        target_industry="security",
        business_problem="Delayed credential restriction during account takeover.",
        proposed_solution="Cross-connects transaction anomaly scoring with automated directory session revocation.",
        target_user_or_buyer="CISO",
        source_capabilities=["Real-Time Transaction Stream Analysis", "Workspace Policy & Access Sync"],
        source_doc_ids=["FIN-001", "GW-002"],
        domain_reasoning=["Account compromise requires immediate credential revocation."],
        novelty_rationale="Fuses transaction anomaly scoring with directory access control.",
        creative_inferences=["Directory access policy can be triggered dynamically from live transaction risk scores."],
    )
    res = validate_candidate_grounding(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert len(res.creative_inferences) == 1
    assert "Directory access policy" in res.creative_inferences[0]
    assert len(res.grounded_capabilities) == 2


def test_4_generic_industry_knowledge_categorized_as_domain_knowledge(sample_evidence, sample_capability_map):
    """Test 4: General industry realities are stored in domain_knowledge and not cited as Econz doc evidence."""
    cand = InnovationCandidate(
        idea_title="Relationship Advisory Assistant",
        target_industry="banking",
        business_problem="Relationship managers need timely client insights.",
        proposed_solution="Evaluates transaction velocity for client advisory.",
        target_user_or_buyer="Relationship Manager",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        domain_reasoning=[
            "Commercial banks have large relationship management divisions.",
            "Corporate treasurers manage payroll cycles bi-weekly.",
        ],
        novelty_rationale="Advisory intelligence.",
    )
    res = validate_candidate_grounding(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert len(res.domain_knowledge) == 2
    assert "Commercial banks have large relationship management divisions." in res.domain_knowledge


def test_5_unsupported_econz_capability_is_detected_and_penalized(sample_evidence, sample_capability_map):
    """Test 5: Claiming an unsupported Econz capability is flagged in unsupported_econz_claims and lowers score."""
    cand = InnovationCandidate(
        idea_title="Autonomous Loan Underwriting Engine",
        target_industry="lending",
        business_problem="Manual underwriting takes days.",
        proposed_solution="Uses Econz's autonomous underwriting engine to approve loans instantly.",
        target_user_or_buyer="Head of Lending",
        source_capabilities=["Autonomous Credit Decision Underwriting Engine"],  # NOT in capability map
        source_doc_ids=["FIN-001"],
        novelty_rationale="Automated underwriting.",
    )
    res = validate_candidate_grounding(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert len(res.unsupported_econz_claims) > 0
    assert "Autonomous Credit Decision Underwriting Engine" in res.unsupported_econz_claims[0]
    assert res.safe_to_generate is False
    assert res.grounding_score < 0.65


def test_6_unsupported_metric_is_detected(sample_evidence, sample_capability_map):
    """Test 6: Unsupported metric claims (fake ROI/percentages) are flagged in unsupported_metrics."""
    cand = InnovationCandidate(
        idea_title="Client Behavior Intelligence",
        target_industry="banking",
        business_problem="Client churn is high.",
        proposed_solution="Reduces customer churn by 85% boost in retention.",  # Fake 85% metric
        target_user_or_buyer="Head of Retention",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        potential_business_value=["85% boost in client retention rate"],
        novelty_rationale="Retention intelligence.",
    )
    res = validate_candidate_grounding(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert len(res.unsupported_metrics) > 0
    assert res.safe_to_generate is False


def test_7_unsupported_customer_deployment_claim_is_detected(sample_evidence, sample_capability_map):
    """Test 7: Unsupported customer/deployment claims are flagged in unsupported_deployments."""
    cand = InnovationCandidate(
        idea_title="Global Banking Sentinel",
        target_industry="banking",
        business_problem="Fraud monitoring.",
        proposed_solution="Deployed at JPMorgan and proven in enterprise production across 10 top banks.",  # Fake deployment claim
        target_user_or_buyer="VP of Fraud",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Banking deployment.",
    )
    res = validate_candidate_grounding(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert len(res.unsupported_deployments) > 0
    assert res.safe_to_generate is False


def test_8_unsupported_certification_is_detected(sample_evidence, sample_capability_map):
    """Test 8: Unverified certifications (e.g. ISO, SOC2, HIPAA) are flagged in unsupported_certifications."""
    cand = InnovationCandidate(
        idea_title="HIPAA Compliant Healthcare Data Pipeline",
        target_industry="healthcare",
        business_problem="Compliance risks.",
        proposed_solution="Econz is ISO-27001 certified and HIPAA certified for medical claims.",
        target_user_or_buyer="Chief Compliance Officer",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Compliance claims.",
    )
    res = validate_candidate_grounding(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert len(res.unsupported_certifications) > 0
    assert res.safe_to_generate is False


def test_9_citation_doc_id_mismatch_detected(sample_evidence, sample_capability_map):
    """Test 9: Citing a doc_id that does not exist or does not substantiate the capability is flagged."""
    cand = InnovationCandidate(
        idea_title="Access Policy Syncer",
        target_industry="security",
        business_problem="Access provisioning latency.",
        proposed_solution="Syncs OAuth permissions across Google Workspace directory.",
        target_user_or_buyer="Security Lead",
        source_capabilities=["Workspace Policy & Access Sync"],
        source_doc_ids=["NONEXISTENT-999"],  # Invalid doc_id
        novelty_rationale="Access sync.",
    )
    res = validate_candidate_grounding(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert len(res.citation_mismatches) > 0
    assert "NONEXISTENT-999" in res.citation_mismatches[0].cited_doc_id


def test_10_missing_source_traceability_flagged(sample_evidence, sample_capability_map):
    """Test 10: Candidates with no source capabilities or citations receive lowered grounding scores."""
    cand = InnovationCandidate(
        idea_title="Generic Uncited AI Tool",
        target_industry="general",
        business_problem="Generic problem.",
        proposed_solution="Generic automated solution without citing any Econz capabilities.",
        target_user_or_buyer="Manager",
        source_capabilities=[],
        source_doc_ids=[],
        novelty_rationale="Uncited.",
    )
    res = validate_candidate_grounding(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert len(res.grounded_capabilities) == 0
    assert res.grounding_score <= 0.80


def test_11_candidate_absent_from_rag_does_not_automatically_fail(sample_evidence, sample_capability_map):
    """Test 11: An idea whose application title is completely new in RAG passes validation if grounded."""
    cand = InnovationCandidate(
        idea_title="Completely Novel Commercial Fleet Receivables Predictor",
        target_industry="fleet_logistics",
        business_problem="Fleet dispatchers experience customer payment defaults.",
        proposed_solution="Applies real-time transaction stream analysis to forecast client payment velocity.",
        target_user_or_buyer="Fleet Director",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        domain_reasoning=["Fleet carriers deal with extended 90-day freight invoice payment cycles."],
        novelty_rationale="Novel logistics application.",
        creative_inferences=["Transaction analysis primitives can evaluate freight invoice remittance cycles."],
    )
    res = validate_candidate_grounding(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert res.safe_to_generate is True
    assert res.grounding_score >= 0.85


def test_12_undocumented_capability_claimed_as_existing_fails(sample_evidence, sample_capability_map):
    """Test 12: Presenting an undocumented capability as an existing Econz deployment fails validation."""
    cand = InnovationCandidate(
        idea_title="Quantum Satellite Fraud Defense",
        target_industry="fintech",
        business_problem="Satellite communication hacking.",
        proposed_solution="Econz provides quantum satellite encryption hardware.",
        target_user_or_buyer="CISO",
        source_capabilities=["Quantum Satellite Encryption Hardware"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Satellite defense.",
    )
    res = validate_candidate_grounding(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert res.safe_to_generate is False
    assert len(res.unsupported_econz_claims) > 0


def test_13_batch_validation_validates_independently(sample_evidence, sample_capability_map):
    """Test 13: Multiple candidates are evaluated independently with accurate safe counts."""
    cands = [
        # Candidate 1: Grounded and safe
        InnovationCandidate(
            idea_title="Customer Financial Velocity Intelligence",
            target_industry="banking",
            business_problem="Client behavior visibility.",
            proposed_solution="Real-time transaction stream scoring.",
            target_user_or_buyer="Relationship Manager",
            source_capabilities=["Real-Time Transaction Stream Analysis"],
            source_doc_ids=["FIN-001"],
            novelty_rationale="Offensive customer tracking.",
        ),
        # Candidate 2: Ungrounded with fake customer claim
        InnovationCandidate(
            idea_title="Global Banking Sentinel",
            target_industry="banking",
            business_problem="Fraud.",
            proposed_solution="Deployed at JPMorgan across top banks.",
            target_user_or_buyer="VP of Fraud",
            source_capabilities=["Real-Time Transaction Stream Analysis"],
            source_doc_ids=["FIN-001"],
            novelty_rationale="Fake deployment.",
        ),
    ]
    batch_res = validate_candidates_grounding(cands, sample_evidence, sample_capability_map, use_llm=False)
    assert isinstance(batch_res, BatchGroundingValidation)
    assert batch_res.validated_count == 2
    assert batch_res.safe_count == 1
    assert batch_res.validations[0].safe_to_generate is True
    assert batch_res.validations[1].safe_to_generate is False


def test_14_empty_capability_map_handled_safely():
    """Test 14: Empty capability map does not crash the validator."""
    cand = InnovationCandidate(
        idea_title="Standalone Concept",
        target_industry="general",
        business_problem="Problem.",
        proposed_solution="Solution.",
        target_user_or_buyer="Buyer",
        novelty_rationale="Concept.",
    )
    res = validate_candidate_grounding(cand, evidence_list=[], capability_map=None, use_llm=False)
    assert isinstance(res, GroundingValidationResult)


def test_15_missing_optional_fields_handled_safely():
    """Test 15: Candidates with missing optional fields are processed gracefully."""
    cand_dict = {
        "idea_title": "Minimal Idea",
        "target_industry": "general",
        "business_problem": "Problem",
        "proposed_solution": "Solution",
        "target_user_or_buyer": "Buyer",
        "novelty_rationale": "Rationale",
    }
    res = validate_candidate_grounding(cand_dict, use_llm=False)
    assert isinstance(res, GroundingValidationResult)
    assert res.candidate_title == "Minimal Idea"


def test_16_fallback_on_llm_failure(sample_evidence, sample_capability_map):
    """Test 16: LLM runtime failures cleanly trigger deterministic fallback validation."""
    cand = InnovationCandidate(
        idea_title="Financial Velocity Intelligence",
        target_industry="banking",
        business_problem="Visibility.",
        proposed_solution="Stream scoring.",
        target_user_or_buyer="Relationship Manager",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Velocity intelligence.",
    )
    with patch("src.utils.gemini_client.get_gemini_client", side_effect=RuntimeError("API error")):
        res = validate_candidate_grounding(cand, sample_evidence, sample_capability_map, use_llm=True)
        assert isinstance(res, GroundingValidationResult)
        assert res.safe_to_generate is True


def test_17_grounding_score_bounded_between_zero_and_one(sample_evidence, sample_capability_map):
    """Test 17: Grounding score is strictly bounded in [0.0, 1.0]."""
    cand = InnovationCandidate(
        idea_title="Severely Ungrounded Idea",
        target_industry="banking",
        business_problem="Problem",
        proposed_solution="Deployed at 50 banks and reduced fraud losses by 99% with ISO-99999 certified quantum underwriting.",
        target_user_or_buyer="VP",
        source_capabilities=["Quantum Underwriting Engine"],
        source_doc_ids=["BAD-ID-1", "BAD-ID-2"],
        novelty_rationale="Massive unsupported claims.",
        unsupported_or_extrapolated_elements=["Quantum hardware", "Alien technology"],
    )
    res = validate_candidate_grounding(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert 0.0 <= res.grounding_score <= 1.0
    assert res.safe_to_generate is False


def test_18_system_prompt_confines_to_evaluator_role():
    """Test 18: System prompt explicitly instructs the LLM not to generate or modify ideas."""
    assert "You are strictly an evaluator" in _VALIDATOR_SYSTEM_PROMPT
    assert "Do NOT generate new ideas" in _VALIDATOR_SYSTEM_PROMPT
    assert "SOURCE FACTS" in _VALIDATOR_SYSTEM_PROMPT
    assert "DOMAIN KNOWLEDGE" in _VALIDATOR_SYSTEM_PROMPT
    assert "CREATIVE INFERENCE" in _VALIDATOR_SYSTEM_PROMPT
    assert "PROPOSED IDEA" in _VALIDATOR_SYSTEM_PROMPT
