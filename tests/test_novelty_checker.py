"""
tests/test_novelty_checker.py

Unit tests for Module 4: Novelty Checker (src/generation/novelty_checker.py).

Verifies the 5 novelty classifications (EXISTING, REPHRASED, ADAPTED, EXTENDED, NEW),
dimension comparison, score normalization, source traceability, and deterministic fallback.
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
)
from src.generation.innovation_engine import InnovationCandidate
from src.generation.novelty_checker import (
    NoveltyClassification,
    NoveltyResult,
    BatchNoveltyEvaluation,
    check_candidate_novelty,
    check_candidates_novelty,
    evaluate_candidate_novelty_deterministic,
    _NOVELTY_SYSTEM_PROMPT,
)


@pytest.fixture
def sample_evidence() -> list[SourceEvidence]:
    """Sample SourceEvidence from FIN-001 and GW-002."""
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
                )
            ],
            technical_mechanisms=["Streaming ML inference", "Kafka integration"],
            workflows=["Ingest payment -> Score risk -> Block fraudulent transaction"],
            outcomes=["Reduced fraud losses by 42%"],
            proof_points=["sub-100ms latency"],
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
def sample_capability_map(sample_evidence) -> CapabilityMap:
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
        all_source_doc_ids=["FIN-001", "GW-002"],
    )


def test_1_exact_existing_use_case_classified_as_existing(sample_evidence, sample_capability_map):
    """Test 1: Candidate matching the exact existing case study is classified as EXISTING."""
    cand = InnovationCandidate(
        idea_title="High transaction fraud latency in payment processing",
        target_industry="Fintech",
        business_problem="High transaction fraud latency in payment processing",
        proposed_solution="Uses real-time transaction stream analysis to block fraudulent payments in sub-100ms.",
        target_user_or_buyer="Head of Fraud & Risk Operations",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Standard fraud blocking pipeline.",
    )
    res = check_candidate_novelty(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert res.classification == NoveltyClassification.EXISTING
    assert res.novelty_score <= 0.25
    assert res.should_continue is False
    assert "FIN-001" in res.closest_source_doc_ids


def test_2_same_idea_with_different_wording_classified_as_rephrased(sample_evidence, sample_capability_map):
    """Test 2: Candidate that merely rewords an existing use case is classified as REPHRASED."""
    cand = InnovationCandidate(
        idea_title="Intelligent Real-Time Fraud Prevention Platform",
        target_industry="Fintech",
        business_problem="Mitigating payment transaction fraud latency for online merchants.",
        proposed_solution="Applies streaming risk scoring algorithms to detect and reject fraudulent checkout transactions.",
        target_user_or_buyer="Payment Risk Analyst",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Renamed fraud mitigation system.",
    )
    res = check_candidate_novelty(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert res.classification == NoveltyClassification.REPHRASED
    assert 0.20 <= res.novelty_score <= 0.45
    assert res.should_continue is False


def test_3_existing_use_case_moved_to_another_vertical_classified_as_adapted(sample_evidence, sample_capability_map):
    """Test 3: Existing use case transferred to a different vertical is classified as ADAPTED."""
    cand = InnovationCandidate(
        idea_title="Healthcare Insurance Claim Fraud Sentinel",
        target_industry="healthcare_insurance",
        business_problem="Delayed detection of fraudulent medical claims submitted by clinical providers.",
        proposed_solution="Applies transaction stream anomaly scoring to incoming claims batches to flag fraudulent billing patterns.",
        target_user_or_buyer="VP of Claims Integrity & SIU",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        domain_reasoning=["Health insurers experience billions in fraudulent claim billing."],
        novelty_rationale="Adapts payment transaction fraud models to healthcare provider claims.",
        creative_inferences=["Claim events can be processed similarly to financial transaction streams."],
    )
    res = check_candidate_novelty(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert res.classification == NoveltyClassification.ADAPTED
    assert 0.40 <= res.novelty_score <= 0.65
    assert res.should_continue is True


def test_4_existing_capability_extended_into_different_workflow_classified_as_extended(sample_evidence, sample_capability_map):
    """Test 4: Candidate extending capability into a new workflow/buyer is classified as EXTENDED."""
    cand = InnovationCandidate(
        idea_title="Commercial Client Financial Behavior & Velocity Intelligence",
        target_industry="retail_banking",
        business_problem="Commercial relationship managers lack real-time visibility into changes in corporate client transaction velocity.",
        proposed_solution="Repurposes stream scoring to track client liquidity velocity and trigger proactive advisory reach-outs.",
        target_user_or_buyer="Head of Commercial Relationship Management",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        domain_reasoning=["Transaction velocity changes signify business expansion or distress."],
        novelty_rationale="Pivots defensive fraud detection to offensive client advisory intelligence.",
        creative_inferences=["Velocity indicators can monitor relationship health instead of fraud."],
    )
    res = check_candidate_novelty(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert res.classification == NoveltyClassification.EXTENDED
    assert 0.65 <= res.novelty_score <= 0.85
    assert res.should_continue is True


def test_5_materially_different_application_classified_as_new(sample_evidence, sample_capability_map):
    """Test 5: Candidate combining multi-source capabilities into a new composite workflow is classified as NEW."""
    cand = InnovationCandidate(
        idea_title="Autonomous Anomaly Escalation & Access Quarantine Agent",
        target_industry="enterprise_security",
        business_problem="Critical latency between detecting suspicious transactions and revoking compromised credentials.",
        proposed_solution="Connects real-time transaction anomaly detection directly to automated Google Workspace session revocation.",
        target_user_or_buyer="Chief Information Security Officer (CISO)",
        source_capabilities=["Real-Time Transaction Stream Analysis", "Workspace Policy & Access Sync"],
        source_doc_ids=["FIN-001", "GW-002"],
        domain_reasoning=["Account takeover requires immediate automated quarantine of active sessions."],
        novelty_rationale="Cross-domain fusion of financial anomaly scoring with automated identity governance.",
        creative_inferences=["Identity access can be dynamically modified by live transactional risk scoring."],
    )
    res = check_candidate_novelty(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert res.classification == NoveltyClassification.NEW
    assert res.novelty_score >= 0.80
    assert res.should_continue is True


def test_6_same_capability_does_not_automatically_become_existing(sample_evidence, sample_capability_map):
    """Test 6: Sharing a source capability primitive does not automatically mark an idea as EXISTING."""
    cand = InnovationCandidate(
        idea_title="Automated Regulatory Audit & Evidence Dossier Compiler",
        target_industry="regulated_finance",
        business_problem="Compliance teams spend weeks assembling audit evidence logs.",
        proposed_solution="Structures continuous access governance logs into pre-formatted compliance dossiers for external auditors.",
        target_user_or_buyer="VP of Internal Audit",
        source_capabilities=["Workspace Policy & Access Sync"],
        source_doc_ids=["GW-002"],
        novelty_rationale="Transforms periodic manual audit reporting into continuous compliance dossier generation.",
        creative_inferences=["Access scan logs can be mapped to SOC2 and ISO compliance controls."],
    )
    res = check_candidate_novelty(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert res.classification in (NoveltyClassification.EXTENDED, NoveltyClassification.NEW)
    assert res.classification != NoveltyClassification.EXISTING
    assert res.should_continue is True


def test_7_multiple_source_documents_handling(sample_evidence, sample_capability_map):
    """Test 7: Evaluates across multiple distinct source documents properly."""
    cand = InnovationCandidate(
        idea_title="Composite Multi-Source Operations Dashboard",
        target_industry="enterprise_ops",
        business_problem="Fragmented operational visibility across data streams and directory policies.",
        proposed_solution="Synthesizes stream analytics and access sync into an orchestration cockpit.",
        target_user_or_buyer="Chief Operating Officer",
        source_capabilities=["Real-Time Transaction Stream Analysis", "Workspace Policy & Access Sync"],
        source_doc_ids=["FIN-001", "GW-002"],
        novelty_rationale="Cross-source composite application.",
    )
    res = check_candidate_novelty(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert len(res.closest_source_doc_ids) >= 2
    assert "FIN-001" in res.closest_source_doc_ids
    assert "GW-002" in res.closest_source_doc_ids


def test_8_source_doc_ids_preserved(sample_evidence, sample_capability_map):
    """Test 8: Closest source doc IDs and comparison details are retained."""
    cand = InnovationCandidate(
        idea_title="Trade Finance Reconciliation Pipeline",
        target_industry="logistics",
        business_problem="Discrepancies in bills of lading cause customs penalties.",
        proposed_solution="Parses and cross-reconciles shipping documents in real time.",
        target_user_or_buyer="Head of Global Trade",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="New trade application.",
    )
    res = check_candidate_novelty(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert len(res.closest_source_doc_ids) > 0
    assert "FIN-001" in res.closest_source_doc_ids


def test_9_novelty_score_range_is_valid(sample_evidence, sample_capability_map):
    """Test 9: Novelty scores must be strictly bounded between 0.0 and 1.0."""
    cands = [
        InnovationCandidate(
            idea_title=f"Candidate {i}",
            target_industry="general",
            business_problem=f"Problem {i}",
            proposed_solution=f"Solution {i}",
            target_user_or_buyer=f"Buyer {i}",
            novelty_rationale="Novelty",
        )
        for i in range(5)
    ]
    batch_eval = check_candidates_novelty(cands, sample_evidence, sample_capability_map, use_llm=False)
    for eval_res in batch_eval.evaluations:
        assert 0.0 <= eval_res.novelty_score <= 1.0


def test_10_closest_source_documents_returned(sample_evidence, sample_capability_map):
    """Test 10: Closest source documents and comparative what_is_same/what_is_different are populated."""
    cand = InnovationCandidate(
        idea_title="Client Behavior Velocity Intelligence",
        target_industry="retail_banking",
        business_problem="Lack of real-time client transaction velocity signals.",
        proposed_solution="Real-time transaction stream scoring applied to client accounts.",
        target_user_or_buyer="Relationship Manager",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Offensive customer behavior tracking.",
    )
    res = check_candidate_novelty(cand, sample_evidence, sample_capability_map, use_llm=False)
    assert len(res.closest_source_doc_ids) > 0
    assert len(res.what_is_same) > 0
    assert len(res.what_is_different) > 0
    assert len(res.reasoning) > 0


def test_11_empty_evidence_handled_safely():
    """Test 11: Empty evidence or capability map does not raise exceptions."""
    cand = InnovationCandidate(
        idea_title="Autonomous Logistics Dispatcher",
        target_industry="logistics",
        business_problem="Routing bottlenecks in courier fleets.",
        proposed_solution="Dynamic dispatch algorithm.",
        target_user_or_buyer="VP of Logistics",
        novelty_rationale="New logistics solution.",
    )
    res = check_candidate_novelty(cand, evidence_list=[], capability_map=None, use_llm=False)
    assert isinstance(res, NoveltyResult)
    assert res.classification in (NoveltyClassification.EXTENDED, NoveltyClassification.NEW)


def test_12_missing_optional_fields_handled_safely():
    """Test 12: Candidates with minimal/optional fields are handled gracefully."""
    cand_dict = {
        "idea_title": "Minimal Candidate",
        "target_industry": "general",
        "business_problem": "General operational inefficiencies.",
        "proposed_solution": "Automated workflow solution.",
        "target_user_or_buyer": "Operations Director",
        "novelty_rationale": "General improvement.",
    }
    res = check_candidate_novelty(cand_dict, use_llm=False)
    assert isinstance(res, NoveltyResult)
    assert res.candidate_title == "Minimal Candidate"


def test_13_fallback_on_llm_failure(sample_evidence, sample_capability_map):
    """Test 13: When LLM fails, deterministic evaluator provides a complete fallback."""
    cand = InnovationCandidate(
        idea_title="Customer Financial Behavior Intelligence",
        target_industry="retail_banking",
        business_problem="Relationship managers need timely client behavior signals.",
        proposed_solution="Applies stream scoring to monitor transaction patterns.",
        target_user_or_buyer="Commercial Relationship Manager",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Extends fraud scoring to client relationship intelligence.",
    )
    with patch("src.utils.gemini_client.get_gemini_client", side_effect=RuntimeError("API error")):
        res = check_candidate_novelty(cand, sample_evidence, sample_capability_map, use_llm=True)
        assert isinstance(res, NoveltyResult)
        assert res.classification == NoveltyClassification.EXTENDED


def test_14_unsupported_capabilities_do_not_falsely_distort_grounding():
    """Test 14: Unsupported features do not convert speculative ideas into verified existing capabilities."""
    cand = InnovationCandidate(
        idea_title="Quantum Cryptographic Payment Shield",
        target_industry="Fintech",
        business_problem="Post-quantum decryption vulnerabilities in payment gateways.",
        proposed_solution="Applies quantum-resistant lattice encryption to transaction streams.",
        target_user_or_buyer="Chief Information Security Officer",
        source_capabilities=["Real-Time Transaction Stream Analysis"],
        source_doc_ids=["FIN-001"],
        novelty_rationale="Introduces quantum encryption layer.",
        unsupported_or_extrapolated_elements=["Quantum lattice encryption hardware accelerator"],
    )
    res = check_candidate_novelty(cand, use_llm=False)
    # The idea is classified as NEW because of the novel workflow, but does not claim quantum hardware is an existing Econz deployment
    assert res.classification == NoveltyClassification.NEW
    assert res.should_continue is True


def test_15_batch_evaluation_evaluates_all_candidates_independently(sample_evidence, sample_capability_map):
    """Test 15: Batch evaluation evaluates 5-10 candidates independently with accurate retained counts."""
    cands = [
        # 1. Existing
        InnovationCandidate(
            idea_title="High transaction fraud latency in payment processing",
            target_industry="Fintech",
            business_problem="High transaction fraud latency in payment processing",
            proposed_solution="Uses real-time transaction stream analysis to block fraud in sub-100ms.",
            target_user_or_buyer="Fraud Analyst",
            source_capabilities=["Real-Time Transaction Stream Analysis"],
            source_doc_ids=["FIN-001"],
            novelty_rationale="Standard fraud blocking.",
        ),
        # 2. Rephrased
        InnovationCandidate(
            idea_title="Intelligent Transaction Fraud Detector",
            target_industry="Fintech",
            business_problem="Payment transaction fraud latency for online merchants.",
            proposed_solution="Applies streaming risk scoring to reject fraudulent checkout transactions.",
            target_user_or_buyer="Risk Analyst",
            source_capabilities=["Real-Time Transaction Stream Analysis"],
            source_doc_ids=["FIN-001"],
            novelty_rationale="Renamed fraud mitigation.",
        ),
        # 3. Extended
        InnovationCandidate(
            idea_title="Customer Financial Behavior Intelligence",
            target_industry="retail_banking",
            business_problem="Relationship managers need timely client behavior signals.",
            proposed_solution="Applies stream scoring to monitor transaction velocity patterns.",
            target_user_or_buyer="Commercial Relationship Manager",
            source_capabilities=["Real-Time Transaction Stream Analysis"],
            source_doc_ids=["FIN-001"],
            novelty_rationale="Extends fraud scoring to client relationship intelligence.",
        ),
        # 4. New
        InnovationCandidate(
            idea_title="Autonomous Anomaly Escalation & Access Quarantine Agent",
            target_industry="enterprise_security",
            business_problem="Latency between detecting suspicious transactions and revoking compromised credentials.",
            proposed_solution="Connects transaction anomaly detection directly to automated Google Workspace session revocation.",
            target_user_or_buyer="Chief Information Security Officer (CISO)",
            source_capabilities=["Real-Time Transaction Stream Analysis", "Workspace Policy & Access Sync"],
            source_doc_ids=["FIN-001", "GW-002"],
            novelty_rationale="Cross-domain fusion of financial anomaly scoring with automated identity governance.",
        ),
    ]
    batch_res = check_candidates_novelty(cands, sample_evidence, sample_capability_map, use_llm=False)
    assert isinstance(batch_res, BatchNoveltyEvaluation)
    assert batch_res.evaluated_count == 4
    # Candidates 1 and 2 should_continue=False, candidates 3 and 4 should_continue=True
    assert batch_res.retained_count == 2
    assert batch_res.evaluations[0].classification == NoveltyClassification.EXISTING
    assert batch_res.evaluations[1].classification == NoveltyClassification.REPHRASED
    assert batch_res.evaluations[2].classification == NoveltyClassification.EXTENDED
    assert batch_res.evaluations[3].classification == NoveltyClassification.NEW


def test_16_system_prompt_instructs_evaluator_role_only():
    """Test 16: System prompt strictly confines the Novelty Checker to evaluation rather than ideation."""
    assert "You are strictly an evaluator" in _NOVELTY_SYSTEM_PROMPT
    assert "Do NOT generate new ideas" in _NOVELTY_SYSTEM_PROMPT
    assert "EXISTING" in _NOVELTY_SYSTEM_PROMPT
    assert "REPHRASED" in _NOVELTY_SYSTEM_PROMPT
    assert "ADAPTED" in _NOVELTY_SYSTEM_PROMPT
    assert "EXTENDED" in _NOVELTY_SYSTEM_PROMPT
    assert "NEW" in _NOVELTY_SYSTEM_PROMPT
