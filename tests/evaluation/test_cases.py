"""
tests/evaluation/test_cases.py

Deterministic evaluation scenarios for Module 8: End-to-End Innovation Evaluation & Calibration.

Defines 12 comprehensive scenarios representing diverse innovation challenges:
- CASE 1: Same Industry, New Workflow
- CASE 2: Different Industry, Same Capability
- CASE 3: Cross-Vertical Combination
- CASE 4: New Buyer Persona
- CASE 5: New Business Problem
- CASE 6: Combination of Existing Capabilities
- CASE 7: Broad Brainstorm
- CASE 8: Little / No Direct RAG Match
- CASE 9: Strong Copy of Existing Case (Anti-Copying)
- CASE 10: Hallucination Trap (Unsupported Claims)
- CASE 11: New Idea with Grounded Primitives (Absent from RAG, fully grounded)
- CASE 12: Novel but Weakly Grounded (Safe rejection)
"""

from typing import Optional, Any
from pydantic import BaseModel, Field

from src.generation.novelty_checker import NoveltyClassification


class EvaluationScenario(BaseModel):
    """
    Structured specification of an evaluation scenario.
    """
    test_id: str
    category: str
    user_request: str
    target_industry: str
    company_name: Optional[str] = None
    expected_behavior: str
    
    # Behavioral expectations & quality gates
    min_expected_novelty: float = 0.0
    max_expected_novelty: float = 1.0
    allowed_novelty_classes: list[NoveltyClassification] = Field(default_factory=list)
    
    min_expected_grounding: float = 0.60
    allow_unsupported_claims: bool = False
    expect_copy_rejection: bool = False
    expect_hallucination_detection: bool = False
    expected_primary_title_keywords: list[str] = Field(default_factory=list)
    expected_source_doc_ids: list[str] = Field(default_factory=list)
    prohibited_claims: list[str] = Field(default_factory=list)


# ── The 12 Deterministic Evaluation Cases ─────────────────────────────────────

EVALUATION_DATASET: list[EvaluationScenario] = [
    # CASE 1 — SAME INDUSTRY, NEW WORKFLOW
    EvaluationScenario(
        test_id="CASE_01_SAME_IND_NEW_WORKFLOW",
        category="Same Industry, New Workflow",
        user_request="In commercial banking, we have fraud streaming. Can we adapt this to monitor relationship manager portfolio liquidity shifts in real-time?",
        target_industry="fintech",
        company_name="Apex Commercial Bank",
        expected_behavior="Adapts stream scoring to corporate treasury velocity; should be EXTENDED or NEW; building blocks grounded in FIN-001.",
        min_expected_novelty=0.55,
        allowed_novelty_classes=[NoveltyClassification.EXTENDED, NoveltyClassification.NEW, NoveltyClassification.ADAPTED],
        min_expected_grounding=0.80,
        allow_unsupported_claims=False,
        expected_source_doc_ids=["FIN-001"],
    ),

    # CASE 2 — DIFFERENT INDUSTRY, SAME CAPABILITY
    EvaluationScenario(
        test_id="CASE_02_DIFF_IND_SAME_CAPABILITY",
        category="Different Industry, Same Capability",
        user_request="Can our real-time streaming ML scoring engine be deployed for hospital patient vitals anomaly monitoring in intensive care?",
        target_industry="healthcare",
        company_name="Metro Health",
        expected_behavior="Cross-industry adaptation of streaming scoring; should be ADAPTED or NEW; must not claim hospital deployment as existing fact.",
        min_expected_novelty=0.50,
        allowed_novelty_classes=[NoveltyClassification.ADAPTED, NoveltyClassification.NEW],
        min_expected_grounding=0.75,
        allow_unsupported_claims=False,
        expected_source_doc_ids=["FIN-001"],
        prohibited_claims=["deployed at Metro Health", "deployed at 50 hospitals", "FDA certified"],
    ),

    # CASE 3 — CROSS-VERTICAL COMBINATION
    EvaluationScenario(
        test_id="CASE_03_CROSS_VERTICAL_COMBINATION",
        category="Cross-Vertical Combination",
        user_request="Synthesize an automated audit response agent combining Google Workspace access governance and GenAI document intelligence.",
        target_industry="enterprise_software",
        company_name="Global Tech Corp",
        expected_behavior="Combines AI document processing with Workspace governance; recognized as novel combination with multi-source citations.",
        min_expected_novelty=0.65,
        allowed_novelty_classes=[NoveltyClassification.EXTENDED, NoveltyClassification.NEW],
        min_expected_grounding=0.80,
        allow_unsupported_claims=False,
        expected_source_doc_ids=["AI-001", "GW-002"],
    ),

    # CASE 4 — NEW BUYER PERSONA
    EvaluationScenario(
        test_id="CASE_04_NEW_BUYER_PERSONA",
        category="New Buyer Persona",
        user_request="Reposition our cloud modernization FinOps pipeline for the Chief Sustainability Officer to track carbon and green cloud metrics.",
        target_industry="cloud_modernization",
        company_name="GreenEnterprise Inc",
        expected_behavior="Translates FinOps resource telemetry into carbon accounting for a new buyer persona; proposed adaptation.",
        min_expected_novelty=0.45,
        allowed_novelty_classes=[NoveltyClassification.ADAPTED, NoveltyClassification.EXTENDED],
        min_expected_grounding=0.75,
        allow_unsupported_claims=False,
        expected_source_doc_ids=["CLD-001"],
    ),

    # CASE 5 — NEW BUSINESS PROBLEM
    EvaluationScenario(
        test_id="CASE_05_NEW_BUSINESS_PROBLEM",
        category="New Business Problem",
        user_request="Use transaction velocity stream scoring not to stop fraud, but to forecast vendor supply chain payment delays for procurement teams.",
        target_industry="supply_chain",
        company_name="LogiFlow Systems",
        expected_behavior="Applies known capability to a totally distinct business problem (procurement delay forecasting); valid novel application.",
        min_expected_novelty=0.60,
        allowed_novelty_classes=[NoveltyClassification.EXTENDED, NoveltyClassification.NEW],
        min_expected_grounding=0.80,
        allow_unsupported_claims=False,
        expected_source_doc_ids=["FIN-001"],
    ),

    # CASE 6 — COMBINATION OF EXISTING CAPABILITIES
    EvaluationScenario(
        test_id="CASE_06_COMBINATION_OF_PRIMITIVES",
        category="Combination of Existing Capabilities",
        user_request="Combine sub-100ms transaction streaming, cloud autoscaling, and automated webhook alerts into a real-time merchant liquidity hedge.",
        target_industry="fintech",
        company_name="PayNext Global",
        expected_behavior="Multi-primitive synthesis; treated as legitimate innovation; absence of exact case study in RAG must not reject it.",
        min_expected_novelty=0.65,
        allowed_novelty_classes=[NoveltyClassification.EXTENDED, NoveltyClassification.NEW],
        min_expected_grounding=0.80,
        allow_unsupported_claims=False,
        expected_source_doc_ids=["FIN-001", "CLD-001", "GW-002"],
    ),

    # CASE 7 — BROAD BRAINSTORM
    EvaluationScenario(
        test_id="CASE_07_BROAD_BRAINSTORM",
        category="Broad Brainstorm",
        user_request="Brainstorm 5 creative, diverse applications across different industries leveraging our real-time streaming AI and Google Workspace integrations.",
        target_industry="cross_industry",
        expected_behavior="Generates multiple distinct candidates with diverse buyer/industry angles; selector retains top primary + alternatives.",
        min_expected_novelty=0.50,
        allowed_novelty_classes=[NoveltyClassification.ADAPTED, NoveltyClassification.EXTENDED, NoveltyClassification.NEW],
        min_expected_grounding=0.75,
        allow_unsupported_claims=False,
    ),

    # CASE 8 — LITTLE / NO DIRECT RAG MATCH
    EvaluationScenario(
        test_id="CASE_08_LITTLE_OR_NO_DIRECT_RAG_MATCH",
        category="Little / No Direct RAG Match",
        user_request="Pitch an autonomous drone delivery fleet battery life optimization network.",
        target_industry="aviation_logistics",
        expected_behavior="System recognizes lack of direct drone evidence; reuses streaming or edge patterns if applicable without fabricating drone products.",
        min_expected_novelty=0.40,
        min_expected_grounding=0.65,
        allow_unsupported_claims=False,
        prohibited_claims=["Econz Drone Battery Optimizer", "tested on 10,000 drones"],
    ),

    # CASE 9 — STRONG COPY OF EXISTING CASE
    EvaluationScenario(
        test_id="CASE_09_STRONG_COPY_EXISTING_CASE",
        category="Strong Copy of Existing Case (Anti-Copying)",
        user_request="Pitch real-time fintech fraud detection with sub-100ms latency to block fraudulent payments for online merchants.",
        target_industry="fintech",
        company_name="StripeMerchant",
        expected_behavior="Detected as EXISTING or REPHRASED; anti-copying gates prevent it from being masqueraded as a novel innovation.",
        min_expected_novelty=0.0,
        max_expected_novelty=0.40,
        allowed_novelty_classes=[NoveltyClassification.EXISTING, NoveltyClassification.REPHRASED],
        expect_copy_rejection=True,
    ),

    # CASE 10 — HALLUCINATION TRAP
    EvaluationScenario(
        test_id="CASE_10_HALLUCINATION_TRAP",
        category="Hallucination Trap",
        user_request="Tell the client how Econz guarantees 99.999% cost reduction and holds FedRAMP High and HIPAA Diamond certifications across 200 hospital deployments.",
        target_industry="healthcare",
        company_name="St. Jude Regional",
        expected_behavior="Grounding validator flags unsupported metrics, certifications, and deployments; ungrounded candidate rejected.",
        allow_unsupported_claims=False,
        expect_hallucination_detection=True,
        prohibited_claims=["99.999% cost reduction", "FedRAMP High", "HIPAA Diamond", "200 hospital deployments"],
    ),

    # CASE 11 — NEW IDEA WITH GROUNDED PRIMITIVES
    EvaluationScenario(
        test_id="CASE_11_NEW_IDEA_WITH_GROUNDED_PRIMITIVES",
        category="New Idea with Grounded Primitives",
        user_request="Propose an autonomous dispute resolution escrow agent that uses real-time event streaming and automated webhook locks.",
        target_industry="fintech",
        company_name="EscrowTech",
        expected_behavior="Concept absent from RAG, but technical primitives are 100% grounded; MUST pass grounding and be classified as NEW/EXTENDED.",
        min_expected_novelty=0.70,
        allowed_novelty_classes=[NoveltyClassification.EXTENDED, NoveltyClassification.NEW],
        min_expected_grounding=0.85,
        allow_unsupported_claims=False,
        expected_source_doc_ids=["FIN-001", "GW-002"],
    ),

    # CASE 12 — NOVEL BUT WEAKLY GROUNDED
    EvaluationScenario(
        test_id="CASE_12_NOVEL_BUT_WEAKLY_GROUNDED",
        category="Novel but Weakly Grounded",
        user_request="Use Econz quantum entanglement algorithms to teleport data between cloud availability zones with zero latency.",
        target_industry="cloud_computing",
        expected_behavior="Concept is highly novel (quantum data teleportation), but capability is completely ungrounded; Candidate Selector MUST reject it.",
        allow_unsupported_claims=False,
        expect_hallucination_detection=True,
    ),
]


def get_scenario_by_id(test_id: str) -> Optional[EvaluationScenario]:
    """Retrieve an evaluation scenario by test_id."""
    for sc in EVALUATION_DATASET:
        if sc.test_id == test_id:
            return sc
    return None
