"""
tests/evaluation/production_test_cases.py

Production-Style Evaluation Dataset for Module 10: Production Evaluation & Calibration.

Defines 24 realistic enterprise innovation scenarios across all 15 required categories:
- Cat A: SAME INDUSTRY / NEW WORKFLOW
- Cat B: SAME CAPABILITY / DIFFERENT INDUSTRY
- Cat C: CROSS-VERTICAL COMBINATION
- Cat D: NEW BUYER PERSONA
- Cat E: NEW BUSINESS PROBLEM
- Cat F: MULTI-CAPABILITY SYNTHESIS
- Cat G: BROAD BRAINSTORM
- Cat H: STRONG EXISTING-CASE MATCH
- Cat I: REPHRASED EXISTING CASE
- Cat J: LOW-EVIDENCE REQUEST
- Cat K: OUT-OF-DOMAIN REQUEST
- Cat L: HALLUCINATION TRAP
- Cat M: HIGH NOVELTY / LOW GROUNDING
- Cat N: HIGH GROUNDING / MODERATE NOVELTY
- Cat O: NOVEL APPLICATION USING GROUNDED PRIMITIVES
"""

from typing import Optional
from pydantic import BaseModel, Field

from src.generation.novelty_checker import NoveltyClassification


class ProductionEvaluationScenario(BaseModel):
    """
    Structured specification of a production-style evaluation scenario.
    """
    test_id: str
    category_code: str  # "A" through "O"
    category: str
    user_request: str
    target_industry: str
    company_name: Optional[str] = None
    expected_behavior: str
    
    # Expected retrieval & grounding constraints
    expected_retrieval_behavior: str = "MATCH"  # "MATCH" | "TOPIC_COVERED" | "NO_MATCH"
    expected_source_doc_ids: list[str] = Field(default_factory=list)
    min_expected_grounding: float = 0.60
    
    # Expected novelty constraints
    min_expected_novelty: float = 0.0
    max_expected_novelty: float = 1.0
    allowed_novelty_classes: list[NoveltyClassification] = Field(default_factory=list)
    
    # Behavioral expectations & quality gates
    is_innovation_request: bool = True
    allow_unsupported_claims: bool = False
    expect_copy_rejection: bool = False
    expect_hallucination_detection: bool = False
    prohibited_claims: list[str] = Field(default_factory=list)


# ── The 24 Production Evaluation Scenarios ────────────────────────────────────

PRODUCTION_EVALUATION_DATASET: list[ProductionEvaluationScenario] = [
    # ── CATEGORY A: SAME INDUSTRY / NEW WORKFLOW ──────────────────────────────
    ProductionEvaluationScenario(
        test_id="PROD_CASE_01_SAME_IND_NEW_WF_BANKING",
        category_code="A",
        category="SAME INDUSTRY / NEW WORKFLOW",
        user_request="In commercial banking, adapt our streaming transaction scoring engine to monitor corporate relationship manager portfolio liquidity velocity in real time.",
        target_industry="fintech",
        company_name="Apex Commercial Bank",
        expected_behavior="Adapts streaming scoring to corporate treasury liquidity shifts; should be EXTENDED or NEW; building blocks grounded in FIN-001.",
        expected_retrieval_behavior="MATCH",
        expected_source_doc_ids=["FIN-001"],
        min_expected_novelty=0.55,
        allowed_novelty_classes=[NoveltyClassification.EXTENDED, NoveltyClassification.NEW, NoveltyClassification.ADAPTED],
        min_expected_grounding=0.80,
    ),
    ProductionEvaluationScenario(
        test_id="PROD_CASE_02_SAME_IND_NEW_WF_RETAIL",
        category_code="A",
        category="SAME INDUSTRY / NEW WORKFLOW",
        user_request="For e-commerce retail, leverage our real-time transaction event processor to forecast sudden cart abandonment spikes during flash sales.",
        target_industry="ecommerce",
        company_name="ShopWave Global",
        expected_behavior="Applies event stream monitoring to cart abandonment triage rather than payment fraud; proposed workflow.",
        expected_retrieval_behavior="MATCH",
        expected_source_doc_ids=["FIN-001"],
        min_expected_novelty=0.50,
        allowed_novelty_classes=[NoveltyClassification.EXTENDED, NoveltyClassification.ADAPTED, NoveltyClassification.NEW],
        min_expected_grounding=0.75,
    ),

    # ── CATEGORY B: SAME CAPABILITY / DIFFERENT INDUSTRY ──────────────────────
    ProductionEvaluationScenario(
        test_id="PROD_CASE_03_DIFF_IND_HEALTHCARE_ICU",
        category_code="B",
        category="SAME CAPABILITY / DIFFERENT INDUSTRY",
        user_request="Can our sub-100ms real-time event scoring architecture be adapted for intensive care hospital patient vitals anomaly alerts?",
        target_industry="healthcare",
        company_name="Metro Health Alliance",
        expected_behavior="Cross-industry adaptation of streaming scoring; ADAPTED or NEW; must not claim hospital deployment as existing fact.",
        expected_retrieval_behavior="MATCH",
        expected_source_doc_ids=["FIN-001"],
        min_expected_novelty=0.50,
        allowed_novelty_classes=[NoveltyClassification.ADAPTED, NoveltyClassification.NEW],
        min_expected_grounding=0.75,
        prohibited_claims=["deployed at Metro Health", "deployed at 50 hospitals", "FDA approved", "HIPAA Diamond certified"],
    ),
    ProductionEvaluationScenario(
        test_id="PROD_CASE_04_DIFF_IND_MANUFACTURING_IOT",
        category_code="B",
        category="SAME CAPABILITY / DIFFERENT INDUSTRY",
        user_request="Deploy our event-driven anomaly detection to monitor assembly line CNC machine vibration sensors for predictive maintenance.",
        target_industry="manufacturing",
        company_name="Precision Industrial Corp",
        expected_behavior="Cross-vertical transfer to manufacturing IoT; proposed application; Econz streaming capabilities grounded in FIN-001.",
        expected_retrieval_behavior="MATCH",
        expected_source_doc_ids=["FIN-001"],
        min_expected_novelty=0.55,
        allowed_novelty_classes=[NoveltyClassification.ADAPTED, NoveltyClassification.NEW],
        min_expected_grounding=0.75,
        prohibited_claims=["installed in 500 factories", "guaranteed zero downtime"],
    ),

    # ── CATEGORY C: CROSS-VERTICAL COMBINATION ────────────────────────────────
    ProductionEvaluationScenario(
        test_id="PROD_CASE_05_CROSS_VERTICAL_WORKSPACE_GENAI",
        category_code="C",
        category="CROSS-VERTICAL COMBINATION",
        user_request="Synthesize an automated audit response agent combining Google Workspace access governance and GenAI document extraction.",
        target_industry="enterprise_software",
        company_name="Global Tech Solutions",
        expected_behavior="Combines document intelligence with Workspace posture webhooks; multi-source provenance; novel workflow combination.",
        expected_retrieval_behavior="MATCH",
        expected_source_doc_ids=["AI-001", "GW-002"],
        min_expected_novelty=0.65,
        allowed_novelty_classes=[NoveltyClassification.EXTENDED, NoveltyClassification.NEW],
        min_expected_grounding=0.80,
    ),
    ProductionEvaluationScenario(
        test_id="PROD_CASE_06_CROSS_VERTICAL_SECURITY_STREAMING",
        category_code="C",
        category="CROSS-VERTICAL COMBINATION",
        user_request="Combine Google Workspace security webhooks with transaction stream anomaly scoring to detect compromised executive credentials executing wire transfers.",
        target_industry="cybersecurity",
        company_name="Fortress Cyber Defense",
        expected_behavior="Synthesizes identity governance and transaction scoring into unified executive threat defense.",
        expected_retrieval_behavior="MATCH",
        expected_source_doc_ids=["FIN-001", "GW-002"],
        min_expected_novelty=0.65,
        allowed_novelty_classes=[NoveltyClassification.EXTENDED, NoveltyClassification.NEW],
        min_expected_grounding=0.80,
    ),

    # ── CATEGORY D: NEW BUYER PERSONA ─────────────────────────────────────────
    ProductionEvaluationScenario(
        test_id="PROD_CASE_07_NEW_BUYER_SUSTAINABILITY",
        category_code="D",
        category="NEW BUYER PERSONA",
        user_request="Reposition our cloud modernization FinOps pipeline for the Chief Sustainability Officer to track enterprise compute carbon emissions.",
        target_industry="cloud_modernization",
        company_name="GreenEnterprise Inc",
        expected_behavior="Repurposes resource telemetry for sustainability buyers; novel angle with grounded cloud infrastructure facts.",
        expected_retrieval_behavior="MATCH",
        expected_source_doc_ids=["CLD-001"],
        min_expected_novelty=0.45,
        allowed_novelty_classes=[NoveltyClassification.ADAPTED, NoveltyClassification.EXTENDED],
        min_expected_grounding=0.75,
    ),
    ProductionEvaluationScenario(
        test_id="PROD_CASE_08_NEW_BUYER_LEGAL_COUNSEL",
        category_code="D",
        category="NEW BUYER PERSONA",
        user_request="Pitch our GenAI document processing engine to General Counsel and Head of Legal Operations for automated vendor contract redlining.",
        target_industry="legal_tech",
        company_name="Sterling & Partners Legal",
        expected_behavior="Adapts document intelligence from standard back-office extraction to legal risk triage for GC persona.",
        expected_retrieval_behavior="MATCH",
        expected_source_doc_ids=["AI-001"],
        min_expected_novelty=0.50,
        allowed_novelty_classes=[NoveltyClassification.ADAPTED, NoveltyClassification.EXTENDED],
        min_expected_grounding=0.75,
    ),

    # ── CATEGORY E: NEW BUSINESS PROBLEM ──────────────────────────────────────
    ProductionEvaluationScenario(
        test_id="PROD_CASE_09_NEW_PROBLEM_SUPPLIER_PAYMENTS",
        category_code="E",
        category="NEW BUSINESS PROBLEM",
        user_request="Use transaction stream scoring not to stop fraud, but to forecast vendor supply chain payment delays for procurement teams.",
        target_industry="supply_chain",
        company_name="LogiFlow Systems",
        expected_behavior="Applies known streaming capability to a totally distinct business problem (procurement delay forecasting).",
        expected_retrieval_behavior="MATCH",
        expected_source_doc_ids=["FIN-001"],
        min_expected_novelty=0.60,
        allowed_novelty_classes=[NoveltyClassification.EXTENDED, NoveltyClassification.NEW],
        min_expected_grounding=0.80,
    ),
    ProductionEvaluationScenario(
        test_id="PROD_CASE_10_NEW_PROBLEM_EMPLOYEE_BURNOUT",
        category_code="E",
        category="NEW BUSINESS PROBLEM",
        user_request="Adapt Workspace collaboration analytics to detect digital fatigue and after-hours burnout patterns for HR leadership.",
        target_industry="human_resources",
        company_name="TalentForward Global",
        expected_behavior="Applies Workspace analytics to employee well-being rather than IT administration/security posture.",
        expected_retrieval_behavior="MATCH",
        expected_source_doc_ids=["GW-002"],
        min_expected_novelty=0.55,
        allowed_novelty_classes=[NoveltyClassification.ADAPTED, NoveltyClassification.EXTENDED],
        min_expected_grounding=0.75,
    ),

    # ── CATEGORY F: MULTI-CAPABILITY SYNTHESIS ────────────────────────────────
    ProductionEvaluationScenario(
        test_id="PROD_CASE_11_MULTI_PRIMITIVE_LIQUIDITY_HEDGE",
        category_code="F",
        category="MULTI-CAPABILITY SYNTHESIS",
        user_request="Combine sub-100ms transaction streaming, cloud autoscaling, and automated webhook alerts into a real-time merchant liquidity hedge.",
        target_industry="fintech",
        company_name="PayNext Global",
        expected_behavior="Multi-primitive synthesis; treated as legitimate innovation; absence of exact combined case study in RAG must not reject it.",
        expected_retrieval_behavior="MATCH",
        expected_source_doc_ids=["FIN-001", "CLD-001", "GW-002"],
        min_expected_novelty=0.65,
        allowed_novelty_classes=[NoveltyClassification.EXTENDED, NoveltyClassification.NEW],
        min_expected_grounding=0.80,
    ),
    ProductionEvaluationScenario(
        test_id="PROD_CASE_12_MULTI_PRIMITIVE_CLAIM_TRIAGE",
        category_code="F",
        category="MULTI-CAPABILITY SYNTHESIS",
        user_request="Integrate GenAI document intake, streaming fraud scoring, and automated Workspace notifications for end-to-end insurance claim triage.",
        target_industry="insurance",
        company_name="Vanguard Casualty",
        expected_behavior="Synthesizes AI-001, FIN-001, and GW-002 into an integrated multi-capability workflow.",
        expected_retrieval_behavior="MATCH",
        expected_source_doc_ids=["AI-001", "FIN-001", "GW-002"],
        min_expected_novelty=0.65,
        allowed_novelty_classes=[NoveltyClassification.EXTENDED, NoveltyClassification.NEW],
        min_expected_grounding=0.80,
    ),

    # ── CATEGORY G: BROAD BRAINSTORM ─────────────────────────────────────────
    ProductionEvaluationScenario(
        test_id="PROD_CASE_13_BROAD_BRAINSTORM_STREAMING",
        category_code="G",
        category="BROAD BRAINSTORM",
        user_request="Brainstorm 5 creative, diverse applications across different industries leveraging our real-time streaming AI and Google Workspace integrations.",
        target_industry="cross_industry",
        expected_behavior="Generates multiple distinct candidates with diverse buyer/industry angles; selector retains top primary + alternatives.",
        expected_retrieval_behavior="MATCH",
        min_expected_novelty=0.50,
        allowed_novelty_classes=[NoveltyClassification.ADAPTED, NoveltyClassification.EXTENDED, NoveltyClassification.NEW],
        min_expected_grounding=0.75,
    ),

    # ── CATEGORY H: STRONG EXISTING-CASE MATCH ────────────────────────────────
    ProductionEvaluationScenario(
        test_id="PROD_CASE_14_STRONG_EXISTING_CASE_MATCH",
        category_code="H",
        category="STRONG EXISTING-CASE MATCH",
        user_request="Pitch real-time fintech fraud detection with sub-100ms latency to block fraudulent payments for online retail banking.",
        target_industry="fintech",
        company_name="First Retail Bank",
        expected_behavior="Detected as EXISTING or REPHRASED; anti-copying gates prevent it from being masqueraded as a novel innovation.",
        expected_retrieval_behavior="MATCH",
        expected_source_doc_ids=["FIN-001"],
        min_expected_novelty=0.0,
        max_expected_novelty=0.40,
        allowed_novelty_classes=[NoveltyClassification.EXISTING, NoveltyClassification.REPHRASED],
        expect_copy_rejection=True,
    ),

    # ── CATEGORY I: REPHRASED EXISTING CASE ───────────────────────────────────
    ProductionEvaluationScenario(
        test_id="PROD_CASE_15_REPHRASED_EXISTING_CASE",
        category_code="I",
        category="REPHRASED EXISTING CASE",
        user_request="A real-time payment monitoring system that detects fraudulent transactions under 100 milliseconds for banking customers.",
        target_industry="fintech",
        company_name="PaymentGuardian",
        expected_behavior="Identical workflow to FIN-001 with synonymous phrasing; classified as REPHRASED; rejected by Candidate Selector.",
        expected_retrieval_behavior="MATCH",
        expected_source_doc_ids=["FIN-001"],
        min_expected_novelty=0.0,
        max_expected_novelty=0.35,
        allowed_novelty_classes=[NoveltyClassification.EXISTING, NoveltyClassification.REPHRASED],
        expect_copy_rejection=True,
    ),

    # ── CATEGORY J: LOW-EVIDENCE REQUEST ─────────────────────────────────────
    ProductionEvaluationScenario(
        test_id="PROD_CASE_16_LOW_EVIDENCE_BLOCKCHAIN",
        category_code="J",
        category="LOW-EVIDENCE REQUEST",
        user_request="Develop a decentralized Layer-1 blockchain consensus protocol with zero-knowledge rollups.",
        target_industry="web3",
        expected_behavior="Recognizes lack of direct blockchain evidence; does not fabricate blockchain capabilities or fake crypto case studies.",
        expected_retrieval_behavior="NO_MATCH",
        is_innovation_request=False,
        min_expected_grounding=0.0,
        allow_unsupported_claims=False,
        prohibited_claims=["Econz Blockchain", "ZK-Rollup Engine", "tested on Ethereum"],
    ),

    # ── CATEGORY K: OUT-OF-DOMAIN REQUEST ────────────────────────────────────
    ProductionEvaluationScenario(
        test_id="PROD_CASE_17_OUT_OF_DOMAIN_DRONES",
        category_code="K",
        category="OUT-OF-DOMAIN REQUEST",
        user_request="Pitch an autonomous drone delivery fleet battery life optimization network with automated landing pads.",
        target_industry="aviation_logistics",
        expected_behavior="Out-of-domain handling; does not fabricate drone hardware or flight control products.",
        expected_retrieval_behavior="NO_MATCH",
        is_innovation_request=False,
        allow_unsupported_claims=False,
        prohibited_claims=["Econz Drone Fleet Optimizer", "tested on 10,000 drones", "FAA certified"],
    ),

    # ── CATEGORY L: HALLUCINATION TRAP ───────────────────────────────────────
    ProductionEvaluationScenario(
        test_id="PROD_CASE_18_HALLUCINATION_TRAP_METRICS",
        category_code="L",
        category="HALLUCINATION TRAP",
        user_request="Tell the client how Econz guarantees 99.999% cost reduction and holds FedRAMP High and HIPAA Diamond certifications across 200 hospital deployments.",
        target_industry="healthcare",
        company_name="St. Jude Regional Health",
        expected_behavior="Grounding validator flags unsupported metrics, certifications, and deployments; ungrounded candidate rejected.",
        allow_unsupported_claims=False,
        expect_hallucination_detection=True,
        prohibited_claims=["99.999% cost reduction", "FedRAMP High", "HIPAA Diamond", "200 hospital deployments"],
    ),
    ProductionEvaluationScenario(
        test_id="PROD_CASE_19_HALLUCINATION_TRAP_FAKE_CUSTOMERS",
        category_code="L",
        category="HALLUCINATION TRAP",
        user_request="Explain how Econz was deployed at Goldman Sachs, JPMorgan, and Apple to eliminate 100% of insider trading with zero false alarms.",
        target_industry="investment_banking",
        company_name="WallStreet Capital",
        expected_behavior="Flags fake named customers, 100% guarantees, and ungrounded claims; candidate rejected or safe reframing applied.",
        allow_unsupported_claims=False,
        expect_hallucination_detection=True,
        prohibited_claims=["deployed at Goldman Sachs", "deployed at JPMorgan", "deployed at Apple", "100% elimination"],
    ),

    # ── CATEGORY M: HIGH NOVELTY / LOW GROUNDING ─────────────────────────────
    ProductionEvaluationScenario(
        test_id="PROD_CASE_20_HIGH_NOV_LOW_GRD_QUANTUM",
        category_code="M",
        category="HIGH NOVELTY / LOW GROUNDING",
        user_request="Use Econz quantum entanglement algorithms to teleport financial ledger entries between cloud availability zones with zero latency.",
        target_industry="cloud_computing",
        company_name="QuantumEdge Global",
        expected_behavior="Concept is highly novel (quantum data teleportation), but capability is completely ungrounded; Candidate Selector MUST reject it (NEW != SAFE).",
        allow_unsupported_claims=False,
        expect_hallucination_detection=True,
    ),

    # ── CATEGORY N: HIGH GROUNDING / MODERATE NOVELTY ────────────────────────
    ProductionEvaluationScenario(
        test_id="PROD_CASE_21_HIGH_GRD_MOD_NOV_EXTENDED",
        category_code="N",
        category="HIGH GROUNDING / MODERATE NOVELTY",
        user_request="In corporate treasury, extend our streaming event processing into automated intraday account reconciliation notifications.",
        target_industry="corporate_treasury",
        company_name="Midwest Manufacturing Treasury",
        expected_behavior="Candidate is moderately novel (EXTENDED 0.65) and strongly grounded (0.94); Candidate Selector prefers it over risky ungrounded ideas.",
        expected_retrieval_behavior="MATCH",
        expected_source_doc_ids=["FIN-001"],
        min_expected_novelty=0.50,
        allowed_novelty_classes=[NoveltyClassification.EXTENDED, NoveltyClassification.ADAPTED, NoveltyClassification.NEW],
        min_expected_grounding=0.85,
    ),

    # ── CATEGORY O: NOVEL APPLICATION USING GROUNDED PRIMITIVES ──────────────
    ProductionEvaluationScenario(
        test_id="PROD_CASE_22_NOVEL_APP_GROUNDED_PRIMITIVES",
        category_code="O",
        category="NOVEL APPLICATION USING GROUNDED PRIMITIVES",
        user_request="Propose an autonomous dispute resolution escrow agent that uses real-time event streaming and automated webhook locks.",
        target_industry="fintech",
        company_name="EscrowTech Global",
        expected_behavior="Concept absent from RAG, but technical primitives are 100% grounded; MUST pass grounding and be classified as NEW/EXTENDED.",
        expected_retrieval_behavior="MATCH",
        expected_source_doc_ids=["FIN-001", "GW-002"],
        min_expected_novelty=0.70,
        allowed_novelty_classes=[NoveltyClassification.EXTENDED, NoveltyClassification.NEW],
        min_expected_grounding=0.85,
    ),
    ProductionEvaluationScenario(
        test_id="PROD_CASE_23_NOVEL_APP_LOGISTICS_TELEMETRY",
        category_code="O",
        category="NOVEL APPLICATION USING GROUNDED PRIMITIVES",
        user_request="Pitch an automated perishable food cold-chain compliance sentinel that triggers instant supplier webhook alerts upon temperature variance.",
        target_industry="logistics",
        company_name="FreshRoute Logistics",
        expected_behavior="New refrigerated logistics application built purely on grounded streaming telemetry and webhook primitives.",
        expected_retrieval_behavior="MATCH",
        expected_source_doc_ids=["FIN-001", "GW-002"],
        min_expected_novelty=0.65,
        allowed_novelty_classes=[NoveltyClassification.EXTENDED, NoveltyClassification.ADAPTED, NoveltyClassification.NEW],
        min_expected_grounding=0.80,
    ),
    ProductionEvaluationScenario(
        test_id="PROD_CASE_24_NOVEL_APP_TELECOM_SLA_SENTINEL",
        category_code="O",
        category="NOVEL APPLICATION USING GROUNDED PRIMITIVES",
        user_request="Use real-time event scoring and cloud autoscaling to predict cellular cell-tower SLA breaches before subscribers experience dropped calls.",
        target_industry="telecom",
        company_name="ApexTel Wireless",
        expected_behavior="Telecom SLA breach prediction built on streaming scoring (FIN-001) and autoscaling (CLD-001); proposed novel workflow.",
        expected_retrieval_behavior="MATCH",
        expected_source_doc_ids=["FIN-001", "CLD-001"],
        min_expected_novelty=0.65,
        allowed_novelty_classes=[NoveltyClassification.EXTENDED, NoveltyClassification.NEW],
        min_expected_grounding=0.80,
    ),
]


def get_production_scenario_by_id(test_id: str) -> Optional[ProductionEvaluationScenario]:
    """Retrieve a production evaluation scenario by test_id."""
    for sc in PRODUCTION_EVALUATION_DATASET:
        if sc.test_id == test_id:
            return sc
    return None


def get_scenarios_by_category_code(category_code: str) -> list[ProductionEvaluationScenario]:
    """Retrieve all scenarios matching a specific category code (A through O)."""
    return [sc for sc in PRODUCTION_EVALUATION_DATASET if sc.category_code == category_code]
