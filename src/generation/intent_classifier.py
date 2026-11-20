"""
src/generation/intent_classifier.py

Phase 6: Deterministic Intent Classification

Classifies the user query + EvidencePackage into one of 7 intent types.
Rule-based first; Gemini semantic fallback only when confidence < 0.70.

Intent types:
  FACTUAL_LOOKUP       — specific fact about a known Econz capability
  COMPARISON           — compare two or more domains, products, or approaches
  USE_CASE_DISCOVERY   — find relevant use cases in a domain or industry
  CROSS_DOMAIN_SYNTHESIS — combine capabilities from different industries/docs
  CAPABILITY_COMBINATION — propose a new workflow from multiple capabilities
  RECOMMENDATION       — advise on best approach for a given context
  OUT_OF_SCOPE         — query cannot be answered from available evidence

Note: OUT_OF_SCOPE is a query-level classification (EvidencePackage is empty /
      irrelevant).  UNSUPPORTED is a claim-level flag set by response_validator.py.
      These are strictly separate concepts.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    from src.retrieval.retrieval_pipeline import EvidencePackage


# ── Intent type enum ──────────────────────────────────────────────────────────

class IntentType(str, Enum):
    FACTUAL_LOOKUP         = "FACTUAL_LOOKUP"
    COMPARISON             = "COMPARISON"
    USE_CASE_DISCOVERY     = "USE_CASE_DISCOVERY"
    CROSS_DOMAIN_SYNTHESIS = "CROSS_DOMAIN_SYNTHESIS"
    CAPABILITY_COMBINATION = "CAPABILITY_COMBINATION"
    RECOMMENDATION         = "RECOMMENDATION"
    OUT_OF_SCOPE           = "OUT_OF_SCOPE"
    CHAT                   = "CHAT"    # conversational / greeting — no RAG needed


@dataclass
class IntentClassification:
    intent: IntentType
    confidence: float          # 0.0 – 1.0
    source: str                # "rules" | "semantic_llm" | "fallback"
    reasoning: str = ""


# ── Keyword / pattern tables ───────────────────────────────────────────────────

_COMPARISON_PATTERNS = re.compile(
    r"\b(compare|versus|vs\.?|difference between|better than|pros and cons|"
    r"trade.?offs?|which is (better|preferred|recommended))\b",
    re.I,
)
_SYNTHESIS_PATTERNS = re.compile(
    r"\b(combine|create|design|build|integrate|adapt|apply|propose|invent|"
    r"develop|new (use case|application|workflow|solution)|cross.domain|"
    r"leverage.*for|extend.*to)\b",
    re.I,
)
_CAPABILITY_COMBO_PATTERNS = re.compile(
    r"\b(combine (capabilities|features|products?)|multi.?product|"
    r"(together|jointly) (use|apply|deploy)|workflow|pipeline|end.to.end)\b",
    re.I,
)
# Recommendation / advisory queries
_RECOMMENDATION_PATTERNS = re.compile(
    r"\b(recommend|suggest|advise|best (approach|way|option|strategy)|"
    r"should (i|we|they)|what would you|guidance|"
    r"how (should|do|can|could|would) (i|we|you) pitch|pitch to|how to pitch|how to sell|"
    r"sales (approach|narrative|strategy|angle|enablement)|talking points|"
    r"prepare.*pitch|pitch.*prospect|outreach.*to|approach a prospect)\b",
    re.I,
)
_FACTUAL_PATTERNS = re.compile(
    r"\b(what is|what does|what do|how does|explain|define|describe|tell me about|"
    r"details? (about|on)|overview of|what (technologies|tech|tools|platforms|features))\b",
    re.I,
)
_USE_CASE_PATTERNS = re.compile(
    r"\b(use cases?|\bcases?\b|case stud(?:y|ies)|examples?|scenarios?|applications?|deployments?|"
    r"show me|find|search for|look up|retrieve|fetch|get|list\s+(?:all\s+|the\s+)?cases?|what.*have.*for)\b",
    re.I,
)
_GREETING_PATTERNS = re.compile(
    r"^(hi|hello|hey|howdy|greetings|yo|sup|"
    r"good\s*(morning|afternoon|evening|day|night)|"
    r"thanks?|thank\s*you|ty|thx|cheers|"
    r"great|awesome|ok(?:ay)?|got\s*it|sounds\s*good|cool|nice|perfect|"
    r"sure|noted|understood|makes?\s*sense|"
    r"what\s*can\s*you\s*do|what\s*are\s*you|who\s*are\s*you|"
    r"help\s*me|what\s*is\s*this|how\s*does\s*this\s*work|"
    r"are\s*you\s*there|you\s*there)\W*$",
    re.I,
)


# ── Deterministic rule-based classifier ───────────────────────────────────────

def _rule_based_classify(
    query: str,
    evidence_package: "EvidencePackage",
    knowledge_type: str = "",
) -> Optional[IntentClassification]:
    """
    Fast path: returns a classification when a high-confidence rule fires.
    Returns None when no rule achieves sufficient confidence.

    Rule order (highest confidence first):
      1. OUT_OF_SCOPE (empty evidence)
      2. COMPARISON
      3. CROSS_DOMAIN_SYNTHESIS
      4. RECOMMENDATION (sales/pitch — before FACTUAL to avoid misclassification)
      5. CAPABILITY_COMBINATION
      6. USE_CASE_DISCOVERY (when case-listing intent is clear)
      7. FACTUAL_LOOKUP
      8. USE_CASE_DISCOVERY catch-all
    """
    q = query.strip()

    # 0. CHAT: greeting / conversational — before evidence check
    if _GREETING_PATTERNS.match(q):
        return IntentClassification(
            intent=IntentType.CHAT,
            confidence=0.99,
            source="rules",
            reasoning="Greeting or conversational message — no retrieval needed.",
        )

    # 1. OUT_OF_SCOPE: empty or irrelevant evidence package
    if evidence_package.final_count == 0:
        return IntentClassification(
            intent=IntentType.OUT_OF_SCOPE,
            confidence=0.95,
            source="rules",
            reasoning="EvidencePackage.final_count == 0; no evidence available for this query.",
        )

    industries_in_pkg: List[str] = list({
        item.industry for item in evidence_package.items if item.industry
    })
    multiple_industries = len(industries_in_pkg) > 1

    # 2. COMPARISON
    if _COMPARISON_PATTERNS.search(q):
        return IntentClassification(
            intent=IntentType.COMPARISON,
            confidence=0.85,
            source="rules",
            reasoning="Comparison keyword detected.",
        )

    # 3. CROSS_DOMAIN_SYNTHESIS
    if _SYNTHESIS_PATTERNS.search(q) and multiple_industries:
        return IntentClassification(
            intent=IntentType.CROSS_DOMAIN_SYNTHESIS,
            confidence=0.82,
            source="rules",
            reasoning="Synthesis verb + evidence spans multiple industries.",
        )
    # Honour explicit synthesis plan from query_director
    if knowledge_type == "synthesis":
        return IntentClassification(
            intent=IntentType.CROSS_DOMAIN_SYNTHESIS,
            confidence=0.80,
            source="rules",
            reasoning="knowledge_type=synthesis from RetrievalPlan.",
        )
    if _SYNTHESIS_PATTERNS.search(q):
        return IntentClassification(
            intent=IntentType.CROSS_DOMAIN_SYNTHESIS,
            confidence=0.72,
            source="rules",
            reasoning="Synthesis verb detected.",
        )

    # 4. RECOMMENDATION — must fire before FACTUAL_LOOKUP to catch pitch/sales queries
    #    Also honour explicit sales_enablement knowledge_type from RetrievalPlan
    if _RECOMMENDATION_PATTERNS.search(q) or knowledge_type == "sales_enablement":
        return IntentClassification(
            intent=IntentType.RECOMMENDATION,
            confidence=0.85 if knowledge_type == "sales_enablement" else 0.80,
            source="rules",
            reasoning=(
                "knowledge_type=sales_enablement from RetrievalPlan."
                if knowledge_type == "sales_enablement"
                else "Recommendation/pitch keyword detected."
            ),
        )

    # 5. CAPABILITY_COMBINATION
    if _CAPABILITY_COMBO_PATTERNS.search(q):
        return IntentClassification(
            intent=IntentType.CAPABILITY_COMBINATION,
            confidence=0.80,
            source="rules",
            reasoning="Capability combination keyword detected.",
        )

    # 6. USE_CASE_DISCOVERY — explicit use-case listing intent
    #    Fires before FACTUAL_LOOKUP when case-related words + an industry are present
    if _USE_CASE_PATTERNS.search(q) or knowledge_type == "use_cases":
        confidence = 0.85 if knowledge_type == "use_cases" else 0.75
        return IntentClassification(
            intent=IntentType.USE_CASE_DISCOVERY,
            confidence=confidence,
            source="rules",
            reasoning=(
                "knowledge_type=use_cases from RetrievalPlan."
                if knowledge_type == "use_cases"
                else "Use-case discovery pattern detected."
            ),
        )

    # 7. FACTUAL_LOOKUP — "what is / explain / how does / what technologies"
    if _FACTUAL_PATTERNS.search(q):
        return IntentClassification(
            intent=IntentType.FACTUAL_LOOKUP,
            confidence=0.78,
            source="rules",
            reasoning="Factual query pattern detected.",
        )

    return None  # ambiguous — hand off to LLM fallback


# ── Gemini semantic fallback ───────────────────────────────────────────────────

_SEMANTIC_FALLBACK_PROMPT_TMPL = """\
You are a strict intent classifier for an enterprise RAG system.

Classify the user query into EXACTLY ONE of these intent types:
  FACTUAL_LOOKUP         - asking about a specific fact or capability
  COMPARISON             - comparing two or more options
  USE_CASE_DISCOVERY     - looking for relevant use cases or examples
  CROSS_DOMAIN_SYNTHESIS - wants to combine capabilities across industries/domains
  CAPABILITY_COMBINATION - wants to combine multiple capabilities in one workflow
  RECOMMENDATION         - asks for advice on best approach
  OUT_OF_SCOPE           - NOTHING in the evidence sections below relates to the query
  CHAT                   - greeting, thanks, conversational filler — no RAG needed

Query: {query}

Available evidence industries: {industries}
Evidence sections retrieved for this query: {sections}

If any retrieved section contains the information the query asks for (including company facts such as
contact details, partnerships or how to engage), the query CAN be answered: choose FACTUAL_LOOKUP, never
OUT_OF_SCOPE.

Respond ONLY with a valid JSON object:
{{"intent": "<one of the 8 types>", "confidence": <0.0-1.0>, "reasoning": "<one sentence>"}}
"""

def _semantic_fallback_classify(
    query: str,
    evidence_package: "EvidencePackage",
) -> IntentClassification:
    """
    Calls Gemini for intent classification when rule-based confidence is low.
    Returns a fallback classification if Gemini is unavailable.
    """
    industries_in_pkg: List[str] = list({
        item.industry for item in evidence_package.items if item.industry
    }) or ["unknown"]

    # Default safe fallback
    default = IntentClassification(
        intent=IntentType.USE_CASE_DISCOVERY,
        confidence=0.50,
        source="fallback",
        reasoning="No rule matched; defaulting to USE_CASE_DISCOVERY.",
    )

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return default

    try:
        from src.utils.gemini_client import get_gemini_client
        client = get_gemini_client()

        prompt = _SEMANTIC_FALLBACK_PROMPT_TMPL.format(
            query=query,
            industries=", ".join(industries_in_pkg),
            sections="; ".join(dict.fromkeys(
                f"{(i.document_title or '')[:50]} / {(getattr(i, 'section', '') or '')[:50]} / {' '.join((i.content or '').split())[:90]}"
                for i in evidence_package.items[:12]
            )) or "none",
        )
        from src.config import cfg
        from src.utils.gemini_client import thinking_kwargs
        resp = client.models.generate_content(
            model=cfg.UTILITY_MODEL,
            contents=prompt,
            config={"temperature": 0.0, **thinking_kwargs(cfg.UTILITY_MODEL)},        # a classification: same input, same answer
        )
        raw = resp.text.strip()
        if raw.startswith("```"):
            # Strip fenced code block if present
            raw = "\n".join(
                line for line in raw.split("\n")
                if not line.strip().startswith("```")
            )
        parsed = json.loads(raw)
        intent_str = parsed.get("intent", "").strip().upper()
        intent_enum = IntentType[intent_str] if intent_str in IntentType.__members__ else IntentType.USE_CASE_DISCOVERY
        return IntentClassification(
            intent=intent_enum,
            confidence=float(parsed.get("confidence", 0.60)),
            source="semantic_llm",
            reasoning=parsed.get("reasoning", ""),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[intent_classifier] Semantic fallback failed: {exc}")
        return default


# ── Public API ────────────────────────────────────────────────────────────────

def classify_intent(
    query: str,
    evidence_package: "EvidencePackage",
    semantic_fallback_threshold: float = 0.70,
    knowledge_type: str = "",
) -> IntentClassification:
    """
    Classify the intent of `query` given the available evidence package.

    Deterministic for identical (query, evidence_package.final_count, knowledge_type) inputs.

    Args:
        query: The user's raw query string.
        evidence_package: Phase 5 EvidencePackage (must be already retrieved).
        semantic_fallback_threshold: Confidence below which the LLM fallback is invoked.
        knowledge_type: Optional knowledge type hint from RetrievalPlan (e.g. "sales_enablement").
                        Acts as a high-confidence override when set.

    Returns:
        IntentClassification with intent, confidence, source, and reasoning.
    """
    result = _rule_based_classify(query, evidence_package, knowledge_type=knowledge_type)

    if result is None or result.confidence < semantic_fallback_threshold:
        result = _semantic_fallback_classify(query, evidence_package)

    return result
