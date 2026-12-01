"""
src/retrieval/query_director.py

Intelligent Retrieval Director & Scope-Aware Planning Agent
=============================================================
Understands natural language intent, resolves industry scope,
and produces a structured RetrievalPlan containing:
  - intent (USE_CASE_DISCOVERY, FACTUAL_LOOKUP, COMPARISON, CROSS_DOMAIN_SYNTHESIS, etc.)
  - retrieval_mode (FILTERED_LIST, SEMANTIC, COMPARISON, SYNTHESIS, BROAD_DISCOVERY)
  - target_industries (canonical list e.g. ["Manufacturing"])
  - document_types
  - completeness_required (True for 'fetch all', 'list all', etc.)
  - semantic_query & structured_filters
  - search_queries for semantic ranking
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from src.retrieval.industry_loader import auto_alias, live_industries


# ── Supported Retrieval Modes ──────────────────────────────────────────────────

class RetrievalMode(str, Enum):
    FILTERED_LIST   = "FILTERED_LIST"    # Complete enumerated list for an explicit scope
    SEMANTIC        = "SEMANTIC"         # Semantic top-N similarity retrieval
    COMPARISON      = "COMPARISON"       # Multi-industry / multi-product comparative retrieval
    SYNTHESIS       = "SYNTHESIS"        # Cross-domain capability transfer / new idea synthesis
    BROAD_DISCOVERY = "BROAD_DISCOVERY"  # Unscoped / broad capability exploration


# ── Knowledge Type Hints (semantic, not structural) ────────────────────────────
# These are soft hints for generation; retrieval always uses Qdrant dynamic scoring.
# ""  = unspecified (default — no hint applied)
_KNOWLEDGE_TYPES = {
    "use_cases":       "use_cases",         # list/discover case studies
    "capabilities":    "capabilities",      # what does Econz offer / do
    "technical":       "technical",         # technologies, architecture, stack
    "sales_enablement":"sales_enablement",  # pitch, outreach, talking points
    "synthesis":       "synthesis",         # cross-domain application
}


# ── Canonical Direct KB Industries Catalogue ───────────────────────────────────

# ---------------------------------------------------------------------------
# CANONICAL_KB_INDUSTRIES — backward-compat shim.
# Tests and other modules that import this name still work.
# At runtime this always delegates to industry_loader.live_industries() so
# newly ingested industries are visible without a redeploy.
# ---------------------------------------------------------------------------
class _DynamicIndustryList(list):
    """A list subclass that reloads from Qdrant each time it is iterated."""

    def __iter__(self):  # type: ignore[override]
        return iter(live_industries())

    def __contains__(self, item: object) -> bool:
        return item in live_industries()

    def __len__(self) -> int:
        return len(live_industries())


CANONICAL_KB_INDUSTRIES: List[str] = _DynamicIndustryList()  # type: ignore[assignment]

_INDUSTRY_ALIASES: Dict[str, List[str]] = {
    "Gemini Enterprise": [
        "gemini enterprise", "gemini enterprise adoption guide",
    ],
    "Human Resource Management Hrm": [
        "human resource management", "human resources", "hrm", "hr recruitment",
        "recruitment agent", "talent acquisition",
    ],
    "BFSI": [
        "bfsi", "bank", "banking", "financial services", "finance", "payment",
        "payments", "neobank", "digital bank", "remittance", "treasury", "capital market",
    ],
    "Digital Native": [
        "digital native", "digital-native", "saas", "tech startup", "scale-up",
        "high-scale", "platform business",
    ],
    "Healthcare": [
        "healthcare", "health", "hospital", "hospitals", "clinic", "clinics",
        "patient", "patients", "medical", "physician", "nursing", "icu", "ehr", "clinical",
    ],
    "IT/ITES": [
        "it/ites", "it_ites", "it-ites", "it services", "ites", "bpo",
        "system integration", "system integrator", "managed services",
    ],
    "Manufacturing": [
        "manufacturing", "factory", "factories", "plant", "plants", "assembly line",
        "production line", "shop floor", "industrial", "industrial manufacturing",
    ],
    "NBFC": [
        "nbfc", "non-banking", "non-banking financial", "microfinance", "loan origination",
        "credit appraisal",
    ],
    "Pharmaceuticals & Life Sciences": [
        "pharmaceuticals & life sciences", "pharma", "pharmaceutical", "pharmaceuticals",
        "life sciences", "clinical trial", "clinical trials", "drug discovery",
    ],
    "Retail & E-commerce": [
        "retail & e-commerce", "retail", "ecommerce", "e-commerce", "store", "stores",
        "merchandising", "omnichannel", "point of sale", "pos",
    ],
    "Cloud": [
        "cloud", "google cloud", "gcp", "google cloud platform",
    ],
    "Google Workspace": [
        "google workspace", "workspace", "gmail", "drive", "meet", "docs", "sheets",
        "g suite", "gsuite",
    ],
    # Additional indexed industries
    "AI & GenAI": [
        "ai & genai", "generative ai", "gen ai", "genai", "vertex ai", "gemini",
    ],
    "Fintech": [
        "fintech", "financial technology", "insurtech", "wealthtech", "regtech",
        "open banking", "payments platform", "embedded finance", "digital payments",
    ],
    "Cross Industry": [
        "cross industry", "cross-industry", "horizontal", "multi-industry",
        "all industries", "industry agnostic", "universal",
    ],
}


def normalize_industry_name(raw_text: str) -> Optional[str]:
    """
    Normalize user industry wording / alias to canonical KB industry name.

    Priority:
    1. Exact case-insensitive match against live Qdrant industries.
    2. Static alias table (_INDUSTRY_ALIASES).
    3. Auto-generated slug aliases for any industry returned by live_industries()
       that is NOT already in _INDUSTRY_ALIASES (covers newly added industries
       without requiring a code change or redeploy).

    Returns canonical string or None.
    """
    if not raw_text:
        return None
    text_lower = raw_text.lower().strip()

    # 1. Exact match against live industries
    for ind in live_industries():
        if ind.lower() == text_lower:
            return ind

    # 2. Static alias table
    for canonical, aliases in _INDUSTRY_ALIASES.items():
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", text_lower):
                return canonical

    # 3. Dynamic slug matching for industries not in the static alias dict
    static_known = set(_INDUSTRY_ALIASES.keys())
    for ind in live_industries():
        if ind in static_known:
            continue  # already handled above
        for slug in auto_alias(ind):
            if re.search(rf"\b{re.escape(slug.lower())}\b", text_lower):
                return ind

    return None


def extract_all_target_industries(text: str) -> List[str]:
    """
    Extract all matching canonical KB industries from query text.

    Checks static aliases first (ordered, deterministic), then auto-aliases
    for any dynamically loaded industry not covered by the static dict.
    """
    found: List[str] = []
    text_lower = text.lower()

    # Static aliases (preserves ordering)
    for canonical, aliases in _INDUSTRY_ALIASES.items():
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", text_lower):
                if canonical not in found:
                    found.append(canonical)
                break

    # Dynamic industries not in the static alias dict
    static_known = set(_INDUSTRY_ALIASES.keys())
    for ind in live_industries():
        if ind in static_known or ind in found:
            continue
        for slug in auto_alias(ind):
            if re.search(rf"\b{re.escape(slug.lower())}\b", text_lower):
                found.append(ind)
                break

    return found


# ── Completeness / List Intent Detection ───────────────────────────────────────

_COMPLETENESS_PATTERNS = re.compile(
    r"\b("
    r"fetch\s+all|list\s+all|show\s+(me\s+)?all|find\s+all|retrieve\s+all|give\s+me\s+all|"
    r"get\s+all|all\s+the\s+cases|all\s+cases|all\s+use\s*cases|list\s+(the\s+)?cases|"
    r"what\s+cases\s+exist|show\s+me\s+(the\s+)?cases|show\s+(all\s+)?cases|"
    r"list\s+(all\s+)?use\s*cases|find\s+(the\s+)?cases|find\s+all\s+use\s*cases|"
    r"enumerate|catalogue|every\s+case|all\s+documents|"
    # Natural "what X exist / are there / are available" phrasing
    r"what\s+(documented\s+)?use\s*cases\s+(exist|are\s+there|are\s+available|do\s+(we|you)\s+have)|"
    r"documented\s+use\s*cases|what\s+use\s*cases\s+exist|"
    r"use\s*cases\s+(that\s+exist|currently\s+(in|on)|available\s+for)"
    r")\b",
    re.I,
)

_COMPARISON_PATTERNS = re.compile(
    r"\b(compare|versus|vs\.?|difference between|pros and cons|trade.?offs?)\b",
    re.I,
)

_SYNTHESIS_PATTERNS = re.compile(
    r"\b(how\s+(could|can|would)\s+.*apply\s+to|apply\s+.*to|adapt\s+.*to|"
    r"cross[- ]domain|new\s+use\s*case\s+for|leverage\s+.*for|"
    r"propose.*for|suggest.*for|opportunity.*for|"
    r"explore.*(?:opportunity|application)|ideate|brainstorm|"
    r"extend.*capabilit(?:y|ies)\s+to|bring.*(?:to|into)|"
    r"design\s+a\s+solution|design.*solution\s+for|"
    r"explore\s+use\s+cases\s+for|apply.*capabilities|build\s+a\s+solution)\b",
    re.I,
)

# Synthesis-intent verbs only (for use in cross-domain detection when no known KB industry).
# Separate from _SYNTHESIS_PATTERNS to keep the broader pattern readable.
_SYNTHESIS_VERB_ONLY = re.compile(
    r"\b(adapt|apply|propose|ideate|brainstorm|leverage|explore|extend|design|create)\b",
    re.I,
)

_PITCH_PATTERNS = re.compile(
    r"\b(how\s+(should|do|can|could|would)\s+(i|we|you)\s+pitch|"
    r"pitch\s+to|how\s+to\s+pitch|how\s+to\s+sell|"
    r"sales\s+(approach|narrative|strategy|angle|play|enablement)|"
    r"talking\s+points|pitch\s+(deck|script|narrative)|"
    r"prepare.*pitch|pitch.*prospect|outreach.*to|approach\s+a\s+prospect)\b",
    re.I,
)

# Non-KB target domains — if these appear as the synthesis TARGET, the query is
# CROSS_DOMAIN_SYNTHESIS even if a KB source industry is also mentioned.
_NON_KB_TARGET_DOMAINS: List[str] = [
    "airport", "airports", "aviation", "airline", "airlines",
    "construction", "mining", "energy", "utilities", "utility", "oil gas", "oil & gas",
    "education", "university", "universities", "government", "public sector",
    "telecom", "telecommunications", "telco",
    "hospitality", "hotel", "hotels", "logistics", "transportation",
    "agriculture", "real estate", "media", "entertainment",
]


def _has_non_kb_target(text: str) -> bool:
    """Return True if the query references a non-KB synthesis target domain."""
    text_lower = text.lower()
    return any(
        re.search(rf"\b{re.escape(d)}\b", text_lower)
        for d in _NON_KB_TARGET_DOMAINS
    )


def _derive_search_queries(
    query: str,
    industries: List[str],
    knowledge_type: str,
    target_domain: str = "",
) -> List[str]:
    """
    Derive 2–4 meaningful search sub-queries from the actual query and intent.
    Always includes the user's specific query as the primary search anchor.

    For synthesis requests, `target_domain` is used as a labelling hint in
    the search queries without becoming a restrictive filter on retrieval.
    """
    clean_query = re.sub(
        r"\b(create|generate|make|build|draft|prepare|write|give me|a|an|the|document|ppt|presentation|deck|email|pitch|one[- ]pager|use[- ]cases?)\b",
        "", query, flags=re.I
    ).strip(" ,.-?")
    search_topic = clean_query if len(clean_query) >= 4 else query

    queries: List[str] = [query]
    if search_topic != query:
        queries.append(search_topic)

    ind_str = industries[0] if industries else ""
    if ind_str and ind_str.lower() not in search_topic.lower():
        queries.append(f"{ind_str} {search_topic}")

    if knowledge_type == "use_cases":
        if ind_str:
            queries.extend([
                f"{ind_str} {search_topic} case studies client implementations",
                f"{ind_str} {search_topic} solutions deployments",
            ])
        else:
            queries.append(f"{search_topic} client case studies implementations")
    elif knowledge_type == "capabilities":
        if ind_str:
            queries.extend([
                f"Econz {ind_str} {search_topic} capabilities offerings",
                f"{ind_str} {search_topic} Google Cloud solutions",
            ])
        else:
            queries.append(f"Econz {search_topic} capabilities overview")
    elif knowledge_type == "technical":
        if ind_str:
            queries.extend([
                f"{ind_str} {search_topic} technical architecture Google Cloud",
                f"{ind_str} {search_topic} technology stack",
            ])
        else:
            queries.append(f"{search_topic} technical architecture Google Cloud platform")
    elif knowledge_type == "sales_enablement":
        if ind_str:
            queries.extend([
                f"Econz {ind_str} {search_topic} pitch value proposition",
                f"{ind_str} {search_topic} business challenges pain points",
            ])
        else:
            queries.append(f"Econz {search_topic} sales pitch value proposition")
    elif knowledge_type == "synthesis":
        # For synthesis, search broadly across all KB capabilities.
        # Include the target_domain as a contextual hint in one sub-query,
        # but the other sub-queries remain domain-agnostic so that source-KB
        # evidence from all industries is surfaced.
        queries.extend([
            f"Econz enterprise capabilities solutions {search_topic}",
            f"Econz AI analytics automation Google Cloud {search_topic}",
        ])
        if target_domain:
            # One query anchored to the target domain to help semantic ranking
            # surface the most relevant transferable capabilities.
            queries.append(
                f"Econz capabilities applicable to {target_domain} operations"
            )
    else:
        if ind_str:
            queries.append(f"{ind_str} Econz {search_topic} capabilities")

    return _sanitize_queries(queries)


def detect_completeness_intent(query: str) -> bool:
    """Return True if the user asks for a complete list or enumeration."""
    return bool(_COMPLETENESS_PATTERNS.search(query))


# "Give me the use cases on X", "what are the use cases for X", "X use cases", "tell me the X use
# cases" ask for the SAME thing as "list all the use cases for X": the set of use cases for an
# industry. Treating only the literal word "all" as an enumeration meant two phrasings of one
# question took different retrieval paths and returned different evidence.
_USE_CASE_ENUMERATION_PATTERNS = re.compile(
    r"\b("
    r"(give|show|tell|get|fetch|find|list|share|provide|explain)\s+(me\s+)?(the\s+|all\s+|any\s+|some\s+)?([\w&/-]+\s+){0,3}use\s*cases"
    r"|what\s+(are|is|were)\s+(the\s+)?([\w&/-]+\s+){0,3}use\s*cases"
    r"|which\s+([\w&/-]+\s+){0,2}use\s*cases"
    r"|use\s*cases\s+(for|on|in|of|around|within|related\s+to|across|covering)\b"
    r"|[\w&/-]+\s+(industry\s+)?use\s*cases\b"
    r")",
    re.I,
)


def detect_use_case_enumeration(query: str) -> bool:
    """True when the user is asking for the use cases of a scope (not a pitch, comparison, etc.)."""
    return bool(_USE_CASE_ENUMERATION_PATTERNS.search(query or ""))


# Question about Econz itself; the understanding layer rewrites it to this canonical topic.
COMPANY_OVERVIEW_TOPIC = "Econz company overview, capabilities and services"


# ── Data Model ─────────────────────────────────────────────────────────────────

@dataclass
class RetrievalPlan:
    intent: str                                  # "USE_CASE_DISCOVERY", "FACTUAL_LOOKUP", "COMPARISON", "CROSS_DOMAIN_SYNTHESIS", "RECOMMENDATION", etc.
    retrieval_mode: str                          # "FILTERED_LIST" | "SEMANTIC" | "COMPARISON" | "SYNTHESIS" | "BROAD_DISCOVERY"
    target_industries: List[str]                 # Canonical industries e.g. ["Manufacturing"]
    document_types: List[str] = field(default_factory=list) # e.g. ["use-cases"]
    completeness_required: bool = False          # True for "fetch all", "list all", etc.
    semantic_query: str = ""                     # Standalone semantic query
    structured_filters: Dict[str, Any] = field(default_factory=dict) # e.g. {"industry": "Manufacturing"}
    search_queries: List[str] = field(default_factory=list) # 2-4 semantic search sub-queries
    required_capabilities: List[str] = field(default_factory=list)
    is_synthesis_needed: bool = False
    knowledge_type: str = ""                     # soft hint: "use_cases"|"capabilities"|"technical"|"sales_enablement"|"synthesis"|""  
    rationale: str = ""
    source: str = "llm"                          # "llm" | "rules" | "fallback"
    latency_ms: float = 0.0
    # Human-readable label for the requested target domain in synthesis requests.
    # E.g. "airport operations". Empty string for direct factual queries.
    # Never used as a retrieval filter - only for proposal labelling.
    target_domain: str = ""
    # Deliverable-intent gate (Section 1) — added by classify_deliverable_intent()
    # Default is NONE so all plain Q&A queries are unaffected.
    deliverable_intent: Any = field(default=None)  # DeliverableIntent | None

    # Backwards compatibility fields
    @property
    def target_industry(self) -> Optional[str]:
        return self.target_industries[0] if self.target_industries else None

    @property
    def search_mode(self) -> str:
        if self.retrieval_mode == RetrievalMode.FILTERED_LIST.value:
            return "DIRECT_DOMAIN"
        if self.retrieval_mode == RetrievalMode.SYNTHESIS.value:
            return "CROSS_DOMAIN"
        if self.retrieval_mode == RetrievalMode.BROAD_DISCOVERY.value:
            return "BROAD"
        return "DIRECT_DOMAIN"


# ── System Prompt for LLM Planner ─────────────────────────────────────────────

_DIRECTOR_SYSTEM_PROMPT = """\
You are a Retrieval Planning Agent for the Econz B2B Sales Intelligence RAG system.

Your job: given a user's natural language query, output a JSON RetrievalPlan that defines the exact retrieval mode, target industries, and semantic queries.

## ECONZ KNOWLEDGE BASE INDUSTRIES (DIRECT CASES EXIST):
- BFSI (Banking, Financial Services, Payments, Fintech, Fraud Detection, KYC/AML)
- Digital Native (SaaS, Tech Startups, High-scale platforms)
- Healthcare (Hospitals, Clinical Workflows, Patient Operations, EHR)
- IT/ITES (IT Services, BPO, System Integrators, DevOps Migration)
- Manufacturing (Factories, Plants, Production Lines, Industrial Automation, Predictive Maintenance)
- NBFC (Non-Banking Finance, Microfinance, Loan Origination)
- Pharmaceuticals & Life Sciences (Pharma, Clinical Trials, Regulatory Filings)
- Retail & E-commerce (Stores, Merchandising, Omnichannel, Inventory Forecasting)
- Cloud (Google Cloud, GCP Migration, Infrastructure Modernization, DevOps, Kubernetes)
- Google Workspace (Gmail, Drive, Meet, Collaboration, Enterprise Adoption)

## NON-LIBRARY DOMAINS (NO DIRECT CASES; SYNTHESIS REQUIRED):
- Airports, Aviation, Airlines
- Construction, Mining
- Energy, Utilities, Oil & Gas
- Education, Universities
- Government, Public Sector
- Telecommunications, Telco

## RULES:
1. Determine `retrieval_mode`:
   - `FILTERED_LIST`: User asks to fetch all, list, enumerate, or show existing cases for a specific domain (e.g. "fetch all the cases related to manufacturing").
   - `SEMANTIC`: User asks a specific factual or capability question about an industry (e.g. "what manufacturing capabilities does Econz have?").
   - `COMPARISON`: User asks to compare two or more industries or capabilities (e.g. "compare manufacturing and retail").
   - `SYNTHESIS`: User asks how capabilities apply to a NON-LIBRARY industry (e.g. "how could Econz capabilities apply to airports?").
   - `BROAD_DISCOVERY`: Broad unscoped exploration (e.g. "what can we pitch?", "overview of capabilities").

2. Set `completeness_required`: true if query asks for "all", "list all", "fetch all", "show me all", "what cases exist".
3. Set `target_industries`: List of canonical industry names matching the query (exact case from the list above).
4. Set `structured_filters`: {"industry": "<CanonicalIndustry>"} if exactly 1 direct industry is targeted.
5. Set `is_synthesis_needed`: true ONLY for cross-domain synthesis into non-library sectors.

Output ONLY valid JSON:
{
  "intent": "USE_CASE_DISCOVERY" | "FACTUAL_LOOKUP" | "COMPARISON" | "CROSS_DOMAIN_SYNTHESIS" | "BROAD_DISCOVERY",
  "retrieval_mode": "FILTERED_LIST" | "SEMANTIC" | "COMPARISON" | "SYNTHESIS" | "BROAD_DISCOVERY",
  "target_industries": ["Manufacturing"],
  "completeness_required": true | false,
  "structured_filters": {"industry": "Manufacturing"},
  "semantic_query": "<standalone search query>",
  "search_queries": ["<query 1>", "<query 2>"],
  "required_capabilities": ["<capability 1>"],
  "is_synthesis_needed": false,
  "rationale": "<one sentence>"
}
"""


def _sanitize_queries(queries: List[Any]) -> List[str]:
    seen = set()
    clean = []
    for q in queries:
        if isinstance(q, str) and q.strip() and q.strip() not in seen:
            seen.add(q.strip())
            clean.append(q.strip())
    return clean[:4]


# ── Rule-Based Deterministic Retrieval Planner ────────────────────────────────


def _extract_domain_hint(query: str) -> str:
    """
    Extract a best-effort target domain label from the query.
    Purely cosmetic - never used as a retrieval filter.
    """
    import re as _re2
    m = _re2.search(
        r"\b(?:apply|adapt|leverage|propose|extend|explore|bring|pitch)"
        r"(?:\s+\w+){0,4}\s+(?:to|for|in|into)\s+"
        r"([\w\s&/\-]{3,40}?)(?:\s*(?:industry|sector|space|market|domain|vertical)?\b|[?.\,]|$)",
        query, _re2.I,
    )
    if m:
        return m.group(1).strip().rstrip(" ,.")
    m = _re2.search(
        r"\bfor\s+(?:the\s+)?([\w\s&/\-]{3,30}?)(?:\s*(?:industry|sector)?\b|\s*[,?]|$)",
        query, _re2.I,
    )
    if m:
        candidate = m.group(1).strip()
        if normalize_industry_name(candidate) is None:
            return candidate
    return ""


def _is_unfamiliar_industry(text: str) -> bool:
    """
    Return True when the query appears to target a domain outside the KB.

    Two-tier detection (either is sufficient):
    1. Primary signal — synthesis verb present AND no known KB industry matched.
       This catches any domain not in our predefined lists (aquaculture, esports,
       maritime, space tech, etc.) when the user expresses an intent to adapt or
       apply capabilities.
    2. Secondary signal — a domain term from the extended hardcoded list is
       mentioned (even without a synthesis verb). Used for cases like
       "how does Econz support airports?" where 'apply' is implicit.

    NOTE: a query like "tell me about aquaculture" (no synthesis verb, no known
    KB industry) is NOT flagged here — it will fall through to the LLM planner
    which will handle it as a broad discovery or factual lookup.
    """
    known = extract_all_target_industries(text)

    # Primary: synthesis verb + no KB industry → treat as unfamiliar target
    if not known and _SYNTHESIS_VERB_ONLY.search(text):
        return True

    # Secondary: explicit domain-term list AND at least a weak support/application signal.
    # The weak signal catches implicit synthesis phrasing like "how does Econz support airports?"
    # but does NOT fire for purely informational queries like "tell me about aquaculture."
    # This preserves the rule: "do not classify every unfamiliar-industry query as synthesis."
    if known:
        return False  # known KB industry — not unfamiliar
    domain_ctx = re.search(
        r"\b(?:airport|airports|airline|airlines|aviation|construction|mining|energy|"
        r"utilities|utility|oil|gas|education|university|universities|government|"
        r"public\s+sector|telecom|telecommunications|telco|hospitality|hotels?|"
        r"agriculture|real\s+estate|media|entertainment|municipality|municipalities|"
        r"nonprofit|non-profit|defence|defense|maritime|shipping|automotive|"
        r"aquaculture|esports|space\s+tech|space\s+technology|renewables|"
        r"insurance|wealth\s+management|private\s+equity|venture|startup|startups)\b",
        text, re.I,
    )
    if not domain_ctx:
        return False
    # Require at least a weak application/support verb alongside the domain term.
    # Without this, "tell me about aquaculture" would wrongly trigger synthesis.
    _WEAK_APPLICATION_SIGNAL = re.compile(
        r"\b(support|serve|help|work\s+with|solution\s+for|use\s+case\s+for|"
        r"pitch|sell|applicable|relevant|fit|expand|opportunity|need|require|"
        r"how\s+(does|could|can|would|do)|what\s+can)\b",
        re.I,
    )
    return bool(_WEAK_APPLICATION_SIGNAL.search(text))




def _is_company_question(q: str) -> bool:
    """"What does Econz do?", "who is Econz", "what are your capabilities": about the company itself, not an industry."""
    try:
        from src.conversation.query_understanding_agent import _COMPANY_INFO_RE
    except Exception:
        return False
    if not _COMPANY_INFO_RE.search(q) or extract_all_target_industries(q):
        return False
    # "How could Econz capabilities apply to aquaculture?" is a question about something ELSE, planned by the usual path
    return len(q.split()) <= 9 and not re.search(r"\b(apply|applied|applies|for|to|in|across|within|help|helps|use|using|would|could|can)\b", q, re.I)


def plan_retrieval_rules(user_query: str) -> Optional[RetrievalPlan]:
    """
    Fast rule-based deterministic planner.
    Identifies clear list/enumeration, pitch, synthesis and industry queries with high precision.
    """
    q = user_query.strip()
    if not q:
        return None

    # 0. Company overview question: broad, unfiltered retrieval over the company documents.
    #    Deterministic — no planner LLM call is needed for it.
    if q.strip().lower() == COMPANY_OVERVIEW_TOPIC.lower() or _is_company_question(q):
        return RetrievalPlan(
            intent="BROAD_DISCOVERY",
            retrieval_mode=RetrievalMode.BROAD_DISCOVERY.value,
            target_industries=[],
            completeness_required=False,
            semantic_query=COMPANY_OVERVIEW_TOPIC,
            structured_filters={},
            search_queries=[
                "Econz company overview and what Econz does",
                "Econz Google Cloud partner capabilities and services",
                "Econz industries served and solution offerings",
            ],
            required_capabilities=[],
            is_synthesis_needed=False,
            knowledge_type="capabilities",
            rationale="Deterministic rule: question about Econz itself.",
            source="rules",
            latency_ms=0.0,
        )

    industries = extract_all_target_industries(q)
    is_comparison = bool(_COMPARISON_PATTERNS.search(q))
    is_synthesis = bool(_SYNTHESIS_PATTERNS.search(q))
    is_pitch = bool(_PITCH_PATTERNS.search(q))
    has_non_kb_target = _has_non_kb_target(q)
    # An enumeration request ("list all ...", but also "give me the use cases on ...") means the
    # complete set for the scope, unless the same sentence is really a comparison, a synthesis
    # across domains or a pitch request.
    is_completeness = detect_completeness_intent(q) or (
        detect_use_case_enumeration(q)
        and bool(industries)
        and not (is_comparison or is_synthesis or is_pitch or has_non_kb_target)
    )

    # 1. Explicit Filtered List Query (e.g. "fetch all the cases related to manufacturing")
    if industries and is_completeness:
        primary_ind = industries[0]
        sq = _derive_search_queries(q, [primary_ind], "use_cases")
        return RetrievalPlan(
            intent="USE_CASE_DISCOVERY",
            retrieval_mode=RetrievalMode.FILTERED_LIST.value,
            target_industries=[primary_ind],
            document_types=["use-cases", "case-study"],
            completeness_required=True,
            semantic_query=q,
            structured_filters={"industry": primary_ind},
            search_queries=sq,
            required_capabilities=[],
            is_synthesis_needed=False,
            knowledge_type="use_cases",
            rationale=f"Deterministic rule: list/completeness query targeting '{primary_ind}'.",
            source="rules",
            latency_ms=0.0,
        )

    # 2. Multi-industry Comparison — ONLY when explicit comparison intent is present
    has_explicit_comparison = is_comparison or (
        len(industries) >= 2 and bool(re.search(r"\b(vs\.?|versus|compared?\s+to|difference\s+between|between\s+\w+\s+and)\b", q, re.I))
    )
    if has_explicit_comparison:
        sq = [
            f"{ind} capabilities solutions case studies" for ind in industries[:3]
        ] if industries else [q]
        return RetrievalPlan(
            intent="COMPARISON",
            retrieval_mode=RetrievalMode.COMPARISON.value,
            target_industries=industries,
            completeness_required=False,
            semantic_query=q if q else f"Compare {', '.join(industries) if industries else 'domains'} capabilities",
            structured_filters={},
            search_queries=_sanitize_queries(sq),
            required_capabilities=[],
            is_synthesis_needed=False,
            knowledge_type="use_cases",
            rationale=f"Deterministic rule: comparison query for {industries}.",
            source="rules",
            latency_ms=0.0,
        )

    # 3. Cross-Domain Synthesis
    #    Fires when:
    #      (a) synthesis pattern detected AND no KB industry found (primary: verb-based detection)
    #      (b) synthesis pattern detected AND a non-KB target domain is in the query
    #          (e.g. "how could manufacturing capabilities apply to airports")
    #      (c) an unfamiliar domain term is detected even without explicit synthesis verb
    #          (secondary: hardcoded-domain-list detection)
    #      (d) synthesis pattern detected AND source KB industry is known but a DISTINCT
    #          secondary target domain also appears in the query
    #          (e.g. "how could our fintech capabilities apply to insurance companies?")
    #
    #    IMPORTANT: a pure informational query about an unfamiliar domain without
    #    synthesis verbs (e.g. "tell me about aquaculture") falls through here
    #    (is_synthesis=False, _is_unfamiliar_target via verb-only path=False)
    #    and is handled by the LLM planner as a broad discovery.
    _is_unfamiliar_target = _is_unfamiliar_industry(q)

    # (d) Detect a secondary target domain in cross-industry adaptation queries.
    # Check if any domain-list term appears that is NOT already one of the source KB industries.
    _DOMAIN_TERMS_RE = re.compile(
        r"\b(airport|airports|airline|airlines|aviation|construction|mining|energy|"
        r"utilities|utility|oil|gas|education|university|universities|government|"
        r"public\s+sector|telecom|telecommunications|telco|hospitality|hotels?|"
        r"agriculture|real\s+estate|media|entertainment|municipality|municipalities|"
        r"nonprofit|non-profit|defence|defense|maritime|shipping|automotive|"
        r"aquaculture|esports|space\s+tech|space\s+technology|renewables|"
        r"insurance|wealth\s+management|private\s+equity|venture|startup|startups)\b",
        re.I,
    )
    _secondary_domain_terms = [
        m.group(0).lower() for m in _DOMAIN_TERMS_RE.finditer(q)
    ]
    _known_industries_lower = [ind.lower() for ind in industries]
    _has_secondary_target = (
        is_synthesis
        and bool(industries)
        and (
            # Case A: a domain-list term appears that differs from the source KB industry
            any(
                term not in " ".join(_known_industries_lower)
                for term in _secondary_domain_terms
            )
            # Case B: 2+ distinct KB industries in query with synthesis verb
            # (e.g. "Apply banking solutions to healthcare workflows")
            or len(industries) >= 2
        )
    )

    _is_synthesis_request = (
        is_synthesis
        or (has_non_kb_target and not is_completeness)
        or (_is_unfamiliar_target and not is_completeness and not is_comparison)
        or (_has_secondary_target and not is_completeness and not is_comparison)
    )
    if _is_synthesis_request and (not industries or has_non_kb_target or _is_unfamiliar_target or _has_secondary_target):
        # The KB source industries are used for retrieval; no industry filter on Qdrant.
        # target_domain is extracted purely for proposal labelling — never used as a filter.
        domain_hint = _extract_domain_hint(q)
        sq = _derive_search_queries(q, [], "synthesis", target_domain=domain_hint)
        return RetrievalPlan(
            intent="CROSS_DOMAIN_SYNTHESIS",
            retrieval_mode=RetrievalMode.SYNTHESIS.value,
            target_industries=industries,    # source KB industries (for retrieval context)
            target_domain=domain_hint,       # human-readable target domain label (never a filter)
            completeness_required=False,
            semantic_query=q,
            structured_filters={},            # no industry filter — retrieve broadly
            search_queries=sq,
            required_capabilities=[],
            is_synthesis_needed=True,
            knowledge_type="synthesis",
            rationale=(
                f"cross-domain synthesis "
                f"(unfamiliar={_is_unfamiliar_target}, non_kb={has_non_kb_target}, "
                f"synthesis_pattern={is_synthesis}, secondary_target={_has_secondary_target}). "
                f"Target domain: '{domain_hint or q[:40]}'."  # noqa: E501
            ),
            source="rules",
            latency_ms=0.0,
        )


    # 4. Sales pitch / enablement query with a direct industry
    if is_pitch and len(industries) >= 1:
        primary_ind = industries[0]
        sq = _derive_search_queries(q, [primary_ind], "sales_enablement")
        return RetrievalPlan(
            intent="RECOMMENDATION",
            retrieval_mode=RetrievalMode.SEMANTIC.value,
            target_industries=[primary_ind],
            completeness_required=False,
            semantic_query=q,
            structured_filters={"industry": primary_ind},
            search_queries=sq,
            required_capabilities=[],
            is_synthesis_needed=False,
            knowledge_type="sales_enablement",
            rationale=f"Deterministic rule: sales pitch/enablement query for '{primary_ind}'.",
            source="rules",
            latency_ms=0.0,
        )

    # 5. Specific Factual / Capability Query with a Direct Industry
    if len(industries) >= 1:
        primary_ind = industries[0]
        # Detect knowledge type from query vocabulary
        q_lower = q.lower()
        if re.search(r"\b(technolog|architect|stack|platform|infrastructure|api|system)\b", q_lower):
            ktype = "technical"
        elif re.search(r"\b(offer|provide|capabilit|solution|what.*do|what.*have|overview)\b", q_lower):
            ktype = "capabilities"
        elif re.search(r"\b(use case|case stud|example|scenario|deploy|implement|foundation|modernization)\b", q_lower):
            ktype = "use_cases"
        else:
            ktype = "capabilities"
        sq = _derive_search_queries(q, [primary_ind], ktype)
        return RetrievalPlan(
            intent="FACTUAL_LOOKUP",
            retrieval_mode=RetrievalMode.SEMANTIC.value,
            target_industries=[primary_ind],
            completeness_required=False,
            semantic_query=q,
            structured_filters={"industry": primary_ind},
            search_queries=sq,
            required_capabilities=[],
            is_synthesis_needed=False,
            knowledge_type=ktype,
            rationale=f"Deterministic rule: factual query (knowledge_type={ktype}) for '{primary_ind}'.",
            source="rules",
            latency_ms=0.0,
        )

    return None


# ── LLM Retrieval Planner ──────────────────────────────────────────────────────

class _DirectorSwitchedOff(Exception):
    """Raised to take the rule-based fallback when the model planner is switched off (not a failure)."""

def _call_director_llm(user_query: str) -> RetrievalPlan:
    from src.utils.gemini_client import get_gemini_client, thinking_kwargs

    t0 = time.perf_counter()
    from src.config import cfg as _cfg
    _model = _cfg.UTILITY_MODEL
    client = get_gemini_client()
    response = client.models.generate_content(
        model=_model,
        contents=f"USER_QUERY:\n{user_query}",
        config={
            "system_instruction": _DIRECTOR_SYSTEM_PROMPT,
            "response_mime_type": "application/json",
            # No temperature meant the model's default (1.0): the same question got different search queries, so different
            # evidence and a different scope-gate verdict from run to run (measured: 7 "none" and 3 "adjacent" in 10 runs).
            "temperature": 0.0,
            **thinking_kwargs(_model),
        },
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    raw = response.text.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    parsed = json.loads(raw)

    # Normalize parsed target industries
    raw_industries = parsed.get("target_industries", [])
    if isinstance(raw_industries, str):
        raw_industries = [raw_industries]
    normalized_industries = []
    for ind in raw_industries:
        norm = normalize_industry_name(ind)
        if norm and norm not in normalized_industries:
            normalized_industries.append(norm)

    retrieval_mode = parsed.get("retrieval_mode", "SEMANTIC")
    if retrieval_mode not in [m.value for m in RetrievalMode]:
        retrieval_mode = RetrievalMode.SEMANTIC.value

    completeness = bool(parsed.get("completeness_required", False)) or detect_completeness_intent(user_query)
    if completeness and normalized_industries:
        retrieval_mode = RetrievalMode.FILTERED_LIST.value

    structured_filters = parsed.get("structured_filters", {})
    if not structured_filters and len(normalized_industries) == 1:
        structured_filters = {"industry": normalized_industries[0]}

    # For SYNTHESIS: clear the industry filter so retrieval isn't scoped to a single industry
    if retrieval_mode == RetrievalMode.SYNTHESIS.value:
        structured_filters = {}

    # Post-processing guard: if the LLM returned SEMANTIC mode but the query
    # contains synthesis verbs AND the text has no known KB industry match AND
    # a domain that looks unfamiliar is present, upgrade to SYNTHESIS.
    # This catches cases where the LLM chose SEMANTIC for a legitimate synthesis
    # request (e.g. "apply our capabilities to maritime logistics").
    if (
        retrieval_mode == RetrievalMode.SEMANTIC.value
        and bool(_SYNTHESIS_PATTERNS.search(user_query))
        and not extract_all_target_industries(user_query)
        and _is_unfamiliar_industry(user_query)
    ):
        retrieval_mode = RetrievalMode.SYNTHESIS.value
        structured_filters = {}   # no industry filter for synthesis
        knowledge_type = "synthesis"
        print(
            "[query_director] LLM returned SEMANTIC for synthesis-like query; "
            "upgraded to SYNTHESIS mode."
        )

    knowledge_type = parsed.get("knowledge_type", "")
    if not knowledge_type:
        if completeness:
            knowledge_type = "use_cases"
        elif retrieval_mode == RetrievalMode.SYNTHESIS.value:
            knowledge_type = "synthesis"

    plan = RetrievalPlan(
        intent=parsed.get("intent", "USE_CASE_DISCOVERY" if completeness else "FACTUAL_LOOKUP"),
        retrieval_mode=retrieval_mode,
        target_industries=normalized_industries,
        document_types=parsed.get("document_types", []),
        completeness_required=completeness,
        semantic_query=parsed.get("semantic_query", user_query),
        structured_filters=structured_filters,
        search_queries=_sanitize_queries(parsed.get("search_queries", [user_query])),
        required_capabilities=parsed.get("required_capabilities", []),
        is_synthesis_needed=bool(parsed.get("is_synthesis_needed", False)),
        knowledge_type=knowledge_type,
        rationale=parsed.get("rationale", ""),
        source="llm",
        latency_ms=round(latency_ms, 1),
    )

    print(
        f"[query_director] LLM plan: intent={plan.intent} | mode={plan.retrieval_mode} | "
        f"industries={plan.target_industries} | completeness={plan.completeness_required} | "
        f"latency={plan.latency_ms:.0f}ms"
    )
    return plan


def direct_query(user_query: str) -> RetrievalPlan:
    """
    Main entry point for intelligent retrieval planning.
    1. Classify deliverable intent (Section 1) — cheap rule-based pass first.
    2. Try high-confidence deterministic retrieval rules (0ms latency).
    3. Fall back to Gemini 2.5 Flash for nuanced understanding.
    4. Safe broad fallback if LLM encounters an exception.
    """
    # ── Deliverable-intent classification (Section 1) ─────────────────────────
    # Runs first — rule-based, no LLM cost for clear cases.
    # Result is attached to the plan; defaults to NONE for all plain Q&A.
    try:
        from src.generation.content_agent.deliverable_classifier import classify_deliverable_intent
        deliverable_intent = classify_deliverable_intent(user_query)
    except Exception as exc:
        print(f"[query_director] Deliverable classifier failed ({exc}); defaulting to NONE.")
        from src.generation.content_agent.models import DeliverableIntent, DeliverableType
        deliverable_intent = DeliverableIntent(
            deliverable_type=DeliverableType.NONE,
            deliverable_confidence=0.0,
            clarification_needed=False,
        )

    if not user_query or not user_query.strip():
        return RetrievalPlan(
            intent="BROAD_DISCOVERY",
            retrieval_mode=RetrievalMode.BROAD_DISCOVERY.value,
            target_industries=[],
            completeness_required=False,
            semantic_query="Econz enterprise capabilities overview",
            search_queries=["Econz enterprise solutions and capabilities"],
            is_synthesis_needed=False,
            rationale="Empty query fallback",
            source="fallback",
            deliverable_intent=deliverable_intent,
        )

    # Step 2: Rule-based retrieval fast path
    rule_plan = plan_retrieval_rules(user_query)
    if rule_plan is not None:
        rule_plan.deliverable_intent = deliverable_intent
        print(
            f"[query_director] Rule plan: intent={rule_plan.intent} | mode={rule_plan.retrieval_mode} | "
            f"industries={rule_plan.target_industries} | completeness={rule_plan.completeness_required} | "
            f"deliverable={deliverable_intent.deliverable_type.value}"
        )
        return rule_plan

    # Step 3: LLM Planning Agent (DIRECTOR_LLM=false: skip it and use the rule-based plan below, one model call fewer)
    from src.config import cfg as _cfg
    try:
        if not _cfg.DIRECTOR_LLM:
            raise _DirectorSwitchedOff("DIRECTOR_LLM is off")
        llm_plan = _call_director_llm(user_query)
        llm_plan.deliverable_intent = deliverable_intent
        return llm_plan
    except Exception as exc:
        if not isinstance(exc, _DirectorSwitchedOff):
            print(f"[query_director] LLM director failed ({exc}), using fallback.")
        industries = extract_all_target_industries(user_query)
        is_comp = detect_completeness_intent(user_query)
        mode = RetrievalMode.FILTERED_LIST.value if (is_comp and industries) else RetrievalMode.SEMANTIC.value
        _is_synth_fb = (
            bool(_SYNTHESIS_PATTERNS.search(user_query))
            or _has_non_kb_target(user_query)
            or _is_unfamiliar_industry(user_query)
        )
        _domain_hint_fb = _extract_domain_hint(user_query) if _is_synth_fb else ""
        _mode_fb = RetrievalMode.SYNTHESIS.value if _is_synth_fb else mode
        _filters_fb = ({} if _is_synth_fb
                       else ({"industry": industries[0]} if len(industries) == 1 else {}))
        return RetrievalPlan(
            intent=("CROSS_DOMAIN_SYNTHESIS" if _is_synth_fb
                    else ("USE_CASE_DISCOVERY" if is_comp else "FACTUAL_LOOKUP")),
            retrieval_mode=_mode_fb,
            target_industries=industries,
            target_domain=_domain_hint_fb,
            completeness_required=is_comp,
            semantic_query=user_query,
            structured_filters=_filters_fb,
            search_queries=[user_query],
            is_synthesis_needed=_is_synth_fb,
            knowledge_type="synthesis" if _is_synth_fb else "",
            rationale=f"Fallback plan for {industries}",
            source="fallback",
            deliverable_intent=deliverable_intent,
        )


def plan_to_aspect_dict(plan: RetrievalPlan) -> Dict[str, str]:
    """Convert RetrievalPlan to aspect dictionary format."""
    aspects = {}
    for i, q in enumerate(plan.search_queries, 1):
        aspects[f"director_q{i}"] = q
    return aspects
