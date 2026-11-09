"""
src/generation/retrieval_router.py

LLM-backed router that classifies every GENERATE query into one of three
confidence tiers:

  MATCH          — A retrieved doc directly matches the request.
                   The existing grounded pipeline runs unchanged.

  TOPIC_COVERED  — No single doc matches, but 3+ docs in the DB share the
                   inferred vertical.  The system may confidently state
                   *patterns* that repeat across those docs, but may not
                   invent specific numbers, client names, or results.

  NO_MATCH       — The topic has little/no DB coverage.
                   Everything is unverified; label it heavily.

Design notes
────────────
• The router is intentionally cheap: it calls Gemini with a small,
  structured JSON-only prompt and returns in <1 s.
• A heuristic fallback runs if the LLM call fails, so the pipeline
  never blocks on a router error.
• infer_vertical() is used to pick the metadata filter for the separate
  TOPIC_CLUSTER pull that runs concurrently in pipeline.py.
"""

import json
import re
import os
from dataclasses import dataclass, field


# ── Data model ────────────────────────────────────────────────────────────────

VERTICAL_TAXONOMY = [
    "bfsi",
    "retail_banking",
    "fintech_startup",
    "credit_union",
    "insurance",
    "healthcare",
    "retail_ecommerce",
    "manufacturing",
    "pharmaceuticals_life_sciences",
    "digital_native",
    "it_ites",
    "nbfc",
    "government",
    "cloud",
    "google_workspace",
    "other",
]

@dataclass
class RetrievalVerdict:
    verdict: str                          # "MATCH" | "TOPIC_COVERED" | "NO_MATCH"
    best_doc_id: str | None               # top candidate doc, or None
    topic_cluster_doc_ids: list[str] = field(default_factory=list)
    topic_cluster_count: int = 0
    requested_vertical: str = "other"
    vertical_mismatch_detected: bool = False
    confidence: float = 0.0
    reasoning: str = ""
    # ── v3 audit fields (Option A: stored for observability) ──────────────────
    # Populated only on the LLM path; empty strings/lists on heuristic path.
    query_topic_summary: str = ""          # one-sentence summary of USER_REQUEST's core subject
    doc_topic_summaries: list[dict] = field(default_factory=list)  # [{"doc_id": ..., "topic_summary": ...}]


# ── Vertical normalization & inference ────────────────────────────────────────

def extract_requested_vertical(user_request: str) -> str:
    """
    Extract and normalize the buyer type/industry from the user request
    against VERTICAL_TAXONOMY.
    """
    q = user_request.lower()
    if any(k in q for k in ["nbfc", "non-banking", "microfinance"]):
        return "nbfc"
    if any(k in q for k in ["credit union", "cooperative", "co-op bank"]):
        return "credit_union"
    if any(k in q for k in ["bfsi"]):
        return "bfsi"
    if any(k in q for k in ["retail bank", "retail banking", "commercial bank", "tier-1 bank", "national bank", "community bank", "branch banking"]):
        return "retail_banking"
    if any(k in q for k in ["fintech", "neobank", "digital bank", "challenger bank", "payment gateway", "wallet app"]):
        return "fintech_startup"
    if any(k in q for k in ["insurance", "insurer", "underwriting", "policyholder", "claims processing", "actuarial"]):
        return "insurance"
    if any(k in q for k in ["hospital", "healthcare", "clinic", "health system", "medical", "surgical", "patient", "ehr"]):
        return "healthcare"
    if any(k in q for k in ["pharma", "pharmaceutical", "life sciences", "clinical trial", "drug"]):
        return "pharmaceuticals_life_sciences"
    if any(k in q for k in ["retail", "ecommerce", "e-commerce", "merchandising", "omnichannel"]):
        return "retail_ecommerce"
    if any(k in q for k in ["manufacturing", "factory", "plant", "assembly line", "shop floor", "industrial"]):
        return "manufacturing"
    if any(k in q for k in ["digital native", "saas", "tech startup", "scale-up"]):
        return "digital_native"
    if any(k in q for k in ["it/ites", "it service", "ites", "system integrator", "bpo"]):
        return "it_ites"
    if any(k in q for k in ["government", "public sector", "ministry", "agency", "federal", "municipal"]):
        return "government"
    if any(k in q for k in ["workspace", "gmail", "google workspace"]):
        return "google_workspace"
    if any(k in q for k in ["cloud", "gcp", "devops", "kubernetes"]):
        return "cloud"
    if any(k in q for k in ["bank", "banking"]):
        return "bfsi"
    return "other"


def extract_synthesis_target_domain(user_query: str) -> str | None:
    """
    Extract the target application domain from a SYNTHESIS query.
    Uses structural NLP patterns, NOT a lookup list of specific industries.
    """
    q = user_query.lower().strip()
    q_clean = re.sub(r"[?!.,;]+$", "", q)

    target_phrase_patterns = [
        # "improve/support/help/enhance/benefit/transform university operations"
        r"(?:improve|support|help|enhance|benefit|transform|assist)\s+([\w\s]{3,50}?)\s+(?:operations?|services?|workflows?|processes?|efficiency|performance)\b",
        # "with/to/for/in airport operations"
        r"(?:with|to|for|in|into)\s+(?:the\s+)?(?:context\s+of\s+)?([\w\s]{3,50}?)\s+(?:operations?|services?|workflows?|sector|industry|space|environment)\b",
        # "applied to / adapted to / extended to / deployed in / leveraged for / apply ... to education"
        r"(?:applied?\s+to|adapted?\s+to|extended?\s+to|deployed?\s+in|leveraged?\s+for|apply\s+.{0,40}\bto)\s+([\w\s]{3,50}?)(?:\s+operations?|\s+sector|\s+industry|\s+context|[.]|$)",
        # "do for airport / do for hospital"
        r"(?:what|where)\s+could\s+.{0,40}\bdo\s+for\s+([\w\s]{3,50}?)(?:\s+operations?|\s+sector|[.]|$)",
        # "support/help/enhance/benefit [target]"
        r"\b(?:support|help|enhance|benefit|transform|assist|improve)\s+([a-z\s]{3,30})(?:\s+operations?|\s+services?|\s+sector|\s+industry)?$",
        # "apply/adapt ... to [target]"
        r"\b(?:to|for|in)\s+([a-z]{3,30})(?:\s+operations?|\s+services?|\s+sector|\s+industry)?$",
    ]
    for pat in target_phrase_patterns:
        m = re.search(pat, q_clean)
        if m:
            phrase = m.group(1).strip()
            phrase = re.sub(r"^(?:the|a|an|our|their)\s+", "", phrase).strip()
            if len(phrase) >= 3 and phrase not in {"our", "the", "a", "an", "new", "different", "any", "econz", "capabilities", "capability"}:
                return phrase

    return None



def infer_doc_vertical(doc: dict) -> str:
    """
    Normalize a case study document's tagged buyer vertical against VERTICAL_TAXONOMY.
    """
    explicit = doc.get("doc_vertical")
    if explicit and explicit in VERTICAL_TAXONOMY:
        return explicit

    text_to_check = (
        doc.get("filename", "") + " " +
        doc.get("industry", "") + " " +
        doc.get("text", "")[:400]
    ).lower()

    if "nbfc" in text_to_check:
        return "nbfc"
    if any(k in text_to_check for k in ["bfsi", "credit union"]):
        return "bfsi"
    if any(k in text_to_check for k in ["retail bank", "tier-1 bank", "retail banking", "commercial bank"]):
        return "retail_banking"
    if any(k in text_to_check for k in ["fintech", "startup", "neobank", "payment gateway", "wallet"]):
        return "fintech_startup"
    if any(k in text_to_check for k in ["insurance", "insurer"]):
        return "insurance"
    if any(k in text_to_check for k in ["healthcare", "hospital", "clinical"]):
        return "healthcare"
    if any(k in text_to_check for k in ["pharma", "pharmaceutical", "life sciences"]):
        return "pharmaceuticals_life_sciences"
    if any(k in text_to_check for k in ["retail", "ecommerce", "e-commerce"]):
        return "retail_ecommerce"
    if any(k in text_to_check for k in ["manufacturing", "factory", "plant", "industrial"]):
        return "manufacturing"
    if any(k in text_to_check for k in ["digital native", "digital-native"]):
        return "digital_native"
    if any(k in text_to_check for k in ["it/ites", "it_ites", "it-ites"]):
        return "it_ites"
    if any(k in text_to_check for k in ["government", "public sector"]):
        return "government"

    # Default industry mapping
    ind = doc.get("industry", "").lower()
    if ind in ("fintech", "banking", "bfsi"):
        return "bfsi"
    if ind in ("healthcare", "hospital"):
        return "healthcare"
    if ind in ("retail", "ecommerce", "retail & e-commerce"):
        return "retail_ecommerce"
    if ind in ("manufacturing",):
        return "manufacturing"
    if ind in ("pharmaceuticals & life sciences", "pharma"):
        return "pharmaceuticals_life_sciences"
    if ind in ("digital native", "digital-native"):
        return "digital_native"
    if ind in ("it/ites", "it_ites"):
        return "it_ites"
    if ind in ("cloud",):
        return "cloud"
    if ind in ("google_workspace", "workspace"):
        return "google_workspace"

    return "other"


_VERTICAL_KEYWORDS: dict[str, list[str]] = {
    "fintech": [
        "fintech", "fraud", "kyc", "aml", "payment", "lending", "neobank", "wallet", "payment gateway",
    ],
    "bfsi": [
        "bfsi", "bank", "banking", "financial", "finance", "credit", "insurance", "capital market", "wealth",
        "trading", "remittance", "regtech", "compliance",
    ],
    "healthcare": [
        "health", "healthcare", "hospital", "clinic", "patient", "medical",
        "physician", "nursing", "icu", "ehr", "clinical", "hipaa",
    ],
    "retail_ecommerce": [
        "retail", "e-commerce", "ecommerce", "store", "merchandising", "omnichannel",
        "point of sale", "pos", "inventory forecasting", "recommendation engine",
    ],
    "manufacturing": [
        "manufacturing", "factory", "industrial", "assembly line", "plant",
        "production line", "shop floor", "iot", "predictive maintenance",
    ],
    "pharmaceuticals_life_sciences": [
        "pharma", "pharmaceutical", "pharmaceuticals", "life sciences",
        "clinical trial", "drug discovery", "regulatory filing",
    ],
    "digital_native": [
        "digital native", "saas", "tech startup", "scale-up", "high-scale",
    ],
    "it_ites": [
        "it/ites", "it services", "ites", "system integration", "devops migration",
    ],
    "nbfc": [
        "nbfc", "microfinance", "loan origination", "credit appraisal",
    ],
    "cloud": [
        "cloud", "migration", "modernization", "legacy", "infrastructure", "devops",
        "kubernetes", "serverless", "finops", "cost optimization", "multi-cloud",
        "disaster recovery", "observability", "ci/cd", "security posture",
    ],
    "ai_genai": [
        "ai", "genai", "llm", "machine learning", "ml", "rag", "knowledge assistant",
        "document processing", "generative", "chatbot", "copilot", "proposal",
        "tender", "rfp", "workflow agent", "analytics assistant",
    ],
    "google_workspace": [
        "workspace", "gmail", "drive", "meet", "google docs", "productivity",
        "collaboration", "adoption", "access governance", "identity", "meetings",
        "internal communications", "business process",
    ],
}


# Non-library industries: these are VALID target domains for cross-domain advisory
# but do NOT map to any of our 4 library verticals. When detected in query text,
# they override the majority-chunk tag so we don't falsely lock onto fintech.
NON_LIBRARY_INDUSTRIES: dict[str, list[str]] = {
    "logistics": ["logistic", "logistics", "supply chain", "warehouse", "freight", "transport", "shipping", "seaport", "fleet", "cargo", "last-mile"],
    "healthcare": ["health", "healthcare", "hospital", "clinic", "patient", "medical", "physician", "nursing", "icu", "ehr", "clinical"],
    "manufacturing": ["manufacturing", "factory", "industrial", "assembly line", "plant", "production line", "shop floor"],
    "retail": ["retail", "e-commerce", "ecommerce", "store", "merchandising", "omnichannel", "point of sale", "pos"],
    "education": ["education", "university", "school", "edtech", "campus", "student", "faculty", "academic"],
    "government": ["government", "public sector", "municipality", "civic", "ministry", "federal", "municipal"],
    "energy": ["energy", "utility", "utilities", "oil and gas", "power grid", "renewable", "solar", "wind farm"],
    "construction": ["construction", "mining", "site management", "building", "engineering", "contractor"],
    "automotive": ["automotive", "vehicle", "mobility", "fleet management", "car"],
    "telecom": ["telecom", "telecommunications", "telco", "carrier", "network operator"],
    "aviation": ["aviation", "airline", "airport", "flight", "runway", "ground handling"],
    "agriculture": ["agriculture", "farming", "agri", "crop", "farm management"],
}


def detect_non_library_target(user_request: str) -> str | None:
    """
    Detect if the user's query explicitly targets a non-library industry
    (logistics, healthcare, retail, manufacturing, etc.).

    Returns the detected industry label (e.g. "logistics") or None.
    Used to prevent infer_vertical() from defaulting to a library vertical
    (usually fintech) when the user is asking about a cross-domain application.
    """
    q = user_request.lower()
    for industry, keywords in NON_LIBRARY_INDUSTRIES.items():
        if any(kw in q for kw in keywords):
            return industry
    return None


def infer_vertical(
    user_request: str,
    retrieved_docs: list[dict],
) -> str | None:
    """
    Infer the most likely knowledge-base vertical for a user query.
    Strategy:
      1. Query-text keyword match first (prevents fintech bias when user asks
         about a non-library industry like logistics or healthcare).
      2. Majority industry tag from the top retrieved chunks.
      3. Return None if no vertical can be inferred.

    IMPORTANT: Step 1 now runs BEFORE step 2 to avoid the feedback loop where
    fintech-biased cosine retrieval makes infer_vertical() always return 'fintech'
    even for logistics/healthcare/etc. queries.
    """
    # 1. Keyword match against query text — runs FIRST to prevent chunk-majority bias
    query_lower = user_request.lower()
    for vertical, keywords in _VERTICAL_KEYWORDS.items():
        if any(kw in query_lower for kw in keywords):
            return vertical

    # 2. Majority tag from retrieved docs (only if query text gives no signal)
    if retrieved_docs:
        from collections import Counter
        industries = [d.get("industry", "") for d in retrieved_docs if d.get("industry")]
        if industries:
            top_industry, _ = Counter(industries).most_common(1)[0]
            if top_industry:
                return top_industry

    return None


# ── Router system prompt (v3 — fixes industry/topic conflation bug) ─────────────
#
# Bug in v2: the payload sent a field called "topic" that was actually the coarse
# industry tag (e.g. "fintech"). The model treated industry-match as topic-match,
# producing false MATCHes when two docs shared an industry but addressed completely
# different problems (e.g. fraud detection vs. general data governance).
#
# v3 fixes this two ways:
#   1. The field is renamed "industry" in the payload — honest about what it is.
#   2. The model must derive the actual topic from the snippet text, and output
#      its per-doc and per-query topic summaries in the JSON so the comparison
#      is auditable, not an invisible internal guess.

_ROUTER_SYSTEM_PROMPT = (
    "You are a retrieval-quality classifier for a sales pitch-brief tool.\n\n"
    "You will be given:\n"
    "- USER_REQUEST: what the user asked for\n"
    "- REQUESTED_VERTICAL: the buyer type/industry extracted from USER_REQUEST, "
    "normalized against VERTICAL_TAXONOMY\n"
    "- RETRIEVED_DOCS: candidate case studies, each with an ID, title, industry (a coarse "
    "bucket like 'fintech' — NOT the specific subject matter), doc_vertical, and a snippet "
    "of the actual document text\n"
    "- TOPIC_CLUSTER_COUNT: how many documents share the same INDUSTRY bucket as the request "
    "(not topic — this only tells you depth within a broad category)\n\n"
    "CRITICAL: 'industry' is a coarse category (e.g. BFSI, Healthcare, Manufacturing, Retail, Cloud, etc.). "
    "It is NOT the topic. Two documents can share the same industry while addressing completely "
    "unrelated problems — e.g. 'real-time fraud detection' and 'general data governance for banks' "
    "are both 'fintech' but are NOT the same topic. You must never treat matching industry as "
    "evidence of topic overlap. The ONLY valid source of topic information is the actual snippet text.\n\n"
    "Your job: decide whether any retrieved document is a genuine, direct match — on BOTH topic "
    "(derived from snippet text) AND vertical — or whether this is a use case that isn't fully covered.\n\n"
    "Apply these checks in order:\n"
    "1. TOPIC EXTRACTION: for USER_REQUEST and for each doc's snippet, write a one-sentence summary "
    "of the core subject/problem being addressed (e.g. 'real-time transaction fraud scoring' vs. "
    "'general data quality and governance practices'). Do this before anything else.\n"
    "2. TOPIC CHECK: does any doc's extracted topic summary substantially overlap with the user's "
    "extracted topic summary? Overlapping industry does NOT count — only overlapping subject matter "
    "does. If no doc's topic overlaps at all, skip to NO_MATCH regardless of industry or vertical.\n"
    "3. VERTICAL CHECK (hard gate, independent of topic): does the doc's doc_vertical equal "
    "REQUESTED_VERTICAL? Strict equality against VERTICAL_TAXONOMY, not 'close enough.'\n"
    "   - Topic overlaps AND vertical matches → 'MATCH'.\n"
    "   - Topic overlaps but vertical does NOT match → never 'MATCH'. Continue to step 4.\n"
    "4. If not a MATCH, check TOPIC_CLUSTER_COUNT. If >= 3, classify as 'TOPIC_COVERED' — but note "
    "in your reasoning that this cluster count reflects industry depth, not confirmed topic depth. "
    "If under 3, or if step 2 found no topic overlap in ANY retrieved doc, classify as 'NO_MATCH'.\n\n"
    "A shared industry label must never substitute for a genuine topic match. A high retrieval score "
    "must never substitute for a genuine topic match. Do not be lenient just because something was "
    "retrieved — retrieval always returns its top-k regardless of quality.\n\n"
    "Output strict JSON only, no other text:\n"
    "{\n"
    '  "query_topic_summary": "<one sentence: the core subject of USER_REQUEST>",\n'
    '  "doc_topic_summaries": [{"doc_id": "<id>", "topic_summary": "<one sentence>"}],\n'
    '  "topic_overlap_found": true | false,\n'
    '  "verdict": "MATCH" | "TOPIC_COVERED" | "NO_MATCH",\n'
    '  "best_doc_id": "<id or null>",\n'
    '  "topic_cluster_doc_ids": ["<id>", ...] or [],\n'
    '  "requested_vertical": "<normalized vertical>",\n'
    '  "vertical_mismatch_detected": true | false,\n'
    '  "confidence": <0.0-1.0>,\n'
    '  "reasoning": "<one sentence, must explicitly state whether topic AND vertical both matched>"\n'
    "}\n\n"
    "VERTICAL_TAXONOMY:\n"
    '["retail_banking", "fintech_startup", "credit_union", "insurance", "healthcare", "government", "other"]'
)


# ── LLM router call ───────────────────────────────────────────────────────────

def route_retrieval_verdict(
    user_request: str,
    retrieved_docs: list[dict],
    topic_cluster_count: int,
    topic_cluster_doc_ids: list[str],
    match_confidence_threshold: float = 0.75,
) -> RetrievalVerdict:
    """
    Call the LLM router to classify query coverage.  Falls back to a fast
    heuristic if the LLM call fails, so the pipeline never blocks.

    Args:
        user_request:               The user's raw query.
        retrieved_docs:             Top-k chunks from the vector search (RETRIEVED_DOCS).
        topic_cluster_count:        Count of distinct docs in the inferred vertical.
        topic_cluster_doc_ids:      Doc IDs from the topic cluster pull.
        match_confidence_threshold: Minimum confidence to treat a verdict as MATCH.

    Returns:
        RetrievalVerdict with verdict, doc IDs, confidence, and reasoning.
    """
    try:
        return _call_llm_router(
            user_request=user_request,
            retrieved_docs=retrieved_docs,
            topic_cluster_count=topic_cluster_count,
            topic_cluster_doc_ids=topic_cluster_doc_ids,
            match_confidence_threshold=match_confidence_threshold,
        )
    except Exception as e:
        print(f"[retrieval_router] LLM router failed ({e}), using heuristic fallback.")
        return _heuristic_verdict(
            user_request=user_request,
            retrieved_docs=retrieved_docs,
            topic_cluster_count=topic_cluster_count,
            topic_cluster_doc_ids=topic_cluster_doc_ids,
        )


def _call_llm_router(
    user_request: str,
    retrieved_docs: list[dict],
    topic_cluster_count: int,
    topic_cluster_doc_ids: list[str],
    match_confidence_threshold: float,
) -> RetrievalVerdict:
    """Inner helper: builds the router prompt and calls Gemini."""
    from src.utils.gemini_client import get_gemini_client

    requested_vertical = extract_requested_vertical(user_request)

    # Build a compact representation of RETRIEVED_DOCS for the prompt with doc_vertical.
    # v3 fix: field renamed from "topic" to "industry" — honest about what this coarse
    # bucket actually is. The LLM must derive real topic from the snippet text instead.
    doc_snippets = []
    for doc in retrieved_docs[:8]:   # cap at 8 to keep prompt small
        d_score = doc.get("rerank_score")
        if d_score is None:
            d_score = doc.get("score", 0.0)
        if d_score is None:
            d_score = 0.0
        doc_snippets.append({
            "id":           doc.get("doc_id", ""),
            "title":        doc.get("filename", ""),
            "industry":     doc.get("industry", ""),      # renamed from "topic" — coarse bucket only
            "doc_vertical": infer_doc_vertical(doc),
            "score":        round(float(d_score), 3),
            "snippet":      (doc.get("text") or doc.get("content") or "")[:300].strip(),
        })

    user_prompt = (
        f"USER_REQUEST:\n{user_request}\n\n"
        f"REQUESTED_VERTICAL:\n{requested_vertical}\n\n"
        f"RETRIEVED_DOCS:\n{json.dumps(doc_snippets, indent=2)}\n\n"
        f"TOPIC_CLUSTER_COUNT:\n{topic_cluster_count}"
    )

    client   = get_gemini_client()
    response = client.models.generate_content(
        model=os.environ.get("GEMINI_GENERATION_MODEL", "gemini-2.5-flash"),
        contents=user_prompt,
        config={
            "system_instruction": _ROUTER_SYSTEM_PROMPT,
            "response_mime_type": "application/json",
        },
    )

    raw = response.text.strip()
    # Strip markdown fences if the model adds them despite instructions
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    parsed = json.loads(raw)

    verdict              = parsed.get("verdict", "NO_MATCH")
    best_doc_id          = parsed.get("best_doc_id")
    confidence           = float(parsed.get("confidence", 0.0))
    reasoning            = parsed.get("reasoning", "")
    req_vert_parsed      = parsed.get("requested_vertical", requested_vertical)
    vertical_mismatch    = bool(parsed.get("vertical_mismatch_detected", False))
    # v3 audit fields
    query_topic_summary  = parsed.get("query_topic_summary", "")
    doc_topic_summaries  = parsed.get("doc_topic_summaries", [])
    topic_overlap_found  = bool(parsed.get("topic_overlap_found", True))  # default True for backward compat

    # Hard gate: if the model found no topic overlap at all, it can never be MATCH or
    # TOPIC_COVERED based on topic alone — downgrade to NO_MATCH unless cluster is large.
    if not topic_overlap_found and verdict in ("MATCH", "TOPIC_COVERED"):
        verdict = "NO_MATCH"
        reasoning += " (Downgraded: no topic overlap found in any retrieved doc.)"

    # HARD GATE: If a vertical mismatch is detected, it can NEVER be MATCH
    if vertical_mismatch and verdict == "MATCH":
        verdict = "TOPIC_COVERED" if topic_cluster_count >= 3 else "NO_MATCH"
        reasoning += " (Downgraded: vertical mismatch hard gate applied.)"

    # Honour the confidence threshold: a low-confidence MATCH becomes TOPIC_COVERED
    if verdict == "MATCH" and confidence < match_confidence_threshold:
        if topic_cluster_count >= 3:
            verdict = "TOPIC_COVERED"
        else:
            verdict = "NO_MATCH"

    return RetrievalVerdict(
        verdict=verdict,
        best_doc_id=best_doc_id,
        topic_cluster_doc_ids=topic_cluster_doc_ids,
        topic_cluster_count=topic_cluster_count,
        requested_vertical=req_vert_parsed,
        vertical_mismatch_detected=vertical_mismatch,
        confidence=confidence,
        reasoning=reasoning,
        query_topic_summary=query_topic_summary,
        doc_topic_summaries=doc_topic_summaries,
    )


# ── Topic keyword overlap (heuristic topic proxy) ────────────────────────────

def _keyword_topic_overlap(
    user_request: str,
    doc: dict,
    min_shared_terms: int = 2,
) -> bool:
    """
    Deterministic topic proxy for the no-LLM path: extract meaningful (4+ char,
    non-stopword) terms from the query and check how many appear in the doc's
    own snippet text.  This is intentionally crude but catches the case where a
    query and doc share an industry but not a subject (e.g. "fraud" vs "data
    governance") — something raw retrieval score cannot guarantee on its own.

    Returns True when the query and doc share at least `min_shared_terms`
    meaningful terms, indicating plausible topic overlap.
    """
    stopwords = {
        "the", "a", "an", "for", "and", "or", "with", "how", "will", "them",
        "this", "that", "new", "use", "case", "help", "more", "wise", "wisely",
        "their", "from", "into", "than", "when", "what", "which", "have",
        "been", "were", "each", "such", "also", "over", "some", "they",
    }
    q_terms = {
        w for w in re.findall(r"[a-z]{4,}", user_request.lower())
        if w not in stopwords
    }
    doc_text = (doc.get("text", "") or "").lower()
    shared = [w for w in q_terms if w in doc_text]
    return len(shared) >= min_shared_terms


# ── Heuristic fallback (no LLM) ───────────────────────────────────────────────

def _heuristic_verdict(
    user_request: str = "",
    retrieved_docs: list[dict] = None,
    topic_cluster_count: int = 0,
    topic_cluster_doc_ids: list[str] = None,
) -> RetrievalVerdict:
    """
    Fast, deterministic verdict based purely on retrieval scores, vertical gate,
    and cluster size. Used when the LLM router call fails.
    """
    if retrieved_docs is None:
        retrieved_docs = []
    if topic_cluster_doc_ids is None:
        topic_cluster_doc_ids = []

    req_vertical = extract_requested_vertical(user_request) if user_request else "other"
    template_types = {"email_template", "persona_template", "template"}

    best_doc_id   = None
    best_score    = 0.0
    best_is_case  = False
    best_vertical = "other"

    if retrieved_docs:
        top = retrieved_docs[0]
        b_score = top.get("rerank_score")
        if b_score is None:
            b_score = top.get("score", 0.0)
        if b_score is None:
            b_score = 0.0
        best_score    = float(b_score)
        best_doc_id   = top.get("doc_id")
        best_is_case  = top.get("doc_type", "") not in template_types
        best_vertical = infer_doc_vertical(top)

    # Vertical gate check
    vertical_mismatch = False
    if req_vertical != "other" and best_vertical != "other" and req_vertical != best_vertical:
        vertical_mismatch = True

    # v3 heuristic fix: require keyword-level topic overlap in addition to score +
    # vertical match. Prevents MATCH on pure industry + score coincidence (the
    # production bug: "banks handle data more wisely" matching a fraud-detection doc).
    topic_overlap = _keyword_topic_overlap(user_request, top) if retrieved_docs else False

    if best_score >= 0.60 and best_is_case and not vertical_mismatch and topic_overlap:
        return RetrievalVerdict(
            verdict="MATCH",
            best_doc_id=best_doc_id,
            topic_cluster_doc_ids=topic_cluster_doc_ids,
            topic_cluster_count=topic_cluster_count,
            requested_vertical=req_vertical,
            vertical_mismatch_detected=False,
            confidence=best_score,
            reasoning="Heuristic: top retrieved doc has high score, is a case study, and matches buyer vertical.",
        )

    if topic_cluster_count >= 3:
        reason = (
            f"Heuristic: vertical mismatch ({req_vertical} != {best_vertical}) with topic cluster depth ({topic_cluster_count} docs)."
            if vertical_mismatch
            else f"Heuristic: no strong doc match but {topic_cluster_count} docs cover this topic."
        )
        return RetrievalVerdict(
            verdict="TOPIC_COVERED",
            best_doc_id=None,
            topic_cluster_doc_ids=topic_cluster_doc_ids,
            topic_cluster_count=topic_cluster_count,
            requested_vertical=req_vertical,
            vertical_mismatch_detected=vertical_mismatch,
            confidence=0.50,
            reasoning=reason,
        )

    return RetrievalVerdict(
        verdict="NO_MATCH",
        best_doc_id=None,
        topic_cluster_doc_ids=[],
        topic_cluster_count=topic_cluster_count,
        requested_vertical=req_vertical,
        vertical_mismatch_detected=vertical_mismatch,
        confidence=0.20,
        reasoning="Heuristic: no strong doc match and insufficient vertical coverage.",
    )
