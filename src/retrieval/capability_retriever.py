"""
src/retrieval/capability_retriever.py

Capability-aware multi-aspect retrieval for cross-domain SYNTHESIS queries.

Architecture
────────────
Single-query retrieval collapses composite queries like
  "Combine Econz's location and workforce capabilities with airport operations"
into one vector that statistically biases toward the most-common corpus vertical
(FinTech) rather than the requested capability dimensions.

This module fixes that by:

1. DECOMPOSE  — Extract primary capability requirements and supporting
               capabilities implied by the query.  Mark the target domain
               (e.g. "airport operations") so we do NOT retrieve for it — the
               target domain is where we *apply* the capabilities, not a source.

2. RETRIEVE   — For each discovered capability, run an independent Qdrant
               semantic search across the FULL corpus (no industry filter).

3. RERANK     — Run the CrossEncoder independently against each sub-query so
               relevance is judged against the specific capability being searched,
               not against the composite original query.  Reranker calls execute
               concurrently via ThreadPoolExecutor to minimize wall-clock latency.

4. MERGE      — Deduplicate by chunk_id (keep highest rerank_score per chunk).
               Apply a coverage bonus (0.15 per extra aspect) to reward chunks
               that support multiple capability dimensions.  Deduplicate by doc_id
               to keep context diverse.  Return the top final_top_n chunks.

5. NOT_VERIFIED — If no chunks survive the reranker threshold for a capability
               aspect, that aspect is recorded as NOT_VERIFIED.  The caller
               (pipeline / Innovation Engine) must not assert that Econz has
               that capability.

Invariants
──────────
- No LLM call in this module; all decomposition is keyword-based.
- FinTech is NOT suppressed.  If it contains a genuinely reusable capability
  chunk it will appear naturally through the reranker.
- Target-domain keywords (airport, hospital, etc.) are NEVER used as source
  sub-queries — they are the destination domain, not a knowledge-base source.
"""

import copy
import os
import re as _re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Optional

from src.retrieval.embedder import embed_query
from src.retrieval.searcher import search, COLLECTION_NAME as _COLLECTION_NAME
from src.retrieval.reranker import rerank


# ── Dynamic industry discovery ────────────────────────────────────────────────
# At runtime, discover which industries actually exist in the Qdrant collection
# by scrolling chunk payloads. This avoids hardcoding any industry names and
# automatically covers new industries added to GCS without code changes.

_INDUSTRY_CACHE: dict = {"industries": [], "timestamp": 0.0}
_INDUSTRY_CACHE_TTL: float = 600.0  # refresh every 10 minutes


def _discover_industries_from_qdrant() -> list[str]:
    """
    Dynamically discover all unique ``industry`` values stored as metadata
    in the Qdrant collection, PostgreSQL/SQLite database, or manifest.

    Results are cached for _INDUSTRY_CACHE_TTL seconds so repeated calls
    within the same request do not re-scan the collection.

    Returns:
        Sorted list of unique industry strings (e.g. ['BFSI', 'Healthcare', ...]).
        Returns [] on any error so callers degrade gracefully.
    """
    now = time.time()
    if (
        now - _INDUSTRY_CACHE["timestamp"] < _INDUSTRY_CACHE_TTL
        and _INDUSTRY_CACHE["industries"]
    ):
        return _INDUSTRY_CACHE["industries"]

    industries: set[str] = set()

    # Source 1: Qdrant vector payload scroll
    try:
        from src.retrieval.searcher import _get_client, COLLECTION_NAME
        client = _get_client()
        offset = None
        while True:
            page, offset = client.scroll(
                collection_name=COLLECTION_NAME,
                scroll_filter=None,
                limit=200,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in page:
                ind = (point.payload or {}).get("industry", "")
                if ind and ind.strip() and ind.lower() not in ("general", "unknown", ""):
                    industries.add(ind.strip())
            if offset is None:
                break
        client.close()
    except Exception as exc:
        print(f"[capability_retriever] Qdrant scroll discovery notice: {exc}")

    # Source 2: PostgreSQL / SQLite database (ingested_documents & documents tables)
    try:
        from src.utils.db import get_db_connection
        conn = get_db_connection()
        cur = conn.cursor()
        for tbl in ("ingested_documents", "documents"):
            try:
                cur.execute(f"SELECT DISTINCT industry FROM {tbl} WHERE industry IS NOT NULL AND industry != ''")
                for row in cur.fetchall():
                    ind = row[0] if isinstance(row, (tuple, list)) else row.get("industry")
                    if ind and ind.strip() and ind.lower() not in ("general", "unknown", ""):
                        industries.add(ind.strip())
            except Exception:
                pass
        conn.close()
    except Exception as db_exc:
        pass

    # Source 3: Ingestion manifest artifacts fallback
    if not industries:
        try:
            import json
            from pathlib import Path
            manifest_path = Path(__file__).resolve().parent.parent.parent / "artifacts" / "ingestion" / "chunk_manifest.json"
            if manifest_path.exists():
                with open(manifest_path, "r", encoding="utf-8") as f:
                    mdata = json.load(f)
                    for ch in mdata.get("chunks", []):
                        ind = ch.get("industry", "")
                        if ind and ind.strip() and ind.lower() not in ("general", "unknown", ""):
                            industries.add(ind.strip())
        except Exception:
            pass

    industry_list = sorted(industries)
    if industry_list:
        _INDUSTRY_CACHE["industries"] = industry_list
        _INDUSTRY_CACHE["timestamp"] = now
        print(
            f"[capability_retriever] Dynamically discovered {len(industry_list)} industries: {industry_list}"
        )
        return industry_list

    return _INDUSTRY_CACHE.get("industries", [])


def _build_dynamic_industry_aspects(industries: list[str]) -> dict[str, str]:
    """
    Build a retrieval sub-query for each dynamically discovered industry.

    The sub-query is a natural-language sentence that will semantically match
    company-overview, use-cases, technical-overview and email-template docs
    for that industry — without requiring any specific operational keywords.

    Returns:
        Dict mapping aspect_name → sub_query string.
        Example: {"industry_bfsi": "BFSI banking finance capabilities solutions ..."}
    """
    aspects: dict[str, str] = {}
    for industry in industries:
        slug = _re.sub(r"[^a-z0-9]+", "_", industry.lower()).strip("_")
        aspect_name = f"industry_{slug}"
        # Natural-language sub-query: broad enough to match any industry doc type
        aspects[aspect_name] = (
            f"{industry} capabilities solutions digital transformation AI cloud analytics "
            f"Econz enterprise use cases overview pitch value proposition"
        )
    return aspects


# ── Capability keyword → sub-query map ───────────────────────────────────────
# Each key is a normalised aspect name.  The value is the retrieval sub-query
# optimised for the CrossEncoder to surface highly relevant chunks.

PRIMARY_CAPABILITY_ASPECTS: dict[str, str] = {
    "location_tracking": (
        "real-time GPS location tracking outdoor field workers geo-fencing"
    ),
    "workforce_management": (
        "workforce management field staff scheduling task assignment dispatch operations"
    ),
    "time_attendance": (
        "employee time attendance clock-in clock-out shift roster management"
    ),
    "field_dispatch": (
        "field service dispatch job assignment technician routing mobile workforce"
    ),
    "real_time_monitoring": (
        "real-time operational monitoring live dashboards alerts situational awareness"
    ),
}

SUPPORTING_CAPABILITY_ASPECTS: dict[str, str] = {
    "ai_ml": (
        "AI machine learning predictive analytics anomaly detection intelligent automation"
    ),
    "cloud_event_processing": (
        "cloud serverless event-driven streaming data processing pipeline scalable"
    ),
    "analytics_reporting": (
        "analytics reporting business intelligence data insights operational metrics"
    ),
    "system_integration": (
        "API integration enterprise systems connectivity data exchange interoperability"
    ),
    "google_workspace": (
        "Google Workspace Gmail collaboration communication productivity enterprise"
    ),
}

# Broad product-capability aspects: used as the FALLBACK retrieval set for
# generic queries (e.g. 'what can we pitch?', 'capabilities for social media platform').
# These map directly to Econz's 4 sellable product lines and produce diverse,
# cross-vertical evidence rather than field-worker-specific operational docs.
BROAD_CAPABILITY_ASPECTS: dict[str, str] = {
    "ai_genai_solutions": (
        "AI GenAI LLM generative AI document intelligence knowledge assistant proposal automation"
        " Gemini Vertex AI machine learning use case enterprise"
    ),
    "cloud_transformation": (
        "cloud migration modernization Google Cloud GCP infrastructure DevOps kubernetes"
        " serverless cost optimization legacy transformation"
    ),
    "google_workspace_productivity": (
        "Google Workspace Gmail Drive Meet collaboration productivity adoption analytics"
        " enterprise communication business process identity"
    ),
    "data_analytics_intelligence": (
        "data analytics business intelligence BigQuery reporting dashboards insights"
        " operational metrics KPI data modernization"
    ),
    "field_workforce_operations": (
        "workforce management field staff location tracking GPS dispatch time attendance"
        " mobile operations scheduling job assignment"
    ),
}

# Target-domain keywords — aspects that contain these should NOT be retrieved
# as source capabilities.  These are destination/application domains.
# IMPORTANT: Use whole-word matching via \b in _detect_target_domain and _select_aspects
# to prevent substring false-positives (e.g. "port" matching "operations", "transport",
# "report", "support", "export").
TARGET_DOMAIN_KEYWORDS_RAW: tuple[str, ...] = (
    "airport", "airports", "aviation", "airline", "airlines", "terminal",
    "flight", "runway", "gate", "baggage", "ground handling", "atc",
    "hospital", "hospitals", "healthcare", "patient", "clinical", "icu",
    "manufacturing", "factory", "plant", "assembly line",
    "logistics", "warehouse", "freight", "seaport", "shipping",
    "construction", "site management", "mining",
    "utility", "power grid", "oil field", "gas field", "energy sector",
)

_TARGET_DOMAIN_PATTERNS = [
    _re.compile(rf"\b{_re.escape(kw)}\b", _re.IGNORECASE)
    for kw in TARGET_DOMAIN_KEYWORDS_RAW
]


def _is_target_domain_phrase(text: str) -> bool:
    """Return True if text contains a target-domain keyword as a whole word."""
    return any(pat.search(text) for pat in _TARGET_DOMAIN_PATTERNS)


# ── Capability trigger map ────────────────────────────────────────────────────
# Maps query keywords → which primary aspects to activate.
# If NO primary aspect is triggered, all primary aspects run (conservative fallback).

_ASPECT_TRIGGERS: list[tuple[list[_re.Pattern], str, str]] = [
    (
        [
            _re.compile(r"\blocation\b", _re.IGNORECASE),
            _re.compile(r"\bgps\b", _re.IGNORECASE),
            _re.compile(r"\bgeo(?:-?fenc|\b)", _re.IGNORECASE),
            _re.compile(r"\btracking\b", _re.IGNORECASE),
            _re.compile(r"\btrack(?:ing|ed|s)?\b", _re.IGNORECASE),
            _re.compile(r"\blocate\b", _re.IGNORECASE),
        ],
        "location_tracking",
        "primary",
    ),
    (
        [
            _re.compile(r"\bworkforce\b", _re.IGNORECASE),
            _re.compile(r"\bstaff(?:ing)?\b", _re.IGNORECASE),
            _re.compile(r"\bfield\s+worker\b", _re.IGNORECASE),
            _re.compile(r"\bheadcount\b", _re.IGNORECASE),
            _re.compile(r"\blabo[u]?r\b", _re.IGNORECASE),
            _re.compile(r"\bmanpower\b", _re.IGNORECASE),
        ],
        "workforce_management",
        "primary",
    ),
    (
        [
            _re.compile(r"(?<!real[- ])(?<!response[- ])(?<!turnaround[- ])\btime\s+(?:and\s+)?attendance\b", _re.IGNORECASE),
            _re.compile(r"\bclock(?:-|\s+)?(?:in|out)\b", _re.IGNORECASE),
            _re.compile(r"\bshift\s+(?:roster|management|scheduling)\b", _re.IGNORECASE),
            _re.compile(r"\btimesheet\b", _re.IGNORECASE),
            _re.compile(r"\broster(?:ing)?\b", _re.IGNORECASE),
        ],
        "time_attendance",
        "primary",
    ),
    (
        [
            _re.compile(r"\bdispatch\b", _re.IGNORECASE),
            _re.compile(r"\bjob\s+assignment\b", _re.IGNORECASE),
            _re.compile(r"\btask\s+assignment\b", _re.IGNORECASE),
            _re.compile(r"\btechnician\s+routing\b", _re.IGNORECASE),
            _re.compile(r"\bfield\s+service\b", _re.IGNORECASE),
        ],
        "field_dispatch",
        "primary",
    ),
    (
        [
            _re.compile(r"\breal[- ]time\s+(?:monitoring|tracking|alert|dashboard|operations)\b", _re.IGNORECASE),
            _re.compile(r"\bmonitoring\b", _re.IGNORECASE),
            _re.compile(r"\blive\s+dashboard\b", _re.IGNORECASE),
            _re.compile(r"\bsituational\s+awareness\b", _re.IGNORECASE),
            _re.compile(r"\balerting\b", _re.IGNORECASE),
        ],
        "real_time_monitoring",
        "primary",
    ),
    (
        [
            _re.compile(r"\bAI\b", _re.IGNORECASE),
            _re.compile(r"\bML\b", _re.IGNORECASE),
            _re.compile(r"\bmachine\s+learning\b", _re.IGNORECASE),
            _re.compile(r"\bpredictive\b", _re.IGNORECASE),
            _re.compile(r"\banomaly\b", _re.IGNORECASE),
            _re.compile(r"\bgen(?:erative)?[- ]?ai\b", _re.IGNORECASE),
            _re.compile(r"\bllm\b", _re.IGNORECASE),
        ],
        "ai_ml",
        "supporting",
    ),
    (
        [
            _re.compile(r"\bcloud\b", _re.IGNORECASE),
            _re.compile(r"\bserverless\b", _re.IGNORECASE),
            _re.compile(r"\bevent[- ]driven\b", _re.IGNORECASE),
            _re.compile(r"\bstreaming\b", _re.IGNORECASE),
            _re.compile(r"\bdata\s+pipeline\b", _re.IGNORECASE),
            _re.compile(r"\bgcp\b", _re.IGNORECASE),
            _re.compile(r"\baws\b", _re.IGNORECASE),
            _re.compile(r"\bazure\b", _re.IGNORECASE),
        ],
        "cloud_event_processing",
        "supporting",
    ),
    (
        [
            _re.compile(r"\bBI\b", _re.IGNORECASE),
            _re.compile(r"\bbusiness\s+intelligence\b", _re.IGNORECASE),
            _re.compile(r"\breporting\b", _re.IGNORECASE),
            _re.compile(r"\bdashboard\b", _re.IGNORECASE),
            _re.compile(r"\boperational\s+metric\b", _re.IGNORECASE),
            _re.compile(r"\bkpi\b", _re.IGNORECASE),
        ],
        "analytics_reporting",
        "supporting",
    ),
    (
        [
            _re.compile(r"\bintegrat(?:ion|ing|e)?\b", _re.IGNORECASE),
            _re.compile(r"\bapi\b", _re.IGNORECASE),
            _re.compile(r"\bconnector\b", _re.IGNORECASE),
            _re.compile(r"\binteroperab(?:ility|le)\b", _re.IGNORECASE),
            _re.compile(r"\bdata\s+sync\b", _re.IGNORECASE),
        ],
        "system_integration",
        "supporting",
    ),
    (
        [
            _re.compile(r"\bworkspace\b", _re.IGNORECASE),
            _re.compile(r"\bgmail\b", _re.IGNORECASE),
            _re.compile(r"\bgoogle\s+workspace\b", _re.IGNORECASE),
            _re.compile(r"\bcollaborat(?:ion|ive)?\b", _re.IGNORECASE),
        ],
        "google_workspace",
        "supporting",
    ),
]

ALL_ASPECTS: dict[str, str] = {**PRIMARY_CAPABILITY_ASPECTS, **SUPPORTING_CAPABILITY_ASPECTS, **BROAD_CAPABILITY_ASPECTS}


# ── Supporting-aspect affinity signals (FALLBACK mode only) ───────────────────
# These are BROADER than the EXPLICIT triggers in _ASPECT_TRIGGERS.
# They are used only when the query fired zero EXPLICIT matches (i.e. the
# fallback path) to decide which supporting aspects are plausibly relevant
# to the user's query intent, without being as strict as exact keyword triggers.
#
# Rationale: blindly including ALL supporting aspects in every fallback pulls
# irrelevant vertical docs and dilutes the evidence panel. These affinity
# signals let us stay broad but still relevant to the query.

_SUPPORTING_ASPECT_AFFINITY: dict[str, list[_re.Pattern]] = {
    # Activated when the query suggests intelligence/automation/learning/decision-making
    "ai_ml": [
        _re.compile(
            r"\b(?:intelligent|smart|automat|predict|decision|recommend|insight"
            r"|learn|generat|assist|chatbot|knowledge|cognitive|nlp|language.model"
            r"|diagnos|prioriti|classif|detect|analys|understand|interpret"
            r"|personaliz|optimis|optimiz)",
            _re.IGNORECASE,
        ),
    ],
    # Activated when the query suggests scale, infrastructure, or real-time data needs
    "cloud_event_processing": [
        _re.compile(
            r"\b(?:cloud|scal|platform|infrastructure|system|pipeline|real.time"
            r"|stream|deploy|host|server|storage|compute|microservice|container"
            r"|moderniz|transform|digital|technolog|solution)",
            _re.IGNORECASE,
        ),
    ],
    # Activated when the query mentions data visibility, efficiency, or performance
    "analytics_reporting": [
        _re.compile(
            r"\b(?:analytic|report|insight|metric|kpi|dashboard|data|perform"
            r"|measure|track|monitor|improv|optimi|efficien|visib|trend|outcome"
            r"|utilisat|utilizat|resource|operat|service|process|productiv"
            r"|overhead|cost|waste|reduc|streamlin)",
            _re.IGNORECASE,
        ),
    ],
    # Activated when the query mentions existing systems, workflow automation, or connectivity
    "system_integration": [
        _re.compile(
            r"\b(?:integrat|connect|existing|automat|workflow|data.flow"
            r"|sync|api|interop|legacy|enterprise|tool|software|hr|erp|payroll"
            r"|centraliz|unif|consolidat|access|record)",
            _re.IGNORECASE,
        ),
    ],
    # Activated when the query mentions people, teams, communication, or collaboration
    "google_workspace": [
        _re.compile(
            r"\b(?:collaborat|communicat|productiv|team|workflow|document|email"
            r"|meeting|workspace|office|knowledge|remote|hybrid|staff|personnel"
            r"|internal|approval|notif|coordin|schedule|student|faculty|employ)",
            _re.IGNORECASE,
        ),
    ],
}


def _detect_target_domain(query: str) -> list[str]:
    """Return list of target-domain phrases found in the query (whole-word match)."""
    return [kw for kw, pat in zip(TARGET_DOMAIN_KEYWORDS_RAW, _TARGET_DOMAIN_PATTERNS) if pat.search(query)]


def _select_aspects(query: str) -> tuple[dict[str, str], dict[str, str]]:
    """
    Regex token/phrase match the query to select which capability aspects to retrieve.

    Rules:
    1. A sub-query is NEVER selected if it contains a target-domain keyword (whole-word match).
    2. If any primary aspect keyword matches the query as a distinct token/phrase, activate
       that aspect (EXPLICIT_PRIMARY).
    3. If a supporting aspect keyword matches as a distinct token/phrase, activate that
       aspect too (EXPLICIT_SUPPORTING).
    4. FALLBACK (no explicit matches): Use BROAD_CAPABILITY_ASPECTS as the retrieval set.
       These map to Econz's 4 product lines (AI/GenAI, Cloud, Workspace, Data/Analytics,
       Field Operations) and produce cross-vertical evidence for generic pitch queries.
       Also add affinity-matched supporting aspects from SUPPORTING_CAPABILITY_ASPECTS.
       This replaces the old behaviour of firing all 5 operational primary aspects
       (location, workforce, time_attendance, field_dispatch, monitoring) for every
       unmatched query — those narrow sub-queries caused fintech bias because their
       language ('real-time monitoring', 'tracking') matched fintech doc vocabulary.

    Returns:
      (active_aspects_dict, aspect_origins_dict)
    """
    selected_primary: set[str] = set()
    selected_supporting: set[str] = set()
    aspect_origins: dict[str, str] = {}

    for patterns, aspect_name, aspect_type in _ASPECT_TRIGGERS:
        if any(pat.search(query) for pat in patterns):
            if aspect_type == "primary":
                selected_primary.add(aspect_name)
                aspect_origins[aspect_name] = "EXPLICIT_PRIMARY"
            else:
                selected_supporting.add(aspect_name)
                aspect_origins[aspect_name] = "EXPLICIT_SUPPORTING"

    # ── Dynamic industry aspects — always injected / explicitly matched ──────
    # Discover all industries present in the live Qdrant collection and add a
    # per-industry sub-query for each.
    # If the user's query mentions a specific industry (e.g. 'manufacturing', 'healthcare'),
    # that industry aspect is promoted to EXPLICIT_INDUSTRY.
    discovered_industries = _discover_industries_from_qdrant()
    dynamic_industry_aspects = _build_dynamic_industry_aspects(discovered_industries) if discovered_industries else {}

    if discovered_industries:
        for ind in discovered_industries:
            slug = _re.sub(r"[^a-z0-9]+", "_", ind.lower()).strip("_")
            aspect_name = f"industry_{slug}"
            words = [w.lower() for w in _re.findall(r"[a-zA-Z0-9]+", ind)]
            # Match whole words of the industry in the query
            if any(_re.search(rf"\b{_re.escape(w)}\b", query, _re.IGNORECASE) for w in words if len(w) > 2):
                aspect_origins[aspect_name] = "EXPLICIT_INDUSTRY"
            elif aspect_name not in aspect_origins:
                aspect_origins[aspect_name] = "FALLBACK_INDUSTRY"

        print(
            f"  [capability_retriever] + dynamic industry aspects for: {discovered_industries}"
        )

    # ── FALLBACK: no explicit capability keywords matched the query ─────────────
    # Use BROAD_CAPABILITY_ASPECTS (Econz product lines: AI/GenAI, Cloud, Workspace,
    # Data/Analytics, Field Operations) for generic queries like "what are the
    # econz capabilities". These run IN ADDITION to the always-on industry aspects above.
    has_explicit = any(origin.startswith("EXPLICIT") for origin in aspect_origins.values())
    if not has_explicit:
        for aspect_name in BROAD_CAPABILITY_ASPECTS.keys():
            if aspect_name not in aspect_origins:
                aspect_origins[aspect_name] = "FALLBACK_BROAD"
        print(
            f"  [capability_retriever] Broad FALLBACK: no explicit keywords matched."
            f" Adding BROAD_CAPABILITY_ASPECTS: {sorted(BROAD_CAPABILITY_ASPECTS.keys())}"
        )

        # Affinity-matched supporting aspects for extra specificity on fallback queries
        affinity_matched: set[str] = set()
        for aspect_name, affinity_patterns in _SUPPORTING_ASPECT_AFFINITY.items():
            if any(pat.search(query) for pat in affinity_patterns):
                affinity_matched.add(aspect_name)
        if affinity_matched:
            for s in affinity_matched:
                if s not in aspect_origins:
                    aspect_origins[s] = "FALLBACK_AFFINITY"
            print(
                f"  [capability_retriever] + affinity supporting aspects: {sorted(affinity_matched)}"
            )

    # ── Build final aspect dict ─────────────────────────────────────────────────
    # Merge static ALL_ASPECTS with dynamic industry aspects (built from live list),
    # then filter out any non-industry sub-query that targets a destination domain
    # rather than representing an Econz capability.
    all_available: dict[str, str] = {**ALL_ASPECTS, **dynamic_industry_aspects}

    result: dict[str, str] = {}
    for name in sorted(aspect_origins.keys()):
        sub_query = all_available.get(name, "")
        if not sub_query:
            continue
        # Industry aspects explicitly represent industry verticals and should NOT be dropped by target domain filters
        if not name.startswith("industry_") and _is_target_domain_phrase(sub_query):
            continue  # skip — this sub-query describes a target domain, not a capability
        result[name] = sub_query

    return result, aspect_origins


# ── Qdrant concurrency detection ─────────────────────────────────────────────
# QdrantLocal (file mode) uses portalocker which prevents concurrent access.
# QdrantClient connected to a real server supports full concurrency.
# We split into two phases accordingly:
#   Phase 1 (embed+search): always serial when using file-mode Qdrant
#   Phase 2 (CrossEncoder rerank): always concurrent (CPU-bound, no Qdrant access)

_QDRANT_SERVER_MODE: bool = bool(os.environ.get("QDRANT_URL"))


# ── Per-aspect retrieval + reranking ─────────────────────────────────────────

RERANK_THRESHOLD          = -5.0   # CrossEncoder logit threshold for EXPLICIT aspects
RERANK_THRESHOLD_FALLBACK = -10.0  # Looser threshold when aspects fired via FALLBACK_DEFAULT
                                   # (open-ended queries score lower; we still want breadth)

# Negative patterns: Boilerplate lists, generic HR, knowledge-worker policy docs that score above threshold
# purely due to lexical overlap (e.g. Section 11 HR policy mentioning "staff" or "roster")
_DISQUALIFY_PATTERNS = {
    "workforce_management": [
        _re.compile(r"Section\s+11\b", _re.IGNORECASE),
        _re.compile(r"Google\s+Workspace\s+Enterprise\s+Feature", _re.IGNORECASE),
        _re.compile(r"employee\s+handbook|hr\s+policy|conduct\s+policy", _re.IGNORECASE),
    ],
    "location_tracking": [
        _re.compile(r"Google\s+Workspace\s+Enterprise\s+Feature", _re.IGNORECASE),
    ],
    "time_attendance": [
        _re.compile(r"Section\s+11\b", _re.IGNORECASE),
        _re.compile(r"Google\s+Workspace\s+Enterprise\s+Feature", _re.IGNORECASE),
    ],
}

# Positive patterns: True operational / technical mechanics expected for capability verification
_CAPABILITY_SUBSTANCE_PATTERNS = {
    "workforce_management": [
        _re.compile(r"\b(?:dispatch|mobile\s+app|gps|field\s+worker|technician|task\s+assignment|job\s+allocation|shift\s+roster|scheduling\s+engine|geofenc)\b", _re.IGNORECASE),
    ],
    "location_tracking": [
        _re.compile(r"\b(?:gps|coordinates|latitude|longitude|geofenc|telematics|map|real[- ]time\s+tracking|location\s+ping)\b", _re.IGNORECASE),
    ],
    "time_attendance": [
        _re.compile(r"\b(?:clock[- ]in|clock[- ]out|biometric|punch|timesheet\s+approv|overtime\s+calc|shift\s+differential)\b", _re.IGNORECASE),
    ],
    "field_dispatch": [
        _re.compile(r"\b(?:dispatch|technician\s+routing|job\s+assignment|field\s+service|work\s+order)\b", _re.IGNORECASE),
    ],
    "real_time_monitoring": [
        _re.compile(r"\b(?:telemetry|stream(?:ing)?|live\s+dashboard|dashboard|alert(?:ing)?|threshold|latency|sub[- ]second|real[- ]time|sensor|iot|observability|tracing|incident|slo|sla|metrics)\b", _re.IGNORECASE),
    ],
    "ai_ml": [
        _re.compile(r"\b(?:ai|genai|model|models|machine[- ]learning|ml|predictive|prediction|anomaly[- ]detection|training|inference|neural|llm|generative|gemini|vertex)\b", _re.IGNORECASE),
    ],
    "analytics_reporting": [
        _re.compile(r"\b(?:analytics|reporting|dashboard|business\s+intelligence|bi|metrics|insights|kpi|data\s+warehouse|bigquery)\b", _re.IGNORECASE),
    ],
    "cloud_event_processing": [
        _re.compile(r"\b(?:cloud|serverless|event[- ]driven|pubsub|streaming|pipeline|scalable|lambda|functions|gcp|aws|azure)\b", _re.IGNORECASE),
    ],
    "system_integration": [
        _re.compile(r"\b(?:api|integration|connector|middleware|webhook|rest|sync|interoperability)\b", _re.IGNORECASE),
    ],
    "google_workspace": [
        _re.compile(r"\b(?:workspace|gmail|drive|sheets|docs|meet|calendar|collaborat)\b", _re.IGNORECASE),
    ],
}


def _validate_capability_evidence(aspect_name: str, chunk: dict) -> tuple[bool, str]:
    """
    Validate whether a retrieved chunk constitutes genuine evidence of a capability,
    as opposed to generic boilerplate / corporate policy text.

    Returns (is_valid, reason).
    """
    text = chunk.get("text", "")
    doc_id = chunk.get("doc_id", "")

    # Check disqualifying patterns
    for pat in _DISQUALIFY_PATTERNS.get(aspect_name, []):
        if pat.search(text) or pat.search(doc_id):
            return False, f"Disqualified by negative pattern '{pat.pattern}' (boilerplate/policy)"

    # If substance patterns defined for aspect, check if at least one matches
    substance_pats = _CAPABILITY_SUBSTANCE_PATTERNS.get(aspect_name)
    if substance_pats:
        has_substance = any(pat.search(text) or pat.search(doc_id) for pat in substance_pats)
        if not has_substance:
            return False, f"Lacks specific technical/operational mechanics for '{aspect_name}'"

    return True, "Valid capability evidence"


@dataclass
class AspectResult:
    aspect: str
    sub_query: str
    chunks: list[dict]      # top_n chunks after reranking & qualification, rerank_score set
    verified: bool          # False if no chunk passed threshold + qualification
    embed_ms: float = 0.0
    search_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0


def _balance_by_industry(candidates: list[dict], max_per_industry: int) -> list[dict]:
    """
    Soft-cap the number of chunks per industry label in a candidate list.

    Prevents a single over-represented vertical (FinTech) from monopolising
    the top-K pool and starving other verticals before reranking even runs.
    Preserves original score order within each industry.

    Args:
        candidates:        Scored chunks from Qdrant, highest score first.
        max_per_industry:  Maximum chunks to keep from any single industry.

    Returns:
        Filtered list, still sorted by score.
    """
    counts: dict[str, int] = {}
    balanced: list[dict] = []
    for c in candidates:
        ind = c.get("industry", "")
        counts[ind] = counts.get(ind, 0) + 1
        if counts[ind] <= max_per_industry:
            balanced.append(c)
    return balanced


def _embed_and_search_aspect(
    aspect_name: str,
    sub_query: str,
    top_k: int,
) -> tuple[str, str, list[dict]]:
    """
    Embed sub_query, run Qdrant semantic search, then apply a per-industry
    balance cap so no single vertical monopolises the candidate pool.
    Must be called serially for local Qdrant (portalocker constraint).
    """
    qvec = embed_query(sub_query)

    # If this is a dynamic industry aspect, filter directly for that industry's documents
    filter_dict = None
    if aspect_name.startswith("industry_"):
        discovered = _discover_industries_from_qdrant()
        for ind in discovered:
            slug = _re.sub(r"[^a-z0-9]+", "_", ind.lower()).strip("_")
            if aspect_name == f"industry_{slug}":
                filter_dict = {"industry": ind}
                break

    if filter_dict:
        candidates = search(qvec, top_k=top_k, filters=filter_dict)
        if not candidates:
            candidates = search(qvec, top_k=top_k, filters=None)
    else:
        # Over-fetch to have room after balancing: fetch 5× then cap per-industry
        raw_candidates = search(qvec, top_k=top_k * 5, filters=None)
        # Strict cap: keep at most top_k // 4 chunks from any one industry (min 2)
        max_per_ind = max(2, top_k // 4)
        candidates = _balance_by_industry(raw_candidates, max_per_industry=max_per_ind)
        candidates = candidates[:top_k]

    return aspect_name, sub_query, candidates


def _rerank_aspect_candidates(
    aspect_name: str,
    sub_query: str,
    candidates: list[dict],
    top_n: int,
    origin: str = "EXPLICIT",
) -> AspectResult:
    """
    Run CrossEncoder reranking and semantic qualification for a single aspect.

    Args:
        origin: "EXPLICIT_PRIMARY" | "EXPLICIT_SUPPORTING" | "FALLBACK_DEFAULT".
                FALLBACK aspects use a looser rerank threshold so open-ended
                cross-domain queries still surface diverse capability evidence.
    """
    import time
    t0 = time.perf_counter()
    ranked = rerank(sub_query, candidates, top_n=top_n) if candidates else []
    rerank_ms = (time.perf_counter() - t0) * 1000

    # Use a looser threshold for fallback aspects — broad queries naturally
    # score lower against specific capability sub-queries but are still useful.
    # FALLBACK_BROAD, FALLBACK_AFFINITY and FALLBACK_INDUSTRY are broad aspects;
    # they should not be substance-filtered because company overview / capability
    # summary / industry use-case docs won't contain specific operational keywords
    # like "GPS" or "clock-in". FALLBACK_INDUSTRY aspects are built dynamically
    # from live Qdrant metadata and cover all discovered industries.
    is_fallback_origin = origin in (
        "FALLBACK_DEFAULT", "FALLBACK_BROAD", "FALLBACK_AFFINITY", "FALLBACK_INDUSTRY"
    )
    threshold = (
        RERANK_THRESHOLD_FALLBACK
        if is_fallback_origin
        else RERANK_THRESHOLD
    )
    skip_substance_check = is_fallback_origin

    qualified_chunks = []
    for c in ranked:
        score = c.get("rerank_score")
        if score is None:
            score = c.get("score", -999)
        if score is None:
            score = -999
        if score >= threshold:
            if skip_substance_check:
                # For broad/fallback aspects: only apply disqualifying (negative) patterns,
                # skip the substance (positive) pattern check — overview docs are valid.
                text = c.get("text", "")
                doc_id = c.get("doc_id", "")
                disqualified = False
                for pat in _DISQUALIFY_PATTERNS.get(aspect_name, []):
                    if pat.search(text) or pat.search(doc_id):
                        print(
                            f"    [capability_retriever] Excluded chunk "
                            f"{c.get('chunk_id', c.get('doc_id'))} for aspect '{aspect_name}' "
                            f"(score={score:.2f}, fallback): disqualified by negative pattern"
                        )
                        disqualified = True
                        break
                if not disqualified:
                    qualified_chunks.append(c)
            else:
                valid, reason = _validate_capability_evidence(aspect_name, c)
                if valid:
                    qualified_chunks.append(c)
                else:
                    print(
                        f"    [capability_retriever] Excluded chunk "
                        f"{c.get('chunk_id', c.get('doc_id'))} for aspect '{aspect_name}' "
                        f"(score={score:.2f}, threshold={threshold}): {reason}"
                    )

    verified = len(qualified_chunks) > 0

    return AspectResult(
        aspect=aspect_name,
        sub_query=sub_query,
        chunks=qualified_chunks,
        verified=verified,
        rerank_ms=round(rerank_ms, 1),
        total_ms=round(rerank_ms, 1),
    )


def _retrieve_aspect_server_mode(
    aspect_name: str,
    sub_query: str,
    top_k: int,
    top_n: int,
    origin: str = "EXPLICIT",
) -> AspectResult:
    """Full concurrent retrieval for Qdrant server mode (embed+search+rerank in one thread)."""
    import time
    t0 = time.perf_counter()
    _, _, candidates = _embed_and_search_aspect(aspect_name, sub_query, top_k)
    result = _rerank_aspect_candidates(aspect_name, sub_query, candidates, top_n, origin=origin)
    result.total_ms = round((time.perf_counter() - t0) * 1000, 1)
    return result


# ── Coverage-aware merge ───────────────────────────────────────────────────────

def _merge_aspect_results(
    aspect_results: list[AspectResult],
    final_top_n: int,
    aspect_origins: dict[str, str] | None = None,
) -> tuple[list[dict], dict[str, bool]]:
    """
    Merge per-aspect ranked chunks into a final deduped ranked list.

    Scoring:
      merged_score = rerank_score + 0.15 × max(0, num_aspects_covered − 1) + explicit_bonus

    Deduplication:
      - By chunk_id: keep highest rerank_score per unique chunk.
      - By doc_id:   keep highest merged_score per unique document.

    Returns:
      (merged_chunks, capability_verified_map)
    """
    chunk_registry: dict[str, dict] = {}       # chunk_id → best chunk copy
    chunk_aspects: dict[str, set[str]] = {}    # chunk_id → aspects it appeared in
    origins = aspect_origins or {}

    for ar in aspect_results:
        for chunk in ar.chunks:
            # Build a stable chunk_id
            cid = (
                chunk.get("chunk_id")
                or f"{chunk.get('doc_id','')}__{chunk.get('chunk_index', 0)}"
            )
            score = chunk.get("rerank_score")
            if score is None:
                score = chunk.get("score", -999)
            if score is None:
                score = -999

            reg_score = -999
            if cid in chunk_registry:
                reg_score = chunk_registry[cid].get("rerank_score")
                if reg_score is None:
                    reg_score = chunk_registry[cid].get("score", -999)
                if reg_score is None:
                    reg_score = -999

            if cid not in chunk_registry or score > reg_score:
                chunk_registry[cid] = copy.copy(chunk)

            chunk_aspects.setdefault(cid, set()).add(ar.aspect)

    # Compute merged_score with explicit aspect priority
    for cid, chunk in chunk_registry.items():
        covered = chunk_aspects.get(cid, set())
        n_aspects = len(covered)
        coverage_bonus = 0.15 * max(0, n_aspects - 1)
        # Give substantial priority to explicitly requested industries/capabilities
        explicit_bonus = 0.0
        if any(origins.get(a) == "EXPLICIT_INDUSTRY" for a in covered):
            explicit_bonus = 5.0
        elif any(origins.get(a) == "EXPLICIT_PRIMARY" for a in covered):
            explicit_bonus = 2.5

        base_score = chunk.get("rerank_score")
        if base_score is None:
            base_score = chunk.get("score", -999)
        if base_score is None:
            base_score = -999
        chunk["merged_score"] = round(float(base_score) + coverage_bonus + explicit_bonus, 4)
        chunk["aspects_covered"] = sorted(covered)

    # Sort by merged_score descending
    all_chunks = sorted(chunk_registry.values(), key=lambda c: c.get("merged_score", 0), reverse=True)

    # Deduplicate by doc_id — one chunk per document in final output
    seen_docs: set[str] = set()
    deduped: list[dict] = []
    for chunk in all_chunks:
        doc_id = chunk.get("doc_id", "")
        if doc_id and doc_id in seen_docs:
            continue
        if doc_id:
            seen_docs.add(doc_id)
        deduped.append(chunk)
        if len(deduped) >= final_top_n:
            break

    # Build capability verified map
    verified_map = {ar.aspect: ar.verified for ar in aspect_results}

    return deduped, verified_map


# ── Public API ─────────────────────────────────────────────────────────────────

@dataclass
class CapabilityRetrievalResult:
    """
    Drop-in replacement for RetrievalResult from src.retrieval.retriever,
    with additional capability diagnostics.
    """
    query: str
    chunks: list[dict]
    context: str
    capability_verified: dict[str, bool] = field(default_factory=dict)
    target_domain: list[str] = field(default_factory=list)
    aspects_run: list[str] = field(default_factory=list)
    aspect_origins: dict[str, str] = field(default_factory=dict)
    timing: dict = field(default_factory=dict)


def _format_capability_context(
    chunks: list[dict],
    capability_verified: dict[str, bool],
    target_domain: list[str],
) -> str:
    """
    Format ranked chunks into a prompt-ready context block with
    capability verification status prepended.
    """
    lines = ["CAPABILITY-AWARE RETRIEVED CONTEXT\n"]

    # Capability verification status
    if capability_verified:
        lines.append("CAPABILITY VERIFICATION STATUS:")
        for cap, verified in sorted(capability_verified.items()):
            status = "[VERIFIED]   " if verified else "[NOT_VERIFIED]"
            lines.append(f"  {cap:40s} {status}")
        lines.append("")

    if target_domain:
        lines.append(f"TARGET DOMAIN (apply capabilities to): {', '.join(target_domain)}")
        lines.append("  [Note: Target domain is NOT a knowledge-base source; "
                     "no documents were retrieved for it.]\n")

    if not chunks:
        lines.append("No relevant capability context found.")
        return "\n".join(lines)

    lines.append("RETRIEVED CAPABILITY EVIDENCE (use only information from these sources):\n")
    for i, chunk in enumerate(chunks, 1):
        score = chunk.get("merged_score")
        if score is None:
            score = chunk.get("rerank_score")
        if score is None:
            score = chunk.get("score", 0.0)
        if score is None:
            score = 0.0
        aspects = ", ".join(chunk.get("aspects_covered", []))
        lines.append(
            f"[{i}] Source: {chunk.get('filename', 'unknown')} | Industry: {chunk.get('industry', 'unknown')} "
            f"| Type: {chunk.get('doc_type', 'unknown')} | Score: {float(score):.3f} | Aspects: {aspects}"
        )
        lines.append(chunk.get("text", chunk.get("content", "")))
        lines.append("")

    return "\n".join(lines)


def capability_retrieve(
    query: str,
    top_k: int = 15,
    top_n_per_aspect: int = 4,
    final_top_n: int = 15,
    max_workers: Optional[int] = None,
) -> CapabilityRetrievalResult:
    """
    Multi-aspect capability-aware retrieval for cross-domain SYNTHESIS queries.

    Args:
        query:             Original user query.
        top_k:             Qdrant candidates per aspect (before reranking).
        top_n_per_aspect:  Chunks to keep after per-aspect CrossEncoder reranking.
        final_top_n:       Maximum chunks in the merged final result.
        max_workers:       ThreadPoolExecutor workers (None = number of aspects).

    Returns:
        CapabilityRetrievalResult — drop-in compatible with RetrievalResult.
    """
    import time

    t_total = time.perf_counter()

    # 1. Detect target domain
    target_domain = _detect_target_domain(query)

    # 2. Select active aspects and their origins
    active_aspects, aspect_origins = _select_aspects(query)

    aspect_desc = [f"{k} ({aspect_origins.get(k, 'UNKNOWN')})" for k in active_aspects.keys()]
    print(
        f"[capability_retriever] query={query[:80]!r}\n"
        f"  mode={'server' if _QDRANT_SERVER_MODE else 'local-file'} | "
        f"target_domain={target_domain}\n"
        f"  active_aspects ({len(active_aspects)}): {', '.join(aspect_desc)}"
    )

    if not active_aspects:
        active_aspects = dict(PRIMARY_CAPABILITY_ASPECTS)
        aspect_origins = {k: "FALLBACK_DEFAULT" for k in active_aspects}
        print("  [capability_retriever] WARNING: All aspects filtered; falling back to all primaries.")

    # 3. Retrieve and rerank
    # Strategy depends on Qdrant mode:
    #   Server mode: fully concurrent (embed+search+rerank all in one thread per aspect)
    #   Local file mode: serial embed+search, then concurrent rerank
    aspect_results: list[AspectResult] = []

    if _QDRANT_SERVER_MODE:
        # ── Qdrant server: fully concurrent ──────────────────────────────────
        n_workers = max_workers or len(active_aspects)
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {
                executor.submit(
                    _retrieve_aspect_server_mode,
                    aspect_name,
                    sub_query,
                    top_k,
                    top_n_per_aspect,
                    aspect_origins.get(aspect_name, "EXPLICIT"),  # pass origin for threshold
                ): aspect_name
                for aspect_name, sub_query in active_aspects.items()
            }
            for future in as_completed(futures):
                ar = future.result()
                aspect_results.append(ar)
                status = "[VERIFIED]  " if ar.verified else "[NOT_VERIFIED]"
                print(
                    f"  [capability_retriever] aspect={ar.aspect:30s}  "
                    f"{status}  chunks={len(ar.chunks)}  total={ar.total_ms:.0f}ms"
                )
    else:
        # ── Local Qdrant file mode: serial searches, concurrent rerank ────────
        # Phase 1: Serial embed + Qdrant search (with per-industry balancing)
        aspect_candidates: dict[str, tuple[str, list[dict]]] = {}
        for aspect_name, sub_query in active_aspects.items():
            _, _, candidates = _embed_and_search_aspect(aspect_name, sub_query, top_k)
            aspect_candidates[aspect_name] = (sub_query, candidates)
            print(
                f"  [capability_retriever] searched aspect={aspect_name:30s}  "
                f"candidates={len(candidates)} (balanced)"
            )

        # Phase 2: Concurrent CrossEncoder reranking & qualification
        # Pass aspect origin so each aspect uses the correct rerank threshold.
        n_workers = max_workers or len(active_aspects)
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {
                executor.submit(
                    _rerank_aspect_candidates,
                    aspect_name,
                    sub_query,
                    candidates,
                    top_n_per_aspect,
                    aspect_origins.get(aspect_name, "EXPLICIT"),  # threshold selector
                ): aspect_name
                for aspect_name, (sub_query, candidates) in aspect_candidates.items()
            }
            for future in as_completed(futures):
                ar = future.result()
                aspect_results.append(ar)
                status = "[VERIFIED]  " if ar.verified else "[NOT_VERIFIED]"
                print(
                    f"  [capability_retriever] reranked aspect={ar.aspect:30s}  "
                    f"{status}  chunks={len(ar.chunks)}  rerank={ar.rerank_ms:.0f}ms"
                )

    # 4. Merge
    merged_chunks, capability_verified = _merge_aspect_results(aspect_results, final_top_n, aspect_origins)

    total_ms = (time.perf_counter() - t_total) * 1000
    print(
        f"[capability_retriever] merge complete: {len(merged_chunks)} chunks "
        f"from {len(set(c.get('doc_id') for c in merged_chunks))} docs "
        f"| total={total_ms:.0f}ms"
    )

    # Log NOT_VERIFIED capabilities prominently
    not_verified = [k for k, v in capability_verified.items() if not v]
    if not_verified:
        print(f"  [capability_retriever] NOT_VERIFIED capabilities: {not_verified}")

    # 5. Format context
    context = _format_capability_context(merged_chunks, capability_verified, target_domain)

    return CapabilityRetrievalResult(
        query=query,
        chunks=merged_chunks,
        context=context,
        capability_verified=capability_verified,
        target_domain=target_domain,
        aspects_run=list(active_aspects.keys()),
        aspect_origins=aspect_origins,
        timing={
            "total_ms": round(total_ms, 1),
            "aspects": len(active_aspects),
        },
    )
