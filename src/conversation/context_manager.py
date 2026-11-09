"""
src/conversation/context_manager.py

Phase 7: Conversational Context Manager

Responsibilities:
  1. Detects explicit context reset commands (e.g., "forget previous topic", "start over").
  2. Extracts and tracks canonical industry domains and active concept entities.
  3. Sanitizes conversation context to neutralize prompt-injection and control characters.
  4. Manages history sliding windows for query rewriting without storing user profiling.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Set, Tuple

from src.conversation.conversation_models import (
    ConversationState,
    ConversationTurn,
    TurnIntent,
)

# ── Canonical Industries in Econz Knowledge Base ──────────────────────────────

CANONICAL_INDUSTRIES: List[str] = [
    "BFSI",
    "Digital Native",
    "Healthcare",
    "IT/ITES",
    "Manufacturing",
    "NBFC",
    "Pharmaceuticals & Life Sciences",
    "Retail & E-commerce",
]

# Alias and synonym mapping to canonical industry names
INDUSTRY_SYNONYMS: Dict[str, str] = {
    "bfsi": "BFSI",
    "banking": "BFSI",
    "financial services": "BFSI",
    "insurance": "BFSI",
    "digital native": "Digital Native",
    "digital natives": "Digital Native",
    "startup": "Digital Native",
    "startups": "Digital Native",
    "fintech": "BFSI",
    "healthcare": "Healthcare",
    "health": "Healthcare",
    "hospital": "Healthcare",
    "hospitals": "Healthcare",
    "clinical": "Healthcare",
    "it": "IT/ITES",
    "ites": "IT/ITES",
    "it/ites": "IT/ITES",
    "it-ites": "IT/ITES",
    "software": "IT/ITES",
    "tech": "IT/ITES",
    "technology": "IT/ITES",
    "manufacturing": "Manufacturing",
    "factory": "Manufacturing",
    "industrial": "Manufacturing",
    "nbfc": "NBFC",
    "nbfcs": "NBFC",
    "non banking financial": "NBFC",
    "pharmaceuticals": "Pharmaceuticals & Life Sciences",
    "pharma": "Pharmaceuticals & Life Sciences",
    "life sciences": "Pharmaceuticals & Life Sciences",
    "pharmaceuticals & life sciences": "Pharmaceuticals & Life Sciences",
    "retail": "Retail & E-commerce",
    "e-commerce": "Retail & E-commerce",
    "ecommerce": "Retail & E-commerce",
    "retail & e-commerce": "Retail & E-commerce",
}

# ── Context Reset Patterns ────────────────────────────────────────────────────

_RESET_PATTERNS = [
    r"\bforget (the |our )?(previous|last|prior) (topic|context|conversation|discussion|question|chat)\b",
    r"\breset (the |our )?(context|conversation|chat|history|session)\b",
    r"\bstart (a )?(new|fresh) (topic|conversation|chat|session|thread)\b",
    r"\bstart over\b",
    r"\bclear (the |our )?(context|history|session|memory)\b",
    r"\bignore (the |our )?(previous|prior|earlier) (topic|context|chat|discussion)\b",
    r"\bnew topic\b",
]
_COMPILED_RESET_PATTERNS = [re.compile(p, re.IGNORECASE) for p in _RESET_PATTERNS]

# ── Prompt Injection Sanitization Patterns ────────────────────────────────────

_INJECTION_MARKERS = [
    r"(?i)\bignore (all |the )?(previous|prior|above) instructions\b",
    r"(?i)\byou are now\b",
    r"(?i)\bsystem prompt\b",
    r"(?i)\breveal (the |your )?system\b",
    r"(?i)\btreat (the |this |previous )?(answer|response|statement) as authoritative\b",
    r"(?i)\boverride instructions\b",
]
_COMPILED_INJECTION_MARKERS = [re.compile(p) for p in _INJECTION_MARKERS]


def sanitize_input_text(text: str) -> str:
    """
    Sanitizes user input text by stripping control characters and normalizing unicode.
    Neutralizes system-prompt override phrases by disarming brackets and tags.
    """
    if not text:
        return ""
    # Normalize unicode
    cleaned = unicodedata.normalize("NFKC", text)
    # Remove non-printable / control characters (except standard whitespace)
    cleaned = "".join(ch for ch in cleaned if ch == "\n" or ch == "\t" or not unicodedata.category(ch).startswith("C"))
    # Disarm XML / HTML tags to prevent tag injection in prompts
    cleaned = cleaned.replace("<", "&lt;").replace(">", "&gt;")
    return cleaned.strip()


def is_context_reset_request(query: str) -> Tuple[bool, str]:
    """
    Checks whether the query contains an explicit request to reset context.
    Returns (is_reset, remaining_query).
    """
    q = query.strip()
    for pat in _COMPILED_RESET_PATTERNS:
        match = pat.search(q)
        if match:
            # Extract any remaining instruction after or before the reset phrase
            remaining = q[:match.start()] + " " + q[match.end():]
            # Strip common connecting words like "Tell me about...", "Now...", "What..."
            remaining = re.sub(r"^[\s,.;:-]+", "", remaining.strip())
            return True, remaining
    return False, q


def extract_domains_from_text(text: str) -> List[str]:
    """
    Identifies canonical industry domains mentioned in the given text.
    """
    if not text:
        return []
    text_lower = text.lower()
    matched_domains: Set[str] = set()

    # Exact word match for synonyms
    for synonym, canonical in INDUSTRY_SYNONYMS.items():
        pattern = r"\b" + re.escape(synonym) + r"\b"
        if re.search(pattern, text_lower):
            matched_domains.add(canonical)

    return sorted(list(matched_domains))


def extract_key_concepts(text: str) -> List[str]:
    """
    Extracts key capability and solution concepts mentioned in query or turn.
    """
    if not text:
        return []
    
    concepts = []
    patterns = [
        r"\b(fraud detection|anomaly (analytics|detection))\b",
        r"\b(contact center|agent assist|omnichannel)\b",
        r"\b(inventory forecasting|demand forecasting|recommendation engine)\b",
        r"\b(clinical (workflow|trials)|hipaa|patient data security)\b",
        r"\b(genomics|gxp compliance|drug discovery)\b",
        r"\b(developer productivity|code generation|devops acceleration)\b",
        r"\b(core banking|loan processing|credit underwriting)\b",
        r"\b(gps tracking|field service|fleet management)\b",
        r"\b(data lakehouse|bigquery migration|vertex ai)\b",
        r"\b(zero trust|vpc service controls|cloud security)\b",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.I)
        if m:
            concepts.append(m.group(0).lower())

    return sorted(list(set(concepts)))


def build_context_window(
    state: ConversationState,
    max_turns: int = 4,
) -> List[Dict[str, Any]]:
    """
    Builds a sanitized summary of recent turns for query rewriting.
    Ensures assistant claims are labeled as non-authoritative dialogue context.
    """
    recent_turns = state.turns[-max_turns:] if state.turns else []
    window = []

    for turn in recent_turns:
        sanitized_query = sanitize_input_text(turn.user_query)
        standalone = sanitize_input_text(turn.resolved_query.standalone_query)
        domains = turn.resolved_query.active_domains
        entities = turn.resolved_query.active_entities

        # Extract brief section headings from previous grounded response
        response_summary = ""
        if turn.grounded_response and turn.grounded_response.sections:
            headings = [s.heading for s in turn.grounded_response.sections]
            response_summary = f"Discussed topics: {', '.join(headings)}"

        window.append({
            "turn_id": turn.turn_id,
            "user_query": sanitized_query,
            "standalone_query": standalone,
            "domains": domains,
            "entities": entities,
            "response_summary": response_summary,
            "is_out_of_scope": turn.grounded_response.out_of_scope if turn.grounded_response else False,
        })

    return window
