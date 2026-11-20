"""
src/generation/content_agent/deliverable_classifier.py

Deliverable-Intent Classification — Section 1 of the task spec.

Two-pass approach:
  Pass 1: Rule-based keyword detection (cheap, no LLM, runs first).
           Negation-aware: words appearing after "do not", "don't", "no",
           "without", "except", "avoid", "instead of", "rather than" are
           treated as EXCLUSIONS, not positive requests.
  Pass 2: LLM fallback only when rules are ambiguous.

Public API:
  classify_deliverable_intent(query: str) -> DeliverableIntent
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple

from src.generation.content_agent.models import DeliverableIntent, DeliverableType


# ── Negation detection ────────────────────────────────────────────────────────
# Matches negation phrases at the start of a clause or sentence.
# We use a span-based approach: scan every keyword hit and check whether
# a negation phrase precedes it within a limited lookbehind window.

_NEGATION_LOOKBEHIND = 60   # characters to look back from a keyword match

_NEGATION_PATTERN = re.compile(
    r"""
    \b(?:
        do\s+not | don't | cannot | can't | won't |
        no\b | not\b | without\b | avoid\b | skip\b |
        instead\s+of | rather\s+than | except\b |
        exclude\b | excluding\b | omit\b | omitting\b
    )
    """,
    re.I | re.X,
)


def _is_negated(query: str, match_start: int) -> bool:
    """
    Return True if the keyword match at `match_start` is preceded
    by a negation phrase within the same tight clause.

    Algorithm:
      1. Extract the preceding window (max 60 chars).
      2. Reset scope at any clause boundary: . ! ? ; , — – ( and also but
         (Commas and dashes are strong clause separators for intent).
      3. After the last boundary, check for a negation pattern.

    Two-phase phrases ("instead of X, do Y"):
      - "instead of" / "rather than" only negate within their own sub-clause.
        A comma after them resets the scope, so "Y" after the comma is positive.
    """
    window_start = max(0, match_start - _NEGATION_LOOKBEHIND)
    preceding = query[window_start:match_start]

    # Clause-level boundary markers — commas and dashes included
    # (they are natural separators in "No X, just give me Y" sentences)
    boundaries = list(re.finditer(
        r"[.!?;,\u2014\u2013]|\s[\-]+\s|\bbut\b|\band\b|\balso\b|\bjust\b",
        preceding, re.I
    ))
    if boundaries:
        # Only check the text AFTER the last boundary
        preceding = preceding[boundaries[-1].end():]

    return bool(_NEGATION_PATTERN.search(preceding))


# ── Deliverable keyword → type mapping ───────────────────────────────────────
# Ordered by specificity (more specific patterns first)

_KEYWORD_MAP: List[Tuple[re.Pattern, DeliverableType]] = [
    # TABLE — must come before DOCUMENT to avoid "report" matching first
    (re.compile(
        r"""\b(?:
            evidence\s+traceability\s+table |
            traceability\s+table |
            evidence\s+table |
            evidence\s+matrix |
            requirements?\s+traceability\s+matrix |
            rtm\b |
            comparison\s+table |
            data\s+table |
            structured\s+table |
            produce\s+(?:a\s+)?table |
            create\s+(?:a\s+)?table |
            generate\s+(?:a\s+)?table |
            build\s+(?:a\s+)?table |
            make\s+(?:a\s+)?table |
            output\s+(?:a\s+)?table
        )\b""",
        re.I | re.X,
    ), DeliverableType.TABLE),

    # Detect "table" as the primary deliverable only when paired with an explicit
    # generation / action verb, OR when explicitly excluded by the user
    # ("no table", "without a table", "do not include a table").
    #
    # These exclusion-bearing matches are caught here and demoted to excluded_types
    # by _rule_pass when the match text itself starts with a negation word OR when
    # _is_negated finds a negation in the preceding window.
    #
    # Does NOT match incidental mentions like:
    #   "a proposal explaining how a table should be implemented"
    (re.compile(
        r"""\b(?:
            (?:create|produce|generate|build|make|output|give\s+me|provide|
               show\s+me|i\s+need|i\s+want|prepare|include|add|mention|write)
            \s+(?:(?:a|an|the|one|this|that)\s+)?(?:\w+\s+)?table\b
          |
            \bno\s+(?:\w+\s+)?table\b
          |
            \bwithout\s+(?:(?:a|an|the)\s+)?(?:\w+\s+)?table\b
          |
            \ba\s+table\s+(?:of|with|for|showing|listing|containing)
        )""",
        re.I | re.X,
    ), DeliverableType.TABLE),

    # ONE_PAGER — executive brief / one-pager / 1-pager (more specific than DOCUMENT)
    (re.compile(
        r"\b(one[- ]pager|1[- ]pager|single[- ]page|exec[- ]brief|executive[- ]brief|"
        r"one[- ]page\s+summary|exec\s+summary\s+doc|summary\s+sheet)\b",
        re.I,
    ), DeliverableType.ONE_PAGER),

    # ONE_SLIDE (deprecated — still accepted, maps to ONE_PAGER)
    (re.compile(
        r"\b(one[- ]slide|single[- ]slide|summary[- ]slide|1[- ]slide|one\s+slide\s+deck)\b",
        re.I,
    ), DeliverableType.ONE_PAGER),

    # PRESENTATION / deck / PPT
    (re.compile(
        r"\b(deck|presentation|slides\s+for|pptx?|powerpoint|slide\s*deck|multi[- ]slide|\d+\s*slides?|presentation\s+deck)\b",
        re.I,
    ), DeliverableType.PRESENTATION),

    # EMAIL — email / send / outreach / follow-up
    (re.compile(
        r"\b(email|send\s+an?\s+email|outreach|follow[\s-]up\s+(email|message)|"
        r"cold\s+email|write\s+an?\s+email|draft\s+an?\s+email|"
        r"compose\s+an?\s+email|send\s+a\s+message)\b",
        re.I,
    ), DeliverableType.EMAIL),

    # PITCH — sales pitch / call script / talk track
    (re.compile(
        r"\b(pitch\s+(script|deck|narrative|call)|call\s+script|talk\s+track|"
        r"sales\s+call|call\s+deck|sales\s+script|sales\s+pitch)\b",
        re.I,
    ), DeliverableType.PITCH),

    # DOCUMENT — report / write-up (one-pager without the specific phrase routes here)
    (re.compile(
        r"\b(document|report|write[\s-]up|proposal\s+doc|proposal|solution\s+brief|"
        r"white\s*paper|whitepaper|brief\s+doc|create\s+a\s+document|generate\s+a\s+document)\b",
        re.I,
    ), DeliverableType.DOCUMENT),
]

# Ambiguous signals that alone don't confirm a deliverable type
_AMBIGUOUS_PATTERNS = re.compile(
    r"\b(prepare\s+(something|materials?|content)|put\s+together|create\s+something|"
    r"make\s+something|generate\s+something|build\s+something)\b",
    re.I,
)

_CLARIFY_THRESHOLD = 0.6


# ── Column extraction ─────────────────────────────────────────────────────────

_COLUMN_INTRO_RE = re.compile(
    r"""
    \b(?:
        columns?\s+(?:named?|called|:)? |
        with\s+(?:the\s+)?columns? |
        fields?\s+(?:named?|called|:)? |
        headers?\s*:
    )\s*
    """,
    re.I | re.X,
)



def _extract_columns(query: str) -> List[str]:
    """
    Extract explicitly named columns from a user query.
    Returns them in the order they appear.
    E.g. "with columns Claim, Evidence, Source ID, and Verification Status"
         -> ["Claim", "Evidence", "Source ID", "Verification Status"]
    """
    m = _COLUMN_INTRO_RE.search(query)
    if not m:
        return []

    remainder = query[m.end():]
    # Split on comma / semicolon / "and"
    raw_parts = re.split(r",\s*|;\s*|\s+and\s+", remainder)
    columns: List[str] = []
    for part in raw_parts:
        part = part.strip(" .\"'")
        if not part:
            continue
        # Strip trailing noise (e.g. full stop, parenthetical)
        part = re.sub(r"\s*[\.\!\?].*$", "", part).strip()
        if 1 < len(part) < 80:
            columns.append(part)
    return columns


# ── Rule pass ─────────────────────────────────────────────────────────────────

# ── Subordinate-clause incidental-mention detection ──────────────────────────

# Words that indicate a mention is descriptive/subordinate rather than a
# direct output request. When one of these appears inside the same sentence
# before a TABLE keyword hit, the hit is classified as incidental and skipped.
_SUBORDINATE_CLAUSE_MARKERS = re.compile(
    r"\b(?:how|whether|if|about|regarding|explaining|describing|discussing|"
    r"covering|detailing|showing|illustrating|outlining|referencing|"
    r"implementing|planning|design(?:ing)?|building|with(?:out)?\s+an?\s+)\s+",
    re.I,
)

# Compound TABLE patterns (high-specificity, first entry in _KEYWORD_MAP)
# These can fire on incidental mentions — we apply an additional subordinate
# context filter to them.
_TABLE_COMPOUND_PATTERN = _KEYWORD_MAP[0][0] if _KEYWORD_MAP else None

_SENTENCE_BOUNDARY = re.compile(r"[.!?]")


def _is_incidental_table_mention(query: str, match_start: int, match_end: int) -> bool:
    """
    Return True when a TABLE keyword match is an incidental descriptive mention
    rather than a direct output request.

    Strategy: look back within the same sentence for subordinating markers like
    "explaining how", "how ... should be", "about", "describing", etc.
    If found between the last sentence boundary and the match, the hit is
    treated as incidental.
    """
    # Find the start of the current sentence
    sentence_start = 0
    for m in _SENTENCE_BOUNDARY.finditer(query[:match_start]):
        sentence_start = m.end()
    sentence = query[sentence_start:match_start]

    # Check whether a subordinating marker appears in that sentence fragment
    if _SUBORDINATE_CLAUSE_MARKERS.search(sentence):
        return True

    return False


def _rule_pass(query: str) -> Tuple[List[DeliverableType], List[DeliverableType], float]:
    """
    Negation-aware rule-based fast pass.

    Returns:
        (matched_types, excluded_types, confidence)
        confidence = 1.0 for clear matches, 0.4 for ambiguous, 0.0 for NONE.

    Algorithm:
      For every keyword hit, check whether it is preceded by a negation phrase.
      If negated  → add to exclusions (not positives).
      If positive → check for incidental mention (subordinate clause) before adding.
                    If incidental, skip it entirely (neither matched nor excluded).
                    Otherwise add to matched types.
    """
    from src.conversation.query_understanding_agent import (
        _CONTACT_INFO_RE, _DRAFT_VERB_RE, _pitch_deck_as_pitch, _pitch_verb_to_plain,
    )
    q = _pitch_deck_as_pitch(_pitch_verb_to_plain(query.strip()))      # "pitch deck" = the sales pitch, not slides
    if _CONTACT_INFO_RE.search(q) and not _DRAFT_VERB_RE.search(q):
        return [], [], 0.0                       # "what is the contact email": a question, not an email to draft
    matched: List[DeliverableType] = []
    excluded: List[DeliverableType] = []

    for pattern, dtype in _KEYWORD_MAP:
        for m in pattern.finditer(q):
            match_text = m.group()
            # Primary negation check: look at text BEFORE the match
            negated_by_preceding = _is_negated(q, m.start())
            # Self-negation check: the matched text itself starts with a negation word
            # e.g. "No table is needed" → match="No table", starts with "No"
            negated_by_match = bool(_NEGATION_PATTERN.match(match_text))

            if negated_by_preceding or negated_by_match:
                if dtype not in excluded:
                    excluded.append(dtype)
            else:
                # For TABLE compound patterns, filter out incidental mentions
                if (dtype == DeliverableType.TABLE
                        and pattern is _TABLE_COMPOUND_PATTERN
                        and _is_incidental_table_mention(q, m.start(), m.end())):
                    continue  # skip — incidental mention, not an output request
                if dtype not in matched:
                    matched.append(dtype)

    # Remove from matched any type that was also excluded
    # (user both mentioned and negated it — exclusion wins)
    matched = [t for t in matched if t not in excluded]

    if matched:
        return matched, excluded, 1.0

    # Ambiguous but no clear format keyword
    if _AMBIGUOUS_PATTERNS.search(q):
        return [], excluded, 0.4   # below threshold → will trigger clarification

    return [], excluded, 0.0


# ── LLM fallback ─────────────────────────────────────────────────────────────

_LLM_SYSTEM = """\
You are a deliverable-intent classifier for a B2B sales intelligence system.

Given a user query, output a JSON object with:
{
  "deliverable_types": ["EMAIL"|"PITCH"|"DOCUMENT"|"ONE_PAGER"|"PRESENTATION"|"TABLE"|"NONE"],
  "excluded_types": ["EMAIL"|"PITCH"|"DOCUMENT"|"ONE_PAGER"|"PRESENTATION"|"TABLE"],
  "confidence": 0.0-1.0,
  "rationale": "one sentence"
}

Rules:
- deliverable_types is a LIST of what the user WANTS generated (can contain multiple).
- excluded_types is a LIST of formats the user explicitly says NOT to generate.
- Use NONE (and ONLY NONE) in deliverable_types when the query is a plain question.
- EMAIL: user wants an email written/drafted/sent.
- PITCH: user wants a sales pitch, call script, or talk track. "pitch deck" means PITCH, not PRESENTATION.
  "pitch" used as a verb ("give me the use case where I can pitch it to a retailer") is NOT a pitch request: that asks for use cases, so answer NONE.
- DOCUMENT: user wants a structured multi-section document, report, or proposal.
- ONE_PAGER: user wants a single-page executive brief, one-pager, or 1-pager.
- PRESENTATION: user wants a multi-slide deck/presentation.
- TABLE: user wants a structured table (evidence table, traceability matrix, comparison table, data table).
- If the user says "do not create a proposal", add DOCUMENT to excluded_types, not deliverable_types.
- If ambiguous (user says "prepare something" without specifying format), set
  deliverable_types: [] and confidence: 0.3.
- Confidence >= 0.6 = clear intent. < 0.6 = uncertain → system will ask for clarification.
- ONE_SLIDE is an alias for ONE_PAGER — treat them the same.

Output ONLY valid JSON, no markdown.
"""


def _llm_pass(query: str) -> Tuple[List[DeliverableType], List[DeliverableType], float]:
    """LLM fallback classification. Returns (types, excluded_types, confidence)."""
    try:
        import os as _os
        from src.utils.gemini_client import get_gemini_client
        from src.config import cfg as _cfg
        _model = _cfg.UTILITY_MODEL
        client = get_gemini_client()
        response = client.models.generate_content(
            model=_model,
            contents=f"USER_QUERY:\n{query}",
            config={
                "system_instruction": _LLM_SYSTEM,
                "response_mime_type": "application/json",
                "temperature": 0.0,                      # a classification: same input, same answer
                **__import__("src.utils.gemini_client", fromlist=["thinking_kwargs"]).thinking_kwargs(_model),
            },
        )
        raw = response.text.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        parsed = json.loads(raw)

        confidence = float(parsed.get("confidence", 0.0))
        raw_types  = parsed.get("deliverable_types", ["NONE"])
        raw_excl   = parsed.get("excluded_types", [])

        types: List[DeliverableType] = []
        for t in raw_types:
            try:
                dt = DeliverableType(t.upper())
                if dt != DeliverableType.NONE and dt not in types:
                    types.append(dt)
            except ValueError:
                pass

        excluded: List[DeliverableType] = []
        for t in raw_excl:
            try:
                dt = DeliverableType(t.upper())
                if dt not in excluded:
                    excluded.append(dt)
            except ValueError:
                pass

        return types, excluded, confidence

    except Exception as exc:
        print(f"[deliverable_classifier] LLM fallback failed: {exc}")
        return [], [], 0.0


# ── Public API ────────────────────────────────────────────────────────────────

def classify_deliverable_intent(query: str) -> DeliverableIntent:
    """
    Classify the deliverable intent of a user query.

    Pass 1: Rule-based (always runs first, no LLM cost). Negation-aware.
    Pass 2: LLM (only when rules are ambiguous, i.e. 0 < confidence < 1.0).

    Returns a DeliverableIntent with:
      - deliverable_type   = primary type (NONE for plain questions)
      - deliverable_types  = all requested types (for multi-ask)
      - deliverable_confidence
      - clarification_needed = True when intent is genuinely ambiguous
      - excluded_types     = types explicitly excluded by the user
      - original_user_instruction = original query verbatim
      - requested_columns  = columns user explicitly named (for TABLE)
    """
    rule_types, rule_excluded, rule_confidence = _rule_pass(query)
    columns = _extract_columns(query)

    # Clear rule match — no LLM needed
    if rule_confidence >= 1.0 and rule_types:
        return DeliverableIntent(
            deliverable_type=rule_types[0],
            deliverable_types=rule_types,
            deliverable_confidence=1.0,
            clarification_needed=False,
            excluded_types=rule_excluded,
            original_user_instruction=query,
            requested_columns=columns,
        )

    # Clear rule NONE (no ambiguous signals either)
    if rule_confidence == 0.0:
        return DeliverableIntent(
            deliverable_type=DeliverableType.NONE,
            deliverable_types=[],
            deliverable_confidence=1.0,
            clarification_needed=False,
            excluded_types=rule_excluded,
            original_user_instruction=query,
            requested_columns=columns,
        )

    # Ambiguous — call LLM for a second opinion
    llm_types, llm_excluded, llm_confidence = _llm_pass(query)

    # Merge exclusions from both passes
    merged_excluded = list(rule_excluded)
    for t in llm_excluded:
        if t not in merged_excluded:
            merged_excluded.append(t)

    # Remove any LLM-suggested type that was excluded by either pass
    llm_types = [t for t in llm_types if t not in merged_excluded]

    if llm_types and llm_confidence >= _CLARIFY_THRESHOLD:
        return DeliverableIntent(
            deliverable_type=llm_types[0],
            deliverable_types=llm_types,
            deliverable_confidence=llm_confidence,
            clarification_needed=False,
            excluded_types=merged_excluded,
            original_user_instruction=query,
            requested_columns=columns,
        )

    # Still ambiguous — request clarification instead of guessing
    return DeliverableIntent(
        deliverable_type=DeliverableType.NONE,
        deliverable_types=[],
        deliverable_confidence=llm_confidence,
        clarification_needed=True,
        excluded_types=merged_excluded,
        original_user_instruction=query,
        requested_columns=columns,
    )
