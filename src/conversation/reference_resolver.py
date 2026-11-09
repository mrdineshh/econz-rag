"""
src/conversation/reference_resolver.py

Phase 7: Reference Resolver & Ambiguity Detector

Identifies anaphoric pronouns and demonstrative references in user queries
(e.g., 'that', 'it', 'those', 'the previous solution', 'the second option').

Rules:
  1. If an unambiguous antecedent exists in the previous turn, resolve it.
  2. If MULTIPLE distinct concepts exist in the prior turn and the user's reference
     is ambiguous (e.g., 'Tell me more about that' when turn 1 discussed two topics),
     do NOT guess arbitrarily. Return is_ambiguous=True and trigger a clarification request.
  3. Grounding rule: Antecedents are used strictly to clarify query intent, never as
     authoritative factual evidence.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from src.conversation.conversation_models import (
    ConversationState,
    ResolvedReference,
)
from src.conversation.context_manager import (
    extract_domains_from_text,
    extract_key_concepts,
)

# ── Anaphoric Pronouns and Demonstrative Patterns ─────────────────────────────

_PRONOUN_PATTERNS = [
    (r"\b(how (could|can|does|would) (that|this|it) apply to ([a-zA-Z\s&/-]+))\b", "apply_to"),
    (r"\b(compare (those|these|it|them) with ([a-zA-Z\s&/-]+))\b", "compare_with"),
    (r"\b(tell me more about (that|this|it|them|those))\b", "tell_more"),
    (r"\b(how can (that|this|it) be implemented)\b", "implement"),
    (r"\b(what about (that|this|it))\b", "what_about"),
    (r"\b(the previous (solution|capability|use case|topic|architecture|approach))\b", "prev_noun"),
    (r"\b(that (capability|solution|approach|system|technology))\b", "that_noun"),
    (r"\b(those (capabilities|solutions|approaches|systems|use cases))\b", "those_noun"),
    (r"\b(that|this|it|those|these)\b", "bare_pronoun"),
]

_COMPILED_PRONOUNS = [(re.compile(p, re.IGNORECASE), name) for p, name in _PRONOUN_PATTERNS]


def detect_references(query: str) -> List[Tuple[str, str]]:
    """
    Detects reference phrases in user query.
    Returns list of (matched_phrase, pattern_category) with overlapping sub-matches suppressed.
    """
    all_spans = []
    for pat, name in _COMPILED_PRONOUNS:
        for m in pat.finditer(query):
            all_spans.append((m.start(), m.end(), m.group(0), name))

    # Sort spans by length descending (longest match first)
    all_spans.sort(key=lambda s: (-(s[1] - s[0]), s[0]))

    chosen_spans = []
    for start, end, phrase, name in all_spans:
        # Check if overlaps with already chosen span
        overlaps = False
        for c_start, c_end, _, _ in chosen_spans:
            if not (end <= c_start or start >= c_end):
                overlaps = True
                break
        if not overlaps:
            chosen_spans.append((start, end, phrase, name))

    # Return in appearance order
    chosen_spans.sort(key=lambda s: s[0])
    return [(phrase, name) for _, _, phrase, name in chosen_spans]


def resolve_references_in_query(
    query: str,
    state: Optional[ConversationState],
) -> Tuple[List[ResolvedReference], bool, Optional[str]]:
    """
    Resolves pronouns and demonstratives in query against conversation state.

    Returns:
        (resolved_references_list, is_ambiguous, clarification_prompt)
    """
    if not state or not state.turns:
        # First turn: pronouns cannot refer to prior turns
        return [], False, None

    last_turn = state.get_last_turn()
    if not last_turn:
        return [], False, None

    raw_matches = detect_references(query)
    if not raw_matches:
        return [], False, None

    # Analyze prior turn context
    prior_query = last_turn.user_query
    prior_standalone = last_turn.resolved_query.standalone_query
    prior_domains = last_turn.resolved_query.active_domains
    prior_entities = last_turn.resolved_query.active_entities

    # Extract distinct topics / capabilities from prior turn
    prior_concepts = extract_key_concepts(prior_standalone + " " + prior_query)
    
    # Also check if prior turn had multiple conjoined domains (e.g. "BFSI and Healthcare")
    multiple_prior_domains = len(prior_domains) > 1

    # Check for conjunction of multiple distinct concepts in prior query
    has_multiple_concepts = (
        len(prior_concepts) >= 2 or
        (" and " in prior_query.lower() and len(prior_domains) >= 2) or
        (" versus " in prior_query.lower() or " vs " in prior_query.lower())
    )

    resolved_refs: List[ResolvedReference] = []

    for phrase, category in raw_matches:
        phrase_lower = phrase.lower()

        # Check if query has an ambiguous bare pronoun reference with multiple antecedents
        if category in ("bare_pronoun", "implement", "tell_more", "what_about") and has_multiple_concepts:
            # Check if current query provides a specific disambiguating domain or keyword
            current_domains = extract_domains_from_text(query)
            if not current_domains:
                # Ambiguous reference detected!
                concept_list_str = " or ".join(prior_domains if prior_domains else prior_concepts)
                clarification_msg = (
                    f"Your request refers to '{phrase}', but multiple topics were discussed in the previous turn "
                    f"({concept_list_str}). Could you clarify which specific topic or capability you would like to focus on?"
                )
                ambiguous_ref = ResolvedReference(
                    original_phrase=phrase,
                    resolved_to="[AMBIGUOUS]",
                    confidence=0.0,
                    is_ambiguous=True,
                )
                return [ambiguous_ref], True, clarification_msg

        # Determine best antecedent
        resolved_antecedent = ""
        confidence = 0.85

        if category == "compare_with":
            # e.g., "Compare those with BFSI" after "What are the healthcare AI capabilities?"
            if prior_domains:
                domain_name = prior_domains[0]
                resolved_antecedent = f"{domain_name} capabilities and solutions"
            elif prior_concepts:
                resolved_antecedent = f"{', '.join(prior_concepts)} capabilities"
            else:
                resolved_antecedent = prior_standalone
            confidence = 0.95

        elif category == "apply_to":
            # e.g., "How could that apply to healthcare?"
            if prior_concepts:
                resolved_antecedent = f"Econz {', '.join(prior_concepts)} capabilities"
            elif prior_domains:
                resolved_antecedent = f"Econz {prior_domains[0]} capabilities"
            else:
                resolved_antecedent = prior_standalone
            confidence = 0.90

        else:
            # General pronoun / demonstrative
            if prior_concepts:
                resolved_antecedent = f"Econz {', '.join(prior_concepts)}"
            elif prior_domains:
                resolved_antecedent = f"Econz {prior_domains[0]} solutions"
            else:
                resolved_antecedent = prior_standalone
            confidence = 0.80

        if resolved_antecedent:
            resolved_refs.append(
                ResolvedReference(
                    original_phrase=phrase,
                    resolved_to=resolved_antecedent,
                    confidence=confidence,
                    is_ambiguous=False,
                )
            )

    return resolved_refs, False, None
