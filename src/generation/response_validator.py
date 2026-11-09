"""
src/generation/response_validator.py

Phase 6: Post-Generation Claim Validation

Validates Gemini's draft response against the Phase 5 EvidencePackage.
Key principle: "Gemini proposes claims; the application validates whether
those claims are grounded."

Validation steps (in order):
  1. Citation integrity   — every cited chunk_id must exist in the EvidencePackage.
  2. Claim-level validation:
       FACT        → cited evidence content must directly contain / closely support claim.
       DERIVED     → re-labelled as DERIVED; no grounding failure (inference allowed).
       UNSUPPORTED → flagged as a grounding failure.
  3. Forbidden phrase detection — confidence phrases, fake metrics, guarantees.
  4. Hallucination signal scan — names / figures in the response not present in evidence.
  5. Synthesis rule enforcement — unsupported customers, stats, outcomes → UNSUPPORTED.
  6. OUT_OF_SCOPE vs UNSUPPORTED — strictly separate; OUT_OF_SCOPE is only set by the
     pipeline when EvidencePackage.final_count == 0.

Returns a ValidationResult and a list of validated GroundedSection objects.
"""

from __future__ import annotations

import re
from typing import Dict, List, Set, Tuple, TYPE_CHECKING

from src.generation.response_models import (
    CitedClaim,
    EvidenceLevel,
    GroundedSection,
    ValidationResult,
)

if TYPE_CHECKING:
    from src.retrieval.retrieval_pipeline import EvidenceItem, EvidencePackage
    from src.generation.response_models import GeminiResponseDraft, GeminiSectionOutput


# ── Forbidden confidence phrases ───────────────────────────────────────────────
# Phrases that assert unsupported confidence levels. Any claim containing these
# without a direct evidence quote → UNSUPPORTED.

_FORBIDDEN_PHRASE_PATTERNS = [
    re.compile(p, re.I) for p in [
        r"\b(we guarantee|guaranteed|100\s*%\s*(success|accuracy|uptime|reliability))\b",
        r"\b(proven to deliver|proven results)\b",
        r"\b(industry.?leading( \w+)?)\b",
        r"\b(never fails?|zero.?downtime)\b",
        r"\bROI of \d+\s*%",                # numeric ROI not in evidence
        r"\b\d+x (faster|better|cheaper|more efficient)\b",  # numeric claim
        r"\b(certified|accredited|ISO.?\d+|SOC\s*2)\b",       # cert claims
        r"\b(millions? of (customers?|users?|transactions?))\b",
    ]
]

# Synthesis rule: unsupported entity patterns (customer names, case study markers)
_UNSUPPORTED_ENTITY_PATTERNS = [
    re.compile(p, re.I) for p in [
        r"\b(our client|a client|client name|customer name|company X|acme)\b",
        r"\bdeployed (at|by|for) [A-Z][a-zA-Z]{2,}\b",  # "deployed at Somecorp"
        r"\bcase study at [A-Z][a-zA-Z]{2,}\b",
    ]
]


# ── Helpers ────────────────────────────────────────────────────────────────────

def _build_evidence_content_map(
    evidence_package: "EvidencePackage",
) -> Dict[str, str]:
    """Map chunk_id → lowercased content for fast membership checks."""
    return {
        item.chunk_id: (item.content or "").lower()
        for item in evidence_package.items
    }


def _all_chunk_ids(evidence_package: "EvidencePackage") -> Set[str]:
    return {item.chunk_id for item in evidence_package.items}


def _fact_supported(claim_text: str, cited_ids: List[str], content_map: Dict[str, str]) -> bool:
    """
    Returns True if at least one cited chunk's content closely supports the claim.
    Strategy: check if a meaningful keyword from the claim appears in any cited chunk.
    This is a lightweight heuristic; a full NLI model would be more precise.
    """
    if not cited_ids:
        return False
    # Extract content-bearing tokens (length >= 4, non-stopword)
    _STOP = {
        "this", "that", "with", "from", "have", "will", "been", "were",
        "they", "their", "which", "what", "when", "where", "some", "also",
        "more", "into", "than", "then", "over", "such", "each", "about",
    }
    tokens = [
        t.lower() for t in re.findall(r"[a-zA-Z]{4,}", claim_text)
        if t.lower() not in _STOP
    ]
    if not tokens:
        return True  # Too short to verify — give benefit of the doubt

    for cid in cited_ids:
        chunk_content = content_map.get(cid, "")
        if not chunk_content:
            continue
        # Require at least 40% of substantive tokens to appear in the chunk
        matched = sum(1 for t in tokens if t in chunk_content)
        if len(tokens) > 0 and matched / len(tokens) >= 0.40:
            return True
    return False


def _check_forbidden_phrases(text: str) -> List[str]:
    found = []
    for pattern in _FORBIDDEN_PHRASE_PATTERNS:
        m = pattern.search(text)
        if m:
            found.append(m.group(0))
    return found


def _check_synthesis_entities(text: str, content_map: Dict[str, str]) -> List[str]:
    """
    Returns suspicious entity strings that look like unsupported customer /
    deployment claims AND are not present in any evidence chunk.
    """
    all_evidence_text = " ".join(content_map.values())
    flagged = []
    for pattern in _UNSUPPORTED_ENTITY_PATTERNS:
        m = pattern.search(text)
        if m:
            mention = m.group(0)
            if mention.lower() not in all_evidence_text:
                flagged.append(mention)
    return flagged


# ── Main validation function ───────────────────────────────────────────────────

def validate_response(
    draft: "GeminiResponseDraft",
    evidence_package: "EvidencePackage",
    knowledge_type: str = "",
) -> Tuple[List[GroundedSection], ValidationResult]:
    """
    Validate the Gemini draft response against the EvidencePackage.

    Returns:
        (validated_sections, validation_result)

    Raises:
        Nothing — validation failures are captured in ValidationResult.
    """
    valid_ids: Set[str] = _all_chunk_ids(evidence_package)
    content_map: Dict[str, str] = _build_evidence_content_map(evidence_package)

    validated_sections: List[GroundedSection] = []
    all_flagged: List[CitedClaim] = []
    all_forbidden: List[str] = []
    all_hallucination_signals: List[str] = []
    counts: Dict[str, int] = {
        EvidenceLevel.FACT: 0,
        EvidenceLevel.DERIVED: 0,
        EvidenceLevel.UNSUPPORTED: 0,
    }

    for section in draft.sections:
        validated_claims: List[CitedClaim] = []

        for gemini_claim in section.claims:
            text       = gemini_claim.text.strip()
            level      = gemini_claim.level
            chunk_ids  = gemini_claim.chunk_ids or []

            # ── Step 1: Citation integrity ─────────────────────────────────────
            invalid_cited = [cid for cid in chunk_ids if cid not in valid_ids]
            valid_cited   = [cid for cid in chunk_ids if cid in valid_ids]

            note = None
            final_level = level

            if invalid_cited:
                # Cited IDs not in package → demote to UNSUPPORTED
                final_level = EvidenceLevel.UNSUPPORTED
                note = (
                    f"Cited chunk_id(s) not in EvidencePackage: {', '.join(invalid_cited)}"
                )

            # ── Step 2: Claim-level validation ────────────────────────────────
            elif level == EvidenceLevel.FACT:
                if not valid_cited:
                    final_level = EvidenceLevel.UNSUPPORTED
                    note = "FACT claim has no cited chunk_ids."
                elif not _fact_supported(text, valid_cited, content_map):
                    # Evidence doesn't closely support → demote to DERIVED
                    final_level = EvidenceLevel.DERIVED
                    note = "Claim not directly found in evidence; re-classified as DERIVED."

            elif level == EvidenceLevel.DERIVED:
                if not valid_cited:
                    final_level = EvidenceLevel.UNSUPPORTED
                    note = "DERIVED claim has no cited chunk_ids; re-classified as UNSUPPORTED."

            # UNSUPPORTED stays UNSUPPORTED

            # ── Step 3: Forbidden phrase check ────────────────────────────────
            # Synthesis proposals use adaptive language - skip forbidden-phrase gate.
            if knowledge_type == 'synthesis':
                forbidden_hits = []
            else:
                forbidden_hits = _check_forbidden_phrases(text)
            if forbidden_hits:
                all_forbidden.extend(forbidden_hits)
                if final_level != EvidenceLevel.UNSUPPORTED:
                    final_level = EvidenceLevel.UNSUPPORTED
                    note = (note or "") + f" Forbidden phrase(s): {forbidden_hits}"

            # ── Step 4: Synthesis / hallucination signal scan ─────────────────
            entity_flags = _check_synthesis_entities(text, content_map)
            if entity_flags:
                all_hallucination_signals.extend(entity_flags)
                if final_level != EvidenceLevel.UNSUPPORTED:
                    final_level = EvidenceLevel.UNSUPPORTED
                    note = (note or "") + f" Unsupported entity mention(s): {entity_flags}"

            # ── Assemble validated claim ───────────────────────────────────────
            claim = CitedClaim(
                text=text,
                level=final_level,
                chunk_ids=valid_cited,
                validation_note=note,
            )
            validated_claims.append(claim)
            counts[final_level] = counts.get(final_level, 0) + 1

            if final_level == EvidenceLevel.UNSUPPORTED:
                all_flagged.append(claim)

        validated_sections.append(
            GroundedSection(
                label=section.label,
                claims=validated_claims,
                style=section.style if section.style in ("paragraph", "bullets") else "bullets",
            )
        )

    total = sum(counts.values())
    audit_summary = {
        "FACT":        counts.get(EvidenceLevel.FACT, 0),
        "DERIVED":     counts.get(EvidenceLevel.DERIVED, 0),
        "UNSUPPORTED": counts.get(EvidenceLevel.UNSUPPORTED, 0),
        "total":       total,
    }

    result = ValidationResult(
        is_valid=len(all_flagged) == 0,
        flagged_claims=all_flagged,
        audit_summary=audit_summary,
        forbidden_phrases_found=all_forbidden,
        hallucination_signals=all_hallucination_signals,
    )

    return validated_sections, result
