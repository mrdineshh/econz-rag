"""
src/generation/response_validator.py

Phase 6: Post-Generation Claim Validation

Validates Gemini's draft response against the Phase 5 EvidencePackage.
Key principle: "Gemini proposes claims; the application validates whether
those claims are grounded."

(CLAIM_VERIFY_MODE=legacy restores the earlier validator: a FACT needs 40% of its words in a cited chunk, a DERIVED claim needs only a citation, a
guarantee / certification / metric phrase is blocked even when the evidence states it. It is the rollback for this redesign.)

Validation steps (in order):
  1. Citation integrity   — every cited chunk_id must exist in the EvidencePackage.
  2. Claim verification (src/generation/claim_verifier.py), for EVERY claim that cites something, FACT or DERIVED, against ALL the chunks it
     cites:
       figures / names / acronyms the claim uses that its cited text lacks   → UNSUPPORTED (a fabrication)
       says the opposite of its source                                       → UNSUPPORTED
       about something else than what it cites (by meaning)                  → UNSUPPORTED
       partly backed, or the cited sources disagree                          → a FACT becomes DERIVED (shown as reasoning, not as fact)
       backed (a paraphrase counts: it is judged by meaning, not by words)   → keeps its label
     DERIVED is inference, so it need not be entailed, but it must still be about its source and may not bring in a figure or name of its own.
  3. Forbidden phrase detection — guarantees, certifications, invented metrics: blocked unless the cited evidence itself states them.
  4. Hallucination signal scan — customer / deployment claims that are not in the evidence.
  5. OUT_OF_SCOPE vs UNSUPPORTED — strictly separate; OUT_OF_SCOPE is only set by the pipeline when EvidencePackage.final_count == 0.

Returns a ValidationResult and a list of validated GroundedSection objects. Each validated claim carries the `support` measured for it.
"""

from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Set, Tuple, TYPE_CHECKING

from src.generation import claim_verifier as cv
from src.generation.response_models import (
    CitedClaim,
    EvidenceLevel,
    GroundedSection,
    ValidationResult,
)

if TYPE_CHECKING:
    from src.retrieval.retrieval_pipeline import EvidenceItem, EvidencePackage
    from src.generation.response_models import GeminiResponseDraft, GeminiSectionOutput


# ── Helpers ────────────────────────────────────────────────────────────────────

def _all_chunk_ids(evidence_package: "EvidencePackage") -> Set[str]:
    return {item.chunk_id for item in evidence_package.items}


def _text_of(evidence_package: "EvidencePackage", ids: List[str]) -> str:
    wanted = set(ids)
    return " ".join((item.content or "") for item in evidence_package.items if item.chunk_id in wanted).lower()


def _legacy_fact_supported(claim_text: str, cited_ids: List[str], content_map: Dict[str, str]) -> bool:
    """
    The earlier test (CLAIM_VERIFY_MODE=legacy): a FACT is supported when at least 40% of its substantive words appear in one cited chunk. It judges by
    wording, so a faithful paraphrase fails it; it is kept only so the redesign can be rolled back.
    """
    if not cited_ids:
        return False
    stop = {"this", "that", "with", "from", "have", "will", "been", "were", "they", "their", "which", "what", "when", "where", "some", "also",
            "more", "into", "than", "then", "over", "such", "each", "about"}
    tokens = [w.lower() for w in re.findall(r"[a-zA-Z]{4,}", claim_text) if w.lower() not in stop]
    if not tokens:
        return True
    for cid in cited_ids:
        chunk = content_map.get(cid, "")
        if chunk and sum(1 for w in tokens if w in chunk) / len(tokens) >= 0.40:
            return True
    return False


def _check_forbidden_phrases(text: str, cited_text: str = "") -> List[str]:
    """Guarantee / certification / metric phrases in the claim that the cited evidence does not itself state."""
    return [hit for hit in cv.forbidden_phrases(text) if hit.lower() not in (cited_text or "").lower()]


def _check_synthesis_entities(text: str, all_evidence_text: str) -> List[str]:
    """Customer / deployment mentions that look invented AND are not in any evidence chunk."""
    return [m for m in cv.entity_mentions(text) if m.lower() not in (all_evidence_text or "").lower()]


# ── Main validation function ───────────────────────────────────────────────────

def validate_response(
    draft: "GeminiResponseDraft",
    evidence_package: "EvidencePackage",
    knowledge_type: str = "",
    embedder: Optional[Callable] = None,
    judge: Optional[Callable] = None,
) -> Tuple[List[GroundedSection], ValidationResult]:
    """
    Validate the Gemini draft response against the EvidencePackage.

    `embedder` / `judge` replace the embedding service and the small model for the meaning checks (tests; None uses the configured ones).

    Returns:
        (validated_sections, validation_result)

    Raises:
        Nothing — validation failures are captured in ValidationResult.
    """
    from src.config import cfg
    legacy = cfg.CLAIM_VERIFY_MODE == "legacy"          # the earlier validator: wording overlap for a FACT, nothing for a DERIVED, phrases always blocked
    valid_ids: Set[str] = _all_chunk_ids(evidence_package)
    all_evidence_text = " ".join((item.content or "") for item in evidence_package.items).lower()
    content_map: Dict[str, str] = {item.chunk_id: (item.content or "").lower() for item in evidence_package.items} if legacy else {}

    # One verification pass over every statement that cites something real (one embedding request, one optional judge call).
    to_verify: List[Tuple[str, List[str]]] = []
    slot: Dict[Tuple[int, int], int] = {}
    for si, section in enumerate(draft.sections):
        for ci, claim in enumerate(section.claims):
            ids = [c for c in (claim.chunk_ids or []) if c in valid_ids]
            invalid = [c for c in (claim.chunk_ids or []) if c not in valid_ids]
            if not legacy and claim.level != EvidenceLevel.UNSUPPORTED and ids and not invalid and cv.is_statement(claim.text):
                slot[(si, ci)] = len(to_verify)
                to_verify.append((claim.text, ids))
    verdicts = cv.verify_claims(to_verify, evidence_package.items, embedder=embedder, judge=judge) if to_verify else []

    validated_sections: List[GroundedSection] = []
    all_flagged: List[CitedClaim] = []
    all_forbidden: List[str] = []
    all_hallucination_signals: List[str] = []
    counts: Dict[str, int] = {
        EvidenceLevel.FACT: 0,
        EvidenceLevel.DERIVED: 0,
        EvidenceLevel.UNSUPPORTED: 0,
    }

    for si, section in enumerate(draft.sections):
        validated_claims: List[CitedClaim] = []

        for ci, gemini_claim in enumerate(section.claims):
            text       = gemini_claim.text.strip()
            level      = gemini_claim.level
            chunk_ids  = gemini_claim.chunk_ids or []

            # ── Step 1: Citation integrity ─────────────────────────────────────
            invalid_cited = [cid for cid in chunk_ids if cid not in valid_ids]
            valid_cited   = [cid for cid in chunk_ids if cid in valid_ids]

            note = None
            final_level = level
            support: Optional[float] = None

            if invalid_cited:
                # Cited IDs not in package → demote to UNSUPPORTED
                final_level = EvidenceLevel.UNSUPPORTED
                note = (
                    f"Cited chunk_id(s) not in EvidencePackage: {', '.join(invalid_cited)}"
                )
                support = 0.0

            elif level in (EvidenceLevel.FACT, EvidenceLevel.DERIVED) and not valid_cited:
                final_level = EvidenceLevel.UNSUPPORTED
                note = ("FACT claim has no cited chunk_ids." if level == EvidenceLevel.FACT
                        else "DERIVED claim has no cited chunk_ids; re-classified as UNSUPPORTED.")
                support = 0.0

            elif legacy and level == EvidenceLevel.FACT and not _legacy_fact_supported(text, valid_cited, content_map):
                final_level = EvidenceLevel.DERIVED
                note = "Claim not directly found in evidence; re-classified as DERIVED."

            # ── Step 2: Claim verification against everything the claim cites ──
            elif (si, ci) in slot:
                verdict = verdicts[slot[(si, ci)]]
                support = verdict.support
                if verdict.blocked and not (knowledge_type == "synthesis" and not verdict.missing and verdict.status == cv.UNSUPPORTED):
                    # (a synthesis proposal may go beyond its sources in topic, never in figures, names or against them)
                    final_level = EvidenceLevel.UNSUPPORTED
                    note = f"Not backed by the cited evidence: {verdict.note}"
                    if verdict.missing:
                        all_hallucination_signals.extend(verdict.missing)
                elif level == EvidenceLevel.FACT and verdict.status != cv.SUPPORTED:
                    final_level = EvidenceLevel.DERIVED
                    note = f"Claim not directly backed by its evidence; re-classified as DERIVED. {verdict.note}".strip()
                elif verdict.reasons:
                    note = verdict.note

            # UNSUPPORTED stays UNSUPPORTED

            # ── Step 3: Forbidden phrase check ────────────────────────────────
            # Synthesis proposals use adaptive language - skip forbidden-phrase gate.
            if knowledge_type == 'synthesis':
                forbidden_hits = []
            else:
                forbidden_hits = _check_forbidden_phrases(text, "" if legacy else _text_of(evidence_package, valid_cited))
            if forbidden_hits:
                all_forbidden.extend(forbidden_hits)
                if final_level != EvidenceLevel.UNSUPPORTED:
                    final_level = EvidenceLevel.UNSUPPORTED
                    note = (note or "") + f" Forbidden phrase(s): {forbidden_hits}"
                    support = 0.0

            # ── Step 4: Synthesis / hallucination signal scan ─────────────────
            entity_flags = _check_synthesis_entities(text, all_evidence_text)
            if entity_flags:
                all_hallucination_signals.extend(entity_flags)
                if final_level != EvidenceLevel.UNSUPPORTED:
                    final_level = EvidenceLevel.UNSUPPORTED
                    note = (note or "") + f" Unsupported entity mention(s): {entity_flags}"
                    support = 0.0

            # ── Assemble validated claim ───────────────────────────────────────
            claim = CitedClaim(
                text=text,
                level=final_level,
                chunk_ids=valid_cited,
                validation_note=note,
                support=support,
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
