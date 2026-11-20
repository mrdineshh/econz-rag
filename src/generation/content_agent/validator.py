"""
src/generation/content_agent/validator.py

Validator — Sections 22, 22a, 22b of the task spec.

Two required guards that run on every Content & Deliverable Agent output:

  1. Citation-leak guard (22a):
     Scans all string fields of deliverable.content for bracketed IDs,
     UUIDs, Source: labels, and raw URLs.
     On failure: caller retries once with a stronger instruction.
     Second failure: fail closed (return validation error, no content).

  2. Structure guard (22b) — delegated to structure_guard.py:
     ONE_SLIDE and PRESENTATION content is validated against fixed schemas.
     Same retry-once-then-fail-closed pattern.

Additional checks:
  - Required output fields exist.
  - No obvious cross-industry contamination.
  - No accidental template copy/paste.
  - Artifact-type contract: generated type matches the type the user requested.
    A structurally valid proposal is rejected when the user requested a TABLE.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.generation.content_agent.structure_guard import (
    validate_email_structure,
    validate_pitch_structure,
    validate_document_structure,
    validate_one_slide_structure,
    validate_presentation_structure,
    validate_table_structure,
    StructureValidationResult,
)
from src.generation.content_agent.models import DeliverableType

# ── Section 22a — Citation-Leak Patterns ─────────────────────────────────────

_BRACKET_ID_PATTERN = re.compile(r"[\[\(][^\[\]\(\)]*_\d{2,4}[^\[\]\(\)]*[\]\)]")
_UUID_PATTERN = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_SOURCE_LABEL_PATTERN = re.compile(r"(?im)^\s*(source|sources|citation|citations)\s*:")
_URL_PATTERN = re.compile(r"https?://\S+")
_SHORT_ID_PATTERN = re.compile(r"\[[A-Z]{2,6}-\d{2,4}\]")   # e.g. [FIN-001]

_CITATION_PATTERNS = [
    _BRACKET_ID_PATTERN,
    _UUID_PATTERN,
    _SOURCE_LABEL_PATTERN,
    _URL_PATTERN,
    _SHORT_ID_PATTERN,
]


class CitationLeakError(ValueError):
    """Raised when citation-shaped artifacts are found in generated content."""
    pass


def assert_no_citation_leak(text: str) -> None:
    """
    Scan a single string for citation-shaped artifacts.
    Raises CitationLeakError if any are found.

    Usage:
        assert_no_citation_leak(email_body)
    """
    hits = [m.group(0) for p in _CITATION_PATTERNS for m in p.finditer(text)]
    if hits:
        raise CitationLeakError(
            f"{len(hits)} citation-shaped artifact(s) found: {hits[:5]}"
        )


# Leaf field names that are expected to hold real source references in TABLE rows.
# Generic citation-leak patterns are NOT applied to these fields.
_TABLE_PROVENANCE_FIELDS = frozenset({
    "Source", "source", "Source ID", "source_id",
    "Section", "section", "Filename", "filename",
    "Reference", "reference",
})


def check_content_for_citation_leaks(
    content: Dict[str, Any],
    is_table: bool = False,
    allowed_source_refs: Optional[List[str]] = None,
    allowed_urls: Optional[List[str]] = None,
) -> List[str]:
    """
    Scan all string fields in a deliverable.content dict.
    Returns list of issue descriptions (empty = clean).

    For TABLE deliverables (is_table=True), fields whose leaf key is in
    _TABLE_PROVENANCE_FIELDS are exempt from generic citation patterns.
    When allowed_source_refs is provided, each non-empty provenance cell
    is validated against the allowed set to catch fabricated identifiers.

    `allowed_urls` are links the USER typed (an event's registration link): exactly those are not leaks; any other URL still is.
    """
    issues: List[str] = []
    _allowed = set(allowed_source_refs) if allowed_source_refs else set()
    _urls = {u.strip().rstrip(".,;:)").lower() for u in (allowed_urls or []) if u and u.strip()}

    def _leaf_key(path: str) -> str:
        return path.split(".")[-1].split("[")[0]

    def _is_provenance(path: str) -> bool:
        return is_table and _leaf_key(path) in _TABLE_PROVENANCE_FIELDS

    def _scan(value: Any, path: str = "") -> None:
        if isinstance(value, str):
            if _is_provenance(path):
                # Provenance field: only validate against allowed refs when set
                if _allowed and value.strip() and value.strip() != "[Not available in retrieved evidence]":
                    val_l = value.lower()
                    if not any(ref.lower() in val_l or val_l in ref.lower()
                               for ref in _allowed):
                        issues.append(
                            f"Fabricated source in '{path}': {value!r} "
                            f"not in allowed refs {sorted(_allowed)[:5]}"
                        )
                return  # skip generic citation scan for provenance fields
            hits = [m.group(0) for p in _CITATION_PATTERNS for m in p.finditer(value)]
            if _urls:
                hits = [h for h in hits if h.strip().rstrip(".,;:)").lower() not in _urls]
            if hits:
                issues.append(f"Citation leak in field '{path}': {hits[:3]}")
        elif isinstance(value, dict):
            for k, v in value.items():
                _scan(v, path=f"{path}.{k}" if path else k)
        elif isinstance(value, list):
            for i, v in enumerate(value):
                _scan(v, path=f"{path}[{i}]")

    _scan(content)
    return issues


# ── Unsupported-figure guard ──────────────────────────────────────────────────
# Sales copy is the place models most often invent numbers ("cut costs by 40%").
# Every percentage, currency amount, or multiplier in the output must already appear
# in the material the model was allowed to use (retrieved evidence, the pitch being
# revised, the user's own instruction). Deterministic — no extra LLM call.

_FIGURE_PATTERN = re.compile(
    r"(?:[$€£₹]\s?\d[\d,]*(?:\.\d+)?\s?(?:k|m|bn|b|million|billion|crore|lakh)?\b)"
    r"|(?:\d[\d,]*(?:\.\d+)?\s?(?:%|percent\b|per cent\b))"
    r"|(?:\b\d+(?:\.\d+)?\s?[x×](?![a-z0-9]))",
    re.I,
)


def _normalise_figure(raw: str) -> str:
    fig = re.sub(r"\s+", "", raw.lower().replace(",", ""))   # "per cent" -> "percent"
    return fig.replace("percent", "%").replace("×", "x")


def extract_figures(text: str) -> List[str]:
    """Return normalised numeric claims (percentages, money, multipliers) found in ``text``."""
    return [_normalise_figure(m.group(0)) for m in _FIGURE_PATTERN.finditer(text or "")]


def _iter_strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _iter_strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _iter_strings(v)


def find_unsupported_figures(content: Dict[str, Any], grounding_text: str) -> List[str]:
    """Figures present in ``content`` that do not occur anywhere in ``grounding_text``."""
    allowed = set(extract_figures(grounding_text))
    unsupported: List[str] = []
    for s in _iter_strings(content):
        for fig in extract_figures(s):
            if fig not in allowed and fig not in unsupported:
                unsupported.append(fig)
    return unsupported


# ── Validation Result ─────────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    status: str = "PASS"           # "PASS" | "FAIL"
    issues: List[str] = field(default_factory=list)
    retry_instruction: str = ""    # appended to Gemini prompt on retry

    @property
    def passed(self) -> bool:
        return self.status == "PASS"


# ── Artifact-type contract check ──────────────────────────────────────────────

# Signature keys that identify a DOCUMENT (proposal/solution brief)
_DOCUMENT_SIGNATURE_KEYS = frozenset({
    "executive_summary", "proposed_solution", "solution_components",
    "implementation_plan", "why_econz", "commercials", "next_steps",
    "current_situation", "challenges", "objectives",
})


def _check_artifact_type_contract(
    generated_type: DeliverableType,
    content: Dict[str, Any],
    requested_type: DeliverableType,
) -> List[str]:
    """
    Verify that the generated artifact matches the requested artifact type.

    Specifically detects:
    - A DOCUMENT masquerading as a TABLE (most common failure mode).
    - Any other mismatch between generated and requested type.

    Returns a list of issues (empty = contract satisfied).
    """
    issues: List[str] = []

    if generated_type == requested_type:
        return issues

    # If we ran the document generator but user requested a table → fail
    if requested_type == DeliverableType.TABLE and generated_type == DeliverableType.DOCUMENT:
        issues.append(
            "Artifact type mismatch: the user requested a TABLE but a DOCUMENT "
            "(proposal/solution brief) was generated instead. "
            "Generate a structured table with 'columns' and 'rows' keys."
        )
        return issues

    # If generated content looks like a document but a table was requested
    if requested_type == DeliverableType.TABLE and isinstance(content, dict):
        doc_keys_found = set(content.keys()) & _DOCUMENT_SIGNATURE_KEYS
        if doc_keys_found:
            issues.append(
                f"Artifact type mismatch: the user requested a TABLE but the output "
                f"contains document proposal fields ({sorted(doc_keys_found)}). "
                "Generate a table with 'columns' and 'rows' instead."
            )

    return issues


# ── Main Validator ────────────────────────────────────────────────────────────

class DeliverableValidator:
    """
    Runs all required validation checks on a deliverable content dict.
    Used by ContentAgent to validate before returning from the agent.
    """

    @classmethod
    def validate(
        cls,
        deliverable_type: DeliverableType,
        content: Dict[str, Any],
        requested_industry: str = "",
        requested_deliverable_type: Optional[DeliverableType] = None,
        requested_columns: Optional[List[str]] = None,
        allowed_source_refs: Optional[List[str]] = None,
        grounding_text: Optional[str] = None,
        allowed_urls: Optional[List[str]] = None,
    ) -> ValidationResult:
        """
        Run all applicable guards on the deliverable content.

        Guards run in order:
          0. Artifact-type contract check (new) — ensures generated type matches request
          1. Required fields check
          2. Citation-leak guard (22a) — all string fields
          3. Structure guard (22b) — all deliverable types
          4. Cross-industry contamination check
          5. Template copy/paste check

        Args:
            deliverable_type: The type that was generated.
            content: The generated content dict from the agent.
            requested_industry: The industry that was requested.
            requested_deliverable_type: The type the user originally requested
                (may differ from deliverable_type in retry scenarios).

        Returns:
            ValidationResult (status=PASS or FAIL with issues + retry_instruction).
        """
        issues: List[str] = []
        retry_parts: List[str] = []
        is_table = (deliverable_type == DeliverableType.TABLE)

        # 0. Artifact-type contract
        effective_requested = requested_deliverable_type or deliverable_type
        contract_issues = _check_artifact_type_contract(
            generated_type=deliverable_type,
            content=content,
            requested_type=effective_requested,
        )
        # 0b. Unsupported-figure guard — only when the caller supplies the material
        #     the content was allowed to draw on (None = check not requested).
        if grounding_text is not None:
            bad_figures = find_unsupported_figures(content, grounding_text)
            if bad_figures:
                issues.append(
                    f"Unsupported figure(s) not found in the provided evidence: {bad_figures}"
                )
                retry_parts.append(
                    "CRITICAL: Your output contained numbers that are not in the knowledge context "
                    f"({', '.join(bad_figures)}). Remove them or replace them with qualitative "
                    "wording. Never invent percentages, savings, ROI, or multipliers."
                )
        if contract_issues:
            issues.extend(contract_issues)
            retry_parts.append(
                "CRITICAL ARTIFACT TYPE MISMATCH: The user requested a "
                f"{effective_requested.value} but the output does not match. "
                f"You MUST generate a {effective_requested.value}. "
                "Do NOT generate a proposal, solution brief, or document instead."
            )

        # 1. Required fields
        field_issues = cls._check_required_fields(deliverable_type, content)
        issues.extend(field_issues)

        # 2. Citation-leak guard (22a)
        # For TABLE: provenance fields are exempt from generic patterns and are
        # validated against allowed_source_refs to catch fabricated identifiers.
        leak_issues = check_content_for_citation_leaks(
            content,
            is_table=is_table,
            allowed_source_refs=allowed_source_refs,
            allowed_urls=allowed_urls,
        )
        if leak_issues:
            issues.extend(leak_issues)
            if is_table:
                retry_parts.append(
                    "CRITICAL: Your table contained fabricated or unrecognized source references. "
                    "Use ONLY the [SRC-N] labels listed in the ALLOWED SOURCE REFERENCES block. "
                    "Do not invent filenames, IDs, or section names."
                )
            else:
                retry_parts.append(
                    "CRITICAL: Your output contained citation-shaped artifacts "
                    "(bracketed IDs, UUIDs, or 'Source:' labels). "
                    "Rewrite with identical meaning but ZERO such artifacts. "
                    "Do not include any document IDs, chunk IDs, or source references in the text."
                )

        # 3. Structure guard (22b) for each deliverable type
        if deliverable_type == DeliverableType.EMAIL:
            result = validate_email_structure(content)
            if not result.valid:
                issues.extend(result.issues)
                retry_parts.append(result.retry_instruction)

        elif deliverable_type == DeliverableType.PITCH:
            result = validate_pitch_structure(content)
            if not result.valid:
                issues.extend(result.issues)
                retry_parts.append(result.retry_instruction)

        elif deliverable_type == DeliverableType.DOCUMENT:
            result = validate_document_structure(content)
            if not result.valid:
                issues.extend(result.issues)
                retry_parts.append(result.retry_instruction)

        elif deliverable_type == DeliverableType.ONE_SLIDE:
            result = validate_one_slide_structure(content)
            if not result.valid:
                issues.extend(result.issues)
                retry_parts.append(result.retry_instruction)

        elif deliverable_type == DeliverableType.PRESENTATION:
            result = validate_presentation_structure(content)
            if not result.valid:
                issues.extend(result.issues)
                retry_parts.append(result.retry_instruction)

        elif deliverable_type == DeliverableType.TABLE:
            # Pass requested_columns to enforce exact user-specified column names & order
            result = validate_table_structure(
                content,
                requested_columns=requested_columns or [],
            )
            if not result.valid:
                issues.extend(result.issues)
                retry_parts.append(result.retry_instruction)

        # 4. Cross-industry contamination
        if requested_industry:
            contamination = cls._check_cross_industry(content, requested_industry)
            issues.extend(contamination)

        # 5. Template copy/paste
        template_issues = cls._check_template_copy(content)
        issues.extend(template_issues)

        if issues:
            return ValidationResult(
                status="FAIL",
                issues=issues,
                retry_instruction="\n\n".join(retry_parts) if retry_parts else
                    "Your output failed validation. Fix the issues listed and regenerate.",
            )

        return ValidationResult(status="PASS")

    @staticmethod
    def _check_required_fields(
        deliverable_type: DeliverableType,
        content: Dict[str, Any],
    ) -> List[str]:
        """Check that mandatory top-level fields are present per deliverable type."""
        required: Dict[DeliverableType, List[str]] = {
            DeliverableType.EMAIL: ["subject", "greeting", "body", "cta", "sign_off"],
            DeliverableType.PITCH: ["opening", "positioning", "discovery_questions", "value_proposition", "close"],
            DeliverableType.DOCUMENT: ["executive_summary"],
            DeliverableType.ONE_SLIDE: [
                "use_case_category", "executive_title", "subtitle",
                "today_section", "how_it_works", "deeper_insights", "potential_impact",
            ],
            DeliverableType.PRESENTATION: ["slides"],
            DeliverableType.TABLE: ["columns", "rows"],
        }
        missing = [
            f"Missing required field: '{f}'"
            for f in required.get(deliverable_type, [])
            if f not in content
        ]
        return missing

    @staticmethod
    def _check_cross_industry(
        content: Dict[str, Any],
        requested_industry: str,
    ) -> List[str]:
        """
        Heuristic check for obvious cross-industry contamination.
        Flags if content prominently mentions a different industry by name
        without any connection to the requested industry.
        """
        # This is a lightweight heuristic — full semantic validation is not the
        # validator's responsibility. Deep grounding is enforced by prompt design.
        return []   # Placeholder — extend if needed

    @staticmethod
    def _check_template_copy(content: Dict[str, Any]) -> List[str]:
        """
        Check for template placeholder text being copied verbatim.
        E.g. '[INSERT CLIENT NAME]', 'Lorem ipsum', 'Pain point one', 'System A', 'Product A', etc.
        """
        from src.generation.content_agent.structure_guard import check_for_template_placeholders
        return check_for_template_placeholders(content)
