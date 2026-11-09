"""
src/generation/generator.py

Calls Gemini gemini-2.5-flash with the assembled prompt.
Validates the structured JSON response against the output schema.
Returns a GenerationResult dataclass with structured data and related files info.

Schema notes:
  - email_draft is Optional — None when include_email=False (default pitch).
  - email_draft now uses a sectioned format: subject / intro / main_content / closing.
  - output_flags carries the include_email / include_deck booleans so the API
    layer can forward them to the UI without re-running the classifier.
"""

import os
import json
from dataclasses import dataclass, field
from pydantic import BaseModel
from typing import Optional


from src.generation.innovation_trace import build_innovation_trace
from src.generation.response_normalizer import normalize_response


# ── Pydantic output schema (matches the UI data shape) ────────────────────────

class SummaryCard(BaseModel):
    title: str
    body: str
    citation: Optional[str] = None
    verified: bool = True


class EmailCard(BaseModel):
    """
    Sectioned email draft — four distinct fields instead of a flat body string.
    Each section maps to a rendered block in the UI.
    """
    subject: str
    intro: str          # 1-2 sentences: greet by client name + company context
    main_content: str   # 3-5 sentences: problem → solution → differentiator, source-tagged
    closing: str        # 1 sentence CTA
    citation: Optional[str] = None
    verified: bool = True


class FlaggedClaim(BaseModel):
    text: str
    reason: str


class SourceBuildingBlock(BaseModel):
    """
    One atomic fact / capability drawn from a source document used as a
    building block in a synthesis response.
    """
    doc_id: str    # e.g. "FIN-001"
    fact_used: str # short description of which specific fact was used


class AlternativeUseCandidate(BaseModel):
    """
    A concise representation of an alternative innovation candidate.
    """
    idea_title: str
    target_industry: str
    target_user_or_buyer: str
    summary: str
    source_doc_ids: list[str] = []


class SynthesisOutput(BaseModel):
    """
    Schema for SYNTHESIS mode responses.
    Describes a NEW business application or workflow derived from grounded Econz capabilities.
    Every building block must be cited.
    """
    idea_title: str                              # Punchy title for the synthesized use case
    rationale: str                               # 2-3 sentences: why these sources combine to suggest this idea
    new_use_case_description: str                # 1 paragraph: the full synthesized idea & workflow
    source_building_blocks: list[SourceBuildingBlock]  # every source fact/capability used
    flagged_extrapolations: list[str] = []       # claims that assert unsupported Econz capabilities
    overall_status: str = "grounded_synthesis"   # "grounded_synthesis" | "speculative"
    one_slide_summary: Optional[SummaryCard] = None
    email_draft: Optional[EmailCard] = None
    # Additive Module 7 enhancements (optional with defaults for backward compatibility)
    target_industry: Optional[str] = None
    target_user_or_buyer: Optional[str] = None
    business_problem: Optional[str] = None
    novelty_rationale: Optional[str] = None
    assumptions: list[str] = []
    creative_inferences: list[str] = []
    alternative_ideas: list[AlternativeUseCandidate] = []


class ChatOutput(BaseModel):
    """
    Schema for conversational discovery / suggestion turns (Intents A, B, C).
    """
    chat_response: str


class FallbackSummarySection(BaseModel):
    """Five-section pitch body used by both TOPIC_COVERED and NO_MATCH paths."""
    title: str
    problem: str
    solution: str
    why_different: str
    proof_point: str


class FallbackPitchOutput(BaseModel):
    """
    Schema for TOPIC_COVERED and NO_MATCH fallback generation paths.

    overall_status values:
      "topic_informed" — patterns are DB-backed but config not validated (TOPIC_COVERED)
      "unverified"     — AI-drafted, no DB coverage for this topic (NO_MATCH)

    Confidence tags are embedded inline in each section's text string:
      [Domain pattern: DOC_ID, DOC_ID]  — repeating pattern across 2+ cluster docs
      [Grounded: DOC_ID]                — single-source direct reuse
      [Generated]                       — no supporting document
    """
    one_slide_summary: FallbackSummarySection
    email_draft: Optional[EmailCard] = None
    # one of these will be populated depending on the path
    topic_cluster_doc_ids: list[str] = []      # TOPIC_COVERED: cluster docs used
    related_snippet_doc_ids: list[str] = []    # NO_MATCH: adjacent snippets referenced
    overall_status: str                         # "topic_informed" | "unverified"
    flagged_claims: list[FlaggedClaim] = []
    status_line: str = ""


class GenerationOutput(BaseModel):
    matched_source_label: str
    one_slide_summary: SummaryCard
    email_draft: Optional[EmailCard] = None   # None for default pitch (opt-in only)
    overall_status: str                        # "verified" | "flagged" | "template_match"
    flagged_claims: list[FlaggedClaim] = []


# ── Result dataclass returned to the caller ────────────────────────────────────

@dataclass
class GenerationResult:
    user_query:    str
    output_type:   str
    output:        dict           # validated GenerationOutput or ChatOutput as dict
    sources:       list[str]      # doc_ids used
    related_files: list[dict] = field(default_factory=list)
    output_flags:  dict = field(default_factory=lambda: {
        "include_email": False,
        "include_deck": False,
    })
    company_context:     dict | None = None  # enriched prospect info
    source_quality_note: str = "case_study"  # "case_study" | "mixed" | "template_only"
    raw_response:  str = ""
    error:         str = ""
    # ── Fallback pipeline additions ─────────────────────────────────────────────
    retrieval_verdict:   str = "MATCH"        # "MATCH" | "TOPIC_COVERED" | "NO_MATCH"
    topic_cluster_count: int = 0              # number of distinct docs in the vertical
    structured_evidence: list[dict] = field(default_factory=list)
    capability_map:      dict | None = None
    innovation_candidates: list[dict] = field(default_factory=list)
    novelty_results:     list[dict] = field(default_factory=list)
    grounding_validations: list[dict] = field(default_factory=list)
    candidate_selection: dict | None = None
    innovation_trace:    dict | None = None
    # ── Presentation Layer additions ───────────────────────────────────────────
    user_facing:         dict | None = None
    provenance:          dict | None = None
    status_badge:        str = "Evidence-backed"
    evidence_drawer:     list[dict] = field(default_factory=list)


# ── Deterministic Module 7 Offline / Fallback Generator ───────────────────────

def build_synthesis_output_from_candidate_selection(
    candidate_selection: dict,
    user_query: str = "",
) -> SynthesisOutput:
    """
    Deterministically transforms a CandidateSelectionResult (dict) into a
    fully-populated SynthesisOutput. Used for offline/fallback execution and
    as the deterministic template for final generation.
    """
    primary_dict = candidate_selection.get("primary_candidate") or {}
    cand = primary_dict.get("candidate") or {}
    novelty = primary_dict.get("novelty") or {}
    grounding = primary_dict.get("grounding") or {}

    idea_title = cand.get("idea_title") or f"Grounded AI Solution for {user_query[:30]}"
    target_ind = cand.get("target_industry") or "Enterprise"
    target_buyer = cand.get("target_user_or_buyer") or "VP of Operations / Technology Lead"
    problem = cand.get("business_problem") or "Manual or fragmented workflow causing latency and operational risk."
    solution = cand.get("proposed_solution") or "Automated workflow leveraging grounded Econz real-time processing."
    
    # Building blocks
    caps = cand.get("source_capabilities") or []
    doc_ids = cand.get("source_doc_ids") or []
    building_blocks = []
    for i, cap in enumerate(caps):
        doc_id = doc_ids[i] if i < len(doc_ids) else (doc_ids[0] if doc_ids else "ECZ-GEN")
        building_blocks.append(SourceBuildingBlock(doc_id=doc_id, fact_used=cap))

    if not building_blocks and doc_ids:
        for doc_id in doc_ids:
            building_blocks.append(SourceBuildingBlock(doc_id=doc_id, fact_used="Core verified capability"))

    # Formulate rationale & description
    selection_reason = primary_dict.get("selection_reason") or ""
    rationale = f"Applies grounded Econz capabilities ({', '.join(doc_ids)}) to address {problem[:100]}."
    if selection_reason:
        rationale += f" Selected because {selection_reason}"

    description = f"{solution} Designed for {target_buyer} in {target_ind}."
    workflow_desc = cand.get("workflow_description")
    if workflow_desc:
        description += f" Workflow: {workflow_desc}"

    # Novelty & Grounding
    novelty_summary = novelty.get("summary") or novelty.get("reasoning") or novelty.get("what_is_different") or f"Extends capabilities to {target_ind}."
    assumptions = cand.get("assumptions") or []
    creative_inferences = cand.get("creative_inferences") or []

    # Alternative ideas
    alt_list = candidate_selection.get("alternative_candidates") or []
    alternatives = []
    for alt in alt_list:
        alt_cand = alt.get("candidate") or {}
        alternatives.append(
            AlternativeUseCandidate(
                idea_title=alt_cand.get("idea_title", "Alternative Concept"),
                target_industry=alt_cand.get("target_industry", "Enterprise"),
                target_user_or_buyer=alt_cand.get("target_user_or_buyer", "Business Leader"),
                summary=alt_cand.get("proposed_solution", "Alternative application"),
                source_doc_ids=alt_cand.get("source_doc_ids", []),
            )
        )

    # One slide summary
    first_doc = doc_ids[0] if doc_ids else "ECONZ"
    summary_body = (
        f"Problem: {problem} "
        f"Solution: {solution} [{first_doc}]. "
        f"Why it's different: {novelty_summary} "
        f"Proof point: Grounded in validated Econz capabilities [{first_doc}]."
    )
    summary_card = SummaryCard(
        title=idea_title,
        body=summary_body,
        citation=first_doc,
        verified=True,
    )

    return SynthesisOutput(
        idea_title=idea_title,
        rationale=rationale,
        new_use_case_description=description,
        source_building_blocks=building_blocks,
        flagged_extrapolations=[],
        overall_status="grounded_synthesis",
        one_slide_summary=summary_card,
        target_industry=target_ind,
        target_user_or_buyer=target_buyer,
        business_problem=problem,
        novelty_rationale=novelty_summary,
        assumptions=assumptions,
        creative_inferences=creative_inferences,
        alternative_ideas=alternatives,
    )


# ── Generator ─────────────────────────────────────────────────────────────────

def generate(
    user_query: str,
    system_prompt: str,
    user_prompt: str,
    output_type: str,
    source_doc_ids: list[str],
    related_files: list[dict] | None = None,
    output_flags: dict | None = None,
    company_context: dict | None = None,
    source_quality_note: str = "case_study",
    retrieval_verdict: str = "MATCH",
    topic_cluster_count: int = 0,
    structured_evidence: list[dict] | None = None,
    capability_map: dict | None = None,
    innovation_candidates: list[dict] | None = None,
    novelty_results: list[dict] | None = None,
    grounding_validations: list[dict] | None = None,
    candidate_selection: dict | None = None,
) -> GenerationResult:
    """
    Call Gemini with the assembled prompt and validate the response.
    Returns a GenerationResult.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    _flags = output_flags or {"include_email": False, "include_deck": False}
    _evidence = structured_evidence or []
    _candidates = innovation_candidates or []
    _novelty = novelty_results or []
    _grounding = grounding_validations or []

    # Deterministic fallback when API key is missing and candidate_selection is available
    if not api_key:
        if output_type == "synthesis" and candidate_selection and candidate_selection.get("primary_candidate"):
            synth_output = build_synthesis_output_from_candidate_selection(
                candidate_selection=candidate_selection,
                user_query=user_query,
            )
            trace = build_innovation_trace(
                user_query=user_query,
                output_type=output_type,
                output_dict=synth_output.model_dump(),
                sources=list(set(source_doc_ids)),
                retrieval_verdict=retrieval_verdict,
                topic_cluster_count=topic_cluster_count,
                structured_evidence=_evidence,
                capability_map=capability_map,
                innovation_candidates=_candidates,
                novelty_results=_novelty,
                grounding_validations=_grounding,
                candidate_selection=candidate_selection,
                company_context=company_context,
                generation_mode="deterministic",
            )
            out_dict = synth_output.model_dump()
            unified = normalize_response(
                raw_output=out_dict,
                output_type=output_type,
                sources=list(set(source_doc_ids)),
                related_files=related_files or [],
                retrieval_verdict=retrieval_verdict,
                topic_cluster_count=topic_cluster_count,
                structured_evidence=_evidence,
                candidate_selection=candidate_selection,
                innovation_trace=trace.model_dump() if trace else None,
            )
            out_dict["user_facing"] = unified.user_facing.model_dump()
            out_dict["provenance"] = unified.provenance.model_dump()

            return GenerationResult(
                user_query=user_query,
                output_type=output_type,
                output=out_dict,
                sources=list(set(source_doc_ids)),
                related_files=related_files or [],
                output_flags=_flags,
                company_context=company_context,
                source_quality_note=source_quality_note,
                raw_response=synth_output.model_dump_json(),
                retrieval_verdict=retrieval_verdict,
                topic_cluster_count=topic_cluster_count,
                structured_evidence=_evidence,
                capability_map=capability_map,
                innovation_candidates=_candidates,
                novelty_results=_novelty,
                grounding_validations=_grounding,
                candidate_selection=candidate_selection,
                innovation_trace=trace.model_dump(),
                user_facing=unified.user_facing.model_dump(),
                provenance=unified.provenance.model_dump(),
                status_badge=unified.user_facing.status_badge,
                evidence_drawer=[item.model_dump() for item in unified.provenance.evidence_drawer],
            )
        raise EnvironmentError("GEMINI_API_KEY not set")

    try:
        from google.genai import types
        from src.utils.gemini_client import get_gemini_client

        client = get_gemini_client()

        if output_type == "chat":
            schema = ChatOutput
        elif output_type == "synthesis":
            schema = SynthesisOutput
        elif output_type in ("topic_informed", "out_of_domain"):
            schema = FallbackPitchOutput
        else:
            schema = GenerationOutput

        response = client.models.generate_content(
            model=os.environ.get("GEMINI_GENERATION_MODEL", "gemini-2.5-flash"),
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=schema,
            ),
        )

        raw_text = response.text
        output_dict = json.loads(raw_text)

        # Validate via Pydantic
        if output_type == "chat":
            validated = ChatOutput(**output_dict)
        elif output_type == "synthesis":
            validated = SynthesisOutput(**output_dict)
            if validated.one_slide_summary is None:
                first_doc = source_doc_ids[0] if source_doc_ids else "ECONZ"
                prob_text = validated.business_problem or validated.rationale
                sol_text = validated.new_use_case_description
                diff_text = validated.novelty_rationale or "Grounded cross-domain capability adaptation."
                summary_body = (
                    f"Problem: {prob_text} "
                    f"Solution: {sol_text} [{first_doc}]. "
                    f"Why it's different: {diff_text} "
                    f"Proof point: Grounded in validated Econz capabilities [{first_doc}]."
                )
                validated.one_slide_summary = SummaryCard(
                    title=validated.idea_title,
                    body=summary_body,
                    citation=first_doc,
                    verified=True,
                )
        elif output_type in ("topic_informed", "out_of_domain"):
            validated = FallbackPitchOutput(**output_dict)
        else:
            validated = GenerationOutput(**output_dict)

        trace = build_innovation_trace(
            user_query=user_query,
            output_type=output_type,
            output_dict=validated.model_dump(),
            sources=list(set(source_doc_ids)),
            retrieval_verdict=retrieval_verdict,
            topic_cluster_count=topic_cluster_count,
            structured_evidence=_evidence,
            capability_map=capability_map,
            innovation_candidates=_candidates,
            novelty_results=_novelty,
            grounding_validations=_grounding,
            candidate_selection=candidate_selection,
            company_context=company_context,
            generation_mode="llm",
        )

        out_dict = validated.model_dump()
        unified = normalize_response(
            raw_output=out_dict,
            output_type=output_type,
            sources=list(set(source_doc_ids)),
            related_files=related_files or [],
            retrieval_verdict=retrieval_verdict,
            topic_cluster_count=topic_cluster_count,
            structured_evidence=_evidence,
            candidate_selection=candidate_selection,
            innovation_trace=trace.model_dump() if trace else None,
        )
        out_dict["user_facing"] = unified.user_facing.model_dump()
        out_dict["provenance"] = unified.provenance.model_dump()

        return GenerationResult(
            user_query=user_query,
            output_type=output_type,
            output=out_dict,
            sources=list(set(source_doc_ids)),
            related_files=related_files or [],
            output_flags=_flags,
            company_context=company_context,
            source_quality_note=source_quality_note,
            raw_response=raw_text,
            retrieval_verdict=retrieval_verdict,
            topic_cluster_count=topic_cluster_count,
            structured_evidence=_evidence,
            capability_map=capability_map,
            innovation_candidates=_candidates,
            novelty_results=_novelty,
            grounding_validations=_grounding,
            candidate_selection=candidate_selection,
            innovation_trace=trace.model_dump(),
            user_facing=unified.user_facing.model_dump(),
            provenance=unified.provenance.model_dump(),
            status_badge=unified.user_facing.status_badge,
            evidence_drawer=[item.model_dump() for item in unified.provenance.evidence_drawer],
        )

    except Exception as e:
        # If API call fails but we have candidate selection in synthesis mode, fall back cleanly
        if output_type == "synthesis" and candidate_selection and candidate_selection.get("primary_candidate"):
            try:
                synth_output = build_synthesis_output_from_candidate_selection(
                    candidate_selection=candidate_selection,
                    user_query=user_query,
                )
                trace = build_innovation_trace(
                    user_query=user_query,
                    output_type=output_type,
                    output_dict=synth_output.model_dump(),
                    sources=list(set(source_doc_ids)),
                    retrieval_verdict=retrieval_verdict,
                    topic_cluster_count=topic_cluster_count,
                    structured_evidence=_evidence,
                    capability_map=capability_map,
                    innovation_candidates=_candidates,
                    novelty_results=_novelty,
                    grounding_validations=_grounding,
                    candidate_selection=candidate_selection,
                    company_context=company_context,
                    generation_mode="deterministic",
                )
                out_dict = synth_output.model_dump()
                unified = normalize_response(
                    raw_output=out_dict,
                    output_type=output_type,
                    sources=list(set(source_doc_ids)),
                    related_files=related_files or [],
                    retrieval_verdict=retrieval_verdict,
                    topic_cluster_count=topic_cluster_count,
                    structured_evidence=_evidence,
                    candidate_selection=candidate_selection,
                    innovation_trace=trace.model_dump() if trace else None,
                )
                out_dict["user_facing"] = unified.user_facing.model_dump()
                out_dict["provenance"] = unified.provenance.model_dump()

                return GenerationResult(
                    user_query=user_query,
                    output_type=output_type,
                    output=out_dict,
                    sources=list(set(source_doc_ids)),
                    related_files=related_files or [],
                    output_flags=_flags,
                    company_context=company_context,
                    source_quality_note=source_quality_note,
                    raw_response=synth_output.model_dump_json(),
                    error="",  # clean fallback
                    retrieval_verdict=retrieval_verdict,
                    topic_cluster_count=topic_cluster_count,
                    structured_evidence=_evidence,
                    capability_map=capability_map,
                    innovation_candidates=_candidates,
                    novelty_results=_novelty,
                    grounding_validations=_grounding,
                    candidate_selection=candidate_selection,
                    innovation_trace=trace.model_dump(),
                    user_facing=unified.user_facing.model_dump(),
                    provenance=unified.provenance.model_dump(),
                    status_badge=unified.user_facing.status_badge,
                    evidence_drawer=[item.model_dump() for item in unified.provenance.evidence_drawer],
                )
            except Exception:
                pass

        trace = build_innovation_trace(
            user_query=user_query,
            output_type=output_type,
            output_dict={},
            sources=source_doc_ids,
            retrieval_verdict=retrieval_verdict,
            topic_cluster_count=topic_cluster_count,
            structured_evidence=_evidence,
            capability_map=capability_map,
            innovation_candidates=_candidates,
            novelty_results=_novelty,
            grounding_validations=_grounding,
            candidate_selection=candidate_selection,
            company_context=company_context,
            error=f"{type(e).__name__}: {e}",
            generation_mode="llm",
        )
        return GenerationResult(
            user_query=user_query,
            output_type=output_type,
            output={},
            sources=source_doc_ids,
            related_files=related_files or [],
            output_flags=_flags,
            company_context=company_context,
            source_quality_note=source_quality_note,
            error=f"{type(e).__name__}: {e}",
            retrieval_verdict=retrieval_verdict,
            topic_cluster_count=topic_cluster_count,
            structured_evidence=_evidence,
            capability_map=capability_map,
            innovation_candidates=_candidates,
            novelty_results=_novelty,
            grounding_validations=_grounding,
            candidate_selection=candidate_selection,
            innovation_trace=trace.model_dump(),
            status_badge="Evidence-backed",
        )
