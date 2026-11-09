"""
src/generation/response_normalizer.py

Response Normalizer & Sanitization Layer.
Transforms raw model outputs into a clean, human-readable conversational
experience (like ChatGPT or Gemini) while isolating provenance and audit metadata.
"""

import re
from typing import Optional, Any
from src.generation.response_schema import (
    UserFacingResponse,
    SectionBlock,
    CleanEmailCard,
    EvidenceItem,
    AuditClaim,
    ProvenanceMetadata,
    UnifiedResponse,
)
from src.generation.grounded_generation_pipeline import conversational_preamble

# Standard doc ID regex e.g. [FIN-001], [AI-002], [GW-003], [CLD-004]
DOC_ID_REGEX = re.compile(r"\[([A-Z]{2,6}-\d{2,4})\]", re.IGNORECASE)

# Provenance tag regexes
PROVENANCE_TAGS_REGEX = re.compile(
    r"\[(?:Domain pattern:\s*([^\]]+)|Adapted from:\s*([^\]]+)|Grounded:\s*([^\]]+)|Generated|unverified|user-provided|web)\]",
    re.IGNORECASE,
)

# Status line regex
STATUS_LINE_REGEX = re.compile(
    r"(?:STATUS:\s*.*|Draft solution proposal\s*—\s*.*|Conceptual proposal\s*—\s*.*)$",
    re.IGNORECASE | re.MULTILINE,
)

# Status presentation mapping
STATUS_BADGE_MAP = {
    # New computed statuses
    "EVIDENCE_BACKED": "Evidence-backed",
    "GROUNDED_ADVISORY": "Grounded Advisory",
    "PARTIALLY_GROUNDED": "Adapted from related capabilities",
    "PROPOSED": "Proposed application",
    "INSUFFICIENT_EVIDENCE": "Insufficient evidence",
    # Existing statuses (backward compat)
    "MATCH": "Evidence-backed",
    "verified": "Evidence-backed",
    "grounded": "Evidence-backed",
    "TOPIC_COVERED": "Adapted from related capabilities",
    "topic_informed": "Adapted from related capabilities",
    "grounded_synthesis": "Adapted from related capabilities",
    "NO_MATCH": "Proposed application",
    "unverified": "Proposed application",
    "speculative": "Proposed application",
    "flagged": "Under review",
    "template_match": "Illustrative template match",
}


def sanitize_prose(text: str) -> tuple[str, list[AuditClaim]]:
    """
    Sanitizes raw text by removing internal document citations, confidence tags,
    and status lines while recording extracted provenance into AuditClaims.

    Returns:
        (clean_text, audit_claims)
    """
    if not text or not isinstance(text, str):
        return text or "", []

    audit_claims = []

    # 1. Capture and extract doc ID references
    for match in DOC_ID_REGEX.finditer(text):
        doc_id = match.group(1).upper()
        audit_claims.append(
            AuditClaim(
                claim_text=text[max(0, match.start() - 60):min(len(text), match.end() + 60)].strip(),
                tag_type="grounded",
                source_doc_ids=[doc_id],
            )
        )

    # 2. Capture and extract complex confidence tags
    # [Domain pattern: FIN-001, FIN-003]
    for match in re.finditer(r"\[Domain pattern:\s*([^\]]+)\]", text, re.IGNORECASE):
        docs_raw = match.group(1)
        doc_ids = [d.strip().upper() for d in re.split(r"[,;\s]+", docs_raw) if d.strip()]
        audit_claims.append(
            AuditClaim(
                claim_text=text[max(0, match.start() - 60):min(len(text), match.end() + 60)].strip(),
                tag_type="pattern",
                source_doc_ids=doc_ids,
            )
        )

    # [Adapted from: FIN-001 (fintech) -> healthcare]
    for match in re.finditer(r"\[Adapted from:\s*([^\]]+)\]", text, re.IGNORECASE):
        raw_adapt = match.group(1)
        audit_claims.append(
            AuditClaim(
                claim_text=text[max(0, match.start() - 60):min(len(text), match.end() + 60)].strip(),
                tag_type="adapted",
                source_doc_ids=re.findall(r"[A-Z]{2,6}-\d{2,4}", raw_adapt, re.IGNORECASE),
            )
        )

    # [Generated]
    for match in re.finditer(r"\[Generated\]", text, re.IGNORECASE):
        audit_claims.append(
            AuditClaim(
                claim_text=text[max(0, match.start() - 60):min(len(text), match.end() + 60)].strip(),
                tag_type="generated",
                source_doc_ids=[],
            )
        )

    # [unverified]
    for match in re.finditer(r"\[unverified\]", text, re.IGNORECASE):
        audit_claims.append(
            AuditClaim(
                claim_text=text[max(0, match.start() - 60):min(len(text), match.end() + 60)].strip(),
                tag_type="unverified",
                source_doc_ids=[],
            )
        )

    # 3. Strip tags and doc references from prose
    clean = DOC_ID_REGEX.sub("", text)
    clean = re.sub(r"\[(?:Domain pattern:[^\]]+|Adapted from:[^\]]+|Grounded:[^\]]+|Generated|unverified|user-provided|web)\]", "", clean, flags=re.IGNORECASE)
    clean = STATUS_LINE_REGEX.sub("", clean)

    # 4. Clean up whitespace and punctuation
    # Fix spacing before punctuation (e.g., "word ." -> "word.")
    clean = re.sub(r"\s+([.,;:!?])", r"\1", clean)
    # Fix empty quotes or double spaces
    clean = re.sub(r"[ \t]{2,}", " ", clean)
    # Fix empty bullet lines or trailing newlines
    clean = re.sub(r"\n{3,}", "\n\n", clean)

    return clean.strip(), audit_claims


def parse_summary_sections_text(body: str) -> list[SectionBlock]:
    """
    Parses a Problem/Solution/Why it's different/Proof point text into clean SectionBlocks.
    """
    labels = ["Problem", "Solution", "Why it's different", "Proof point", "Business Value"]
    regex = re.compile(rf"({'|'.join(re.escape(l) for l in labels)}):", re.IGNORECASE)
    parts = regex.split(body)
    sections = []
    
    if len(parts) > 1:
        # First part might be a preamble
        preamble = parts[0].strip()
        i = 1
        while i < len(parts):
            label = parts[i].strip()
            content = parts[i+1].strip() if i+1 < len(parts) else ""
            clean_content, _ = sanitize_prose(content)
            sections.append(SectionBlock(title=label.title(), content=clean_content))
            i += 2
    else:
        clean_content, _ = sanitize_prose(body)
        sections.append(SectionBlock(title="Overview", content=clean_content))

    return sections


def build_evidence_drawer(
    sources: list[str],
    related_files: list[dict],
    structured_evidence: list[dict] | None = None,
) -> list[EvidenceItem]:
    """
    Builds structured capability items for the expandable Evidence Drawer.
    """
    evidence_items = []
    seen_ids = set()

    # Index structured evidence by doc_id if available
    ev_map = {}
    if structured_evidence:
        for ev in structured_evidence:
            did = ev.get("doc_id")
            if did:
                ev_map[did] = ev

    # Process related files
    for f in related_files:
        doc_id = f.get("doc_id", "")
        if not doc_id or doc_id in seen_ids:
            continue
        seen_ids.add(doc_id)

        ev_obj = ev_map.get(doc_id, {})
        caps = ev_obj.get("econz_capabilities", []) or ev_obj.get("capabilities", [])
        cap_summary = ""
        if caps:
            first_cap = caps[0]
            if isinstance(first_cap, dict):
                cap_summary = first_cap.get("name") or first_cap.get("capability_name", "")
            elif isinstance(first_cap, str):
                cap_summary = first_cap
        if not cap_summary:
            cap_summary = f.get("industry", "Core Enterprise Capability")

        snippet = f.get("snippet", "")
        if snippet.endswith("..."):
            snippet = snippet[:-3]
        clean_snippet, _ = sanitize_prose(snippet)

        explanation = f"Validated implementation in {f.get('industry', 'enterprise systems')}."
        outcomes = ev_obj.get("outcomes", [])
        if outcomes:
            first_out = outcomes[0]
            if isinstance(first_out, dict):
                explanation = f"Demonstrated outcome: {first_out.get('metric', 'Proven operational capability')}."
            elif isinstance(first_out, str):
                explanation = f"Demonstrated outcome: {first_out}."

        evidence_items.append(
            EvidenceItem(
                doc_id=doc_id,
                filename=f.get("filename", f"{doc_id}.pdf"),
                capability=cap_summary,
                relevance_explanation=explanation,
                industry=f.get("industry", "General"),
                score=f.get("score"),
                doc_type=f.get("doc_type", "use_case"),
            )
        )

    # If any sources not in related files, append them
    for s_id in sources:
        if s_id not in seen_ids:
            seen_ids.add(s_id)
            evidence_items.append(
                EvidenceItem(
                    doc_id=s_id,
                    filename=f"{s_id}.pdf",
                    capability="Enterprise Solution Pattern",
                    relevance_explanation="Verified capability from Econz case study library.",
                    industry="Enterprise",
                    doc_type="use_case",
                )
            )

    return evidence_items


def normalize_response(
    raw_output: dict,
    output_type: str,
    sources: list[str],
    related_files: list[dict],
    retrieval_verdict: str = "MATCH",
    topic_cluster_count: int = 0,
    structured_evidence: list[dict] | None = None,
    candidate_selection: dict | None = None,
    innovation_trace: dict | None = None,
    deliverable_type: str = "",
) -> UnifiedResponse:
    """
    Normalizes any generation output dict into the UnifiedResponse contract.
    Separates user-facing clean prose from internal provenance & audit metadata.
    Injects a conversational preamble on all non-CHAT responses to keep the
    chitchat tone active across every intent type.
    """
    status_raw = raw_output.get("overall_status", retrieval_verdict)
    status_badge = STATUS_BADGE_MAP.get(status_raw, STATUS_BADGE_MAP.get(retrieval_verdict, "Evidence-backed"))

    all_audit_claims = []
    user_facing = UserFacingResponse(status_badge=status_badge)

    # ── 1. CHAT / CONSULT Output ──────────────────────────────────────────────
    if "chat_response" in raw_output:
        raw_chat = raw_output.get("chat_response", "")
        clean_chat, claims = sanitize_prose(raw_chat)
        all_audit_claims.extend(claims)

        user_facing.formatted_markdown = clean_chat
        user_facing.summary = clean_chat[:280] + ("..." if len(clean_chat) > 280 else "")

    # ── 2. SYNTHESIS Output ───────────────────────────────────────────────────
    elif "idea_title" in raw_output:
        clean_title, _ = sanitize_prose(raw_output.get("idea_title", ""))
        clean_rationale, c1 = sanitize_prose(raw_output.get("rationale", ""))
        clean_desc, c2 = sanitize_prose(raw_output.get("new_use_case_description", ""))
        all_audit_claims.extend(c1 + c2)

        user_facing.title = clean_title
        user_facing.opening = clean_rationale
        user_facing.summary = clean_desc

        sections = [
            SectionBlock(title="Proposed Innovation", content=clean_desc),
        ]
        if clean_rationale:
            sections.insert(0, SectionBlock(title="Strategic Rationale", content=clean_rationale))

        # Build clean markdown
        md_lines = [f"# {clean_title}\n"]
        if clean_rationale:
            md_lines.append(f"{clean_rationale}\n")
        md_lines.append(f"### Proposed Solution\n{clean_desc}\n")

        # Alternative ideas if present
        alts = raw_output.get("alternative_ideas", [])
        if alts:
            md_lines.append("### Alternative Applications\n")
            for alt in alts:
                alt_title, _ = sanitize_prose(alt.get("idea_title", "Alternative Concept"))
                alt_sum, _ = sanitize_prose(alt.get("summary", ""))
                md_lines.append(f"- **{alt_title}**: {alt_sum}")
            md_lines.append("")

        user_facing.sections = sections
        user_facing.formatted_markdown = "\n".join(md_lines).strip()

    # ── 3. FALLBACK Output (TOPIC_COVERED / NO_MATCH) ─────────────────────────
    elif output_type in ("topic_informed", "out_of_domain") or (
        isinstance(raw_output.get("one_slide_summary"), dict)
        and "problem" in raw_output["one_slide_summary"]
    ):
        fb_sum = raw_output.get("one_slide_summary", {})
        clean_title, _ = sanitize_prose(fb_sum.get("title", "Solution Overview"))
        clean_prob, c1 = sanitize_prose(fb_sum.get("problem", ""))
        clean_sol, c2 = sanitize_prose(fb_sum.get("solution", ""))
        clean_diff, c3 = sanitize_prose(fb_sum.get("why_different", ""))
        clean_proof, c4 = sanitize_prose(fb_sum.get("proof_point", ""))
        all_audit_claims.extend(c1 + c2 + c3 + c4)

        sections = [
            SectionBlock(title="Problem", content=clean_prob),
            SectionBlock(title="Solution", content=clean_sol),
            SectionBlock(title="Why It's Different", content=clean_diff),
            SectionBlock(title="Proof Point", content=clean_proof),
        ]

        md_lines = [
            f"# {clean_title}\n",
            f"**Problem**: {clean_prob}\n",
            f"**Solution**: {clean_sol}\n",
            f"**Why It's Different**: {clean_diff}\n",
            f"**Proof Point**: {clean_proof}\n",
        ]

        # Email draft if present in fallback
        if raw_output.get("email_draft") and isinstance(raw_output["email_draft"], dict):
            em = raw_output["email_draft"]
            clean_sub, _ = sanitize_prose(em.get("subject", ""))
            clean_intro, c_in = sanitize_prose(em.get("intro", ""))
            clean_main, c_ma = sanitize_prose(em.get("main_content", ""))
            clean_close, c_cl = sanitize_prose(em.get("closing", ""))
            all_audit_claims.extend(c_in + c_ma + c_cl)

            full_em = f"Subject: {clean_sub}\n\n{clean_intro}\n\n{clean_main}\n\n{clean_close}"
            user_facing.email_draft = CleanEmailCard(
                subject=clean_sub,
                intro=clean_intro,
                main_content=clean_main,
                closing=clean_close,
                full_email_text=full_em,
            )
            md_lines.append("\n---\n### Cold Outreach Email Draft\n")
            md_lines.append(f"**Subject:** {clean_sub}\n")
            md_lines.append(f"{clean_intro}\n\n{clean_main}\n\n{clean_close}\n")

        user_facing.title = clean_title
        user_facing.summary = f"{clean_prob} {clean_sol}"
        user_facing.sections = sections
        user_facing.formatted_markdown = "\n".join(md_lines).strip()

    # ── 4. STANDARD GENERATION Output ─────────────────────────────────────────
    elif "one_slide_summary" in raw_output and isinstance(raw_output["one_slide_summary"], dict):
        sum_dict = raw_output["one_slide_summary"]
        clean_title, _ = sanitize_prose(sum_dict.get("title", "Executive Summary"))
        raw_body = sum_dict.get("body", "")
        clean_body, c1 = sanitize_prose(raw_body)
        all_audit_claims.extend(c1)

        sections = parse_summary_sections_text(clean_body)

        md_lines = [f"# {clean_title}\n"]
        for sec in sections:
            md_lines.append(f"**{sec.title}**: {sec.content}\n")

        # Email draft if present
        if raw_output.get("email_draft") and isinstance(raw_output["email_draft"], dict):
            em = raw_output["email_draft"]
            clean_sub, _ = sanitize_prose(em.get("subject", ""))
            clean_intro, c_in = sanitize_prose(em.get("intro", ""))
            clean_main, c_ma = sanitize_prose(em.get("main_content", ""))
            clean_close, c_cl = sanitize_prose(em.get("closing", ""))
            all_audit_claims.extend(c_in + c_ma + c_cl)

            full_em = f"Subject: {clean_sub}\n\n{clean_intro}\n\n{clean_main}\n\n{clean_close}"
            user_facing.email_draft = CleanEmailCard(
                subject=clean_sub,
                intro=clean_intro,
                main_content=clean_main,
                closing=clean_close,
                full_email_text=full_em,
            )
            md_lines.append("\n---\n### Cold Outreach Email Draft\n")
            md_lines.append(f"**Subject:** {clean_sub}\n")
            md_lines.append(f"{clean_intro}\n\n{clean_main}\n\n{clean_close}\n")

        user_facing.title = clean_title
        user_facing.summary = clean_body
        user_facing.sections = sections
        user_facing.formatted_markdown = "\n".join(md_lines).strip()

    # ── 5. Fallback for unexpected shapes ───────────────────────────────────────
    else:
        text_content = str(raw_output.get("text", raw_output))
        clean_text, claims = sanitize_prose(text_content)
        all_audit_claims.extend(claims)
        user_facing.formatted_markdown = clean_text
        user_facing.summary = clean_text

    # ── Build Provenance Metadata ─────────────────────────────────────────────
    evidence_drawer = build_evidence_drawer(
        sources=sources,
        related_files=related_files,
        structured_evidence=structured_evidence,
    )

    provenance = ProvenanceMetadata(
        source_doc_ids=list(set(sources)),
        retrieval_verdict=retrieval_verdict,
        status_badge=status_badge,
        confidence_score=1.0 if retrieval_verdict == "MATCH" else (0.75 if retrieval_verdict == "TOPIC_COVERED" else 0.40),
        grounding_info=raw_output.get("grounding_info", {}),
        novelty_classification=raw_output.get("novelty_rationale") or raw_output.get("overall_status"),
        claim_classifications=raw_output.get("flagged_claims", []),
        audit_trail=all_audit_claims,
        evidence_drawer=evidence_drawer,
        innovation_trace=innovation_trace,
    )

    # ── Conversational tone: prepend friendly opener to non-CHAT responses ────
    # Keeps chitchat mode alive across all intents — RAG answers and deliverables
    # all feel like part of an ongoing conversation, not an isolated report.
    is_chat = "chat_response" in raw_output
    if not is_chat and user_facing.formatted_markdown:
        _intent = "deliverable" if deliverable_type else "rag"
        preamble = conversational_preamble(intent=_intent, deliverable_type=deliverable_type)
        if preamble:
            user_facing.formatted_markdown = f"{preamble}\n\n{user_facing.formatted_markdown}"

    return UnifiedResponse(user_facing=user_facing, provenance=provenance)
