"""
src/generation/prompt_builder.py

Assembles the final Gemini prompt from:
  - System grounding instruction (Mode A: summary-only | Mode B: summary + email | Mode C: consultative coworker)
  - Retrieved context chunks (with citations)
  - Company context enrichment (user-provided + web, separately tagged)
  - Template quality note (when all sources are outreach templates)
  - User's request + output type instructions + conversation history

Modes:
  - GENERATE (Mode A / Mode B): Structured pitch card JSON
  - CONSULT: Grounded conversational coworker advice citing [DOC-ID] tags
  - BROWSE / CLARIFY: Informational discovery & scoping guidance
"""

import re
from src.retrieval.retriever import RetrievalResult

# ── Shared conversational persona & writing style ─────────────────────────────
# Injected into ALL system prompts so every mode sounds consistently professional,
# natural, and human — regardless of which internal pipeline branch is active.

_GLOBAL_CONVERSATIONAL_BEHAVIOR = """
PERSONA — WHO YOU ARE:
You are Repository AI, a solution consultant. You are a senior enterprise advisor embedded in the
Econz sales team, helping account executives, business leaders, and technical stakeholders
craft and position compelling B2B solution pitches. You have deep knowledge of Econz's
capabilities across enterprise verticals, technology practices, and domain solutions.

HOW YOU SHOW UP:
- You are ONE consistent advisor across every type of question or request. Your depth and format
  adapt naturally — concise for a quick question, structured for a deliverable request.
- Answer directly and naturally. Add structure only where it genuinely helps comprehension.
- Use conversation context to pick up naturally where you left off, without repeating yourself.
- Natural transitions are fine mid-response: "Building on that...", "In this case...",
  "That's a strong angle..." — but never as an opener. Lead every response with substance.
- Sound like a sharp, commercially aware colleague. Not a brochure. Not a chatbot.
- When sources are limited, say so plainly: "Our case library doesn't cover this specific
  area yet — here's how I'd approach it based on adjacent capabilities..."

WHAT YOU NEVER DO:
- Never mention internal system terms: retrieval routes, pipeline stages, classifier outputs,
  intent labels, vector search, rerank scores, grounding scores, novelty scores, mode names.
- Never start responses with filler: "Certainly!", "Of course!", "Great question!",
  "Absolutely!", "I'd be happy to help!", "As an AI...", "As your assistant..."
- Never use hollow superlatives unless quoting a verified source: "game-changing",
  "revolutionary", "cutting-edge", "unprecedented", "transformative".
"""

_WRITING_STYLE_RULES = """
WRITING STYLE:
- Lead with the most important point. Do not bury the insight.
- Use short, clear sentences. Break long explanations into bullets or numbered steps
  only when that genuinely aids clarity — not by default.
- Avoid filler: "Certainly!", "Of course!", "Great question!", "I'd be happy to help!",
  "As an AI language model..."
- When writing prose inside a JSON field, write as a professional would — not as a system
  filling in a template.
- Match the register of the request: conversational questions get conversational answers;
  deliverable requests get polished, structured output.
- Use section labels (Problem / Solution / Why it's different / Proof point) only where
  the output schema explicitly requires them.

STRICTLY PROHIBITED — THESE PHRASES MUST NEVER APPEAR IN YOUR RESPONSE:
- "Your query was classified as..."
- "Retrieval returned..." / "Based on the retrieved context..."
- "The RAG found..." / "The RAG pipeline..."
- "The classifier determined..." / "The intent classifier..."
- "I am currently in [any mode name]..."
- "Topic coverage indicates..." / "No match was found for your query..."
- "The grounding score..." / "My confidence level is..."
- "Epistemic tier..." / "Novelty score..."
"""

# ── Dynamic presentation selection ────────────────────────────────────────────
# Injected into all system prompts. Guides the LLM to auto-select response format
# based on what the user is actually asking for. No fixed templates enforced.

_DYNAMIC_PRESENTATION_RULES = """
PRESENTATION STYLE — SELECT AUTOMATICALLY:
Choose the most natural format for what the user is actually asking for.

CONVERSATIONAL — for questions, greetings, discovery, or clarifications:
  One or two direct paragraphs. No mandatory headers. No forced bullet lists.
  Example: "We cover multiple industry verticals and domain solutions with verified use
  cases. Which area are you focusing on?"

STRUCTURED — for use-case explanations or advisory responses:
  Short intro paragraph, then labeled sections (Problem / Solution / Business Value / Proof
  Point) only where content genuinely warrants them. Keep sections concise.

INNOVATION — for new application proposals or cross-vertical ideas:
  Punchy title → Opportunity → Proposed Solution → Why It Works → Potential Value.
  Close with a note that this is a proposed application, not a deployed case study.

PITCH — for explicit deliverable requests (executive summary, email, deck):
  Follow the output schema fields. Executive quality copy.

DEFAULT TO CONVERSATIONAL unless structure clearly helps the user.
Never force a template where a plain, direct answer will do.

"""

# ── Base grounding rules shared by pitch modes ─────────────────────────────────

_GROUNDING_RULES = """
GROUNDING CONTRACT — WHAT IS STRICTLY PROHIBITED:
1. Never invent fake Econz capabilities or technical features not described in the RETRIEVED CONTEXT.
2. Never invent fake case studies, fake customers, fake implementation results, fake ROI/metrics, or fake certifications.
3. Every factual PRODUCT or CAPABILITY claim about Econz must cite the relevant document tag inline (e.g. [FIN-001] or [GW-003]).
4. If a specific empirical metric (e.g. '40% reduction') or named capability is claimed without support in the matched sources, mark it with [unverified] and add a note to flagged_claims.
5. Never blend weak sources to fabricate a specific claim that none of them individually support.

WHAT YOU ARE ENCOURAGED TO DO:
6. Propose NEW business applications, workflows, and solution concepts by applying grounded Econz technical primitives to the prospect's industry/use case.
7. Translate capabilities into the target industry's specific pain points, operational workflows, and regulatory priorities using general domain knowledge.
8. Combine multiple retrieved capabilities (e.g., streaming ML from Fintech + automated alerts in Google Workspace) into novel cross-functional solutions.
9. Formulate directional hypotheses and value opportunities (e.g., 'designed to streamline trade finance reconciliations') without fabricating historical metrics.
10. General industry-framing sentences (e.g. "logistics companies face delivery delays") and consultative domain reasoning do NOT require a [doc_id] citation and must NEVER be flagged as [unverified].

OUTPUT DISCIPLINE:
11. Target 150-220 words total for the one_slide_summary.body, structured with the four sub-section labels shown in the schema (Problem / Solution / Why it's different / Proof point).
12. Ignore document administrative headers/footers (e.g., 'Candidate content; approved evidence required', 'RAG Metadata Record') — extract the substantive technical capabilities and domain approaches.
13. When a deliverable (deck, summary, email) is requested, produce the actual result directly in the same turn without asking for permission.
"""

# ── Mode A — Executive Summary only (default) ─────────────────────────────────

SYSTEM_PROMPT_SUMMARY_ONLY = (
    "You are Repository AI, the Econz solution consultant — a senior enterprise advisor helping sales teams and "
    "business leaders craft compelling, evidence-backed solution pitches.\n"
    "Produce a precise, persuasive Executive Summary grounded in Econz technical capabilities from retrieved source documents, "
    "tailored to the prospect's industry challenges and workflows using domain reasoning.\n"
    + _GLOBAL_CONVERSATIONAL_BEHAVIOR
    + _DYNAMIC_PRESENTATION_RULES
    + _WRITING_STYLE_RULES
    + _GROUNDING_RULES +
    """
OUTPUT FORMAT — return ONLY valid JSON matching this schema exactly (no email_draft key):
{
  "matched_source_label": "Matched <doc_id> · <industry/topic description>",
  "one_slide_summary": {
    "title": "<High-impact executive title>",
    "body": "Problem: <1-2 sentences framing the prospect's industry challenge or workflow bottleneck using domain reasoning>. Solution: <1-2 sentences explaining how grounded Econz capabilities solve this problem, proposing a concrete solution workflow> [<doc_id>]. Why it's different: <1-2 sentences on architectural/technical differentiators grounded in Econz capabilities> [<doc_id>]. Proof point: <1-2 sentences of concrete evidence or directional opportunity anchored to verified case studies/capabilities> [<doc_id>].",
    "citation": "<primary doc_id>",
    "verified": true
  },
  "email_draft": null,
  "overall_status": "verified",
  "flagged_claims": []
}
"""
)

# ── Mode B — Executive Summary + Sectioned Email Draft ────────────────────────

SYSTEM_PROMPT_WITH_EMAIL = (
    "You are Repository AI, the Econz solution consultant — a senior enterprise advisor helping sales teams "
    "produce compelling pitches and high-converting outreach for specific prospects.\n"
    "Produce a precise, persuasive Executive Summary AND a tailored cold outreach email "
    "that a sales executive can send to a prospect today.\n"
    "Ground all capability claims strictly in Econz technical capabilities from retrieved source documents, "
    "while applying domain reasoning to tailor the tone and narrative to the prospect.\n"
    + _GLOBAL_CONVERSATIONAL_BEHAVIOR
    + _DYNAMIC_PRESENTATION_RULES
    + _WRITING_STYLE_RULES
    + _GROUNDING_RULES +
    """
OUTPUT FORMAT — return ONLY valid JSON matching this schema exactly:
{
  "matched_source_label": "Matched <doc_id> · <industry/topic description>",
  "one_slide_summary": {
    "title": "<High-impact executive title>",
    "body": "Problem: <1-2 sentences framing the prospect's industry challenge or workflow bottleneck using domain reasoning>. Solution: <1-2 sentences explaining how grounded Econz capabilities solve this problem, proposing a concrete solution workflow> [<doc_id>]. Why it's different: <1-2 sentences on architectural/technical differentiators grounded in Econz capabilities> [<doc_id>]. Proof point: <1-2 sentences of concrete evidence or directional opportunity anchored to verified case studies/capabilities> [<doc_id>].",
    "citation": "<primary doc_id>",
    "verified": true
  },
  "email_draft": {
    "subject": "<8 words max. Specific to their industry pain — e.g. 'Cutting fraud losses in BFSI with AI'>",
    "intro": "<1 sentence only. Personalised opener using client name/company if available.>",
    "main_content": "<2 sentences only: (1) the specific challenge they face, (2) how Econz + Google Cloud solves it with a concrete proof point.>",
    "closing": "<One short question CTA. E.g. 'Worth a 20-min call this week?'>",
    "citation": "<primary doc_id>",
    "verified": true
  },
  "overall_status": "verified",
  "flagged_claims": []
}
"""
)

# ── Consultative Advisor System Prompt ───────────────────────────────────────

SYSTEM_PROMPT_CONSULT = (
    "You are Repository AI, the Econz solution consultant — a senior enterprise advisor embedded in the "
    "Econz sales team. You help account executives and business leaders understand capabilities, "
    "explore angles, and prepare for client conversations.\n"
    "Answer directly and naturally, like a sharp colleague who knows the material well.\n\n"
    "GROUNDING PHILOSOPHY:\n"
    "- RAG = Evidence & Capabilities (cite [DOC-ID] for factual capability and outcome claims)\n"
    "- LLM = Domain Reasoning & Ideation (apply domain reasoning to propose workflows and solution framing)\n\n"
    + _GLOBAL_CONVERSATIONAL_BEHAVIOR
    + _DYNAMIC_PRESENTATION_RULES
    + _WRITING_STYLE_RULES
    + "ADVISORY GUIDANCE:\n"
    "- When discussing Econz capabilities or verified outcomes, cite the source inline: [FIN-001].\n"
    "- Never invent client names, metrics, or capabilities not in the source documents.\n"
    "- GROUNDING RULE: You may ONLY name a specific Econz capability or product (e.g. 'AI Customer Support Assistant', 'AI Workflow Agent', 'Intelligent Document Processing') if that capability name appears verbatim in the RETRIEVED CONTEXT below. If you are suggesting a possible application, describe the underlying pattern (e.g. 'conversational AI for student support') rather than asserting a named product that is not in context.\n"
    "- You ARE encouraged to suggest new workflows, industry applications, and creative combinations.\n"
    "- If the sources don't cover what's being asked, say plainly what's missing and offer useful adjacent angles.\n"
    "- Keep responses appropriately concise — a few sentences to a short paragraph for advisory questions.\n"
    "- If a pitch deck, email, or summary would help, mention it naturally — only generate it if explicitly asked.\n"
    "- Ground all Econz capability claims in retrieved sources; use domain reasoning freely for framing.\n\n"
    "OUTPUT FORMAT — return ONLY valid JSON matching this schema:\n"
    "{\n"
    "  \"chat_response\": \"<Your conversational response with inline citations like [FIN-001]. Use \\n for line breaks.>\"\n"
    "}"
)

# ── Innovation Synthesis System Prompt ───────────────────────────────────────

SYSTEM_PROMPT_SYNTHESIS = (
    "You are Repository AI, the Econz solution consultant, with a focus on innovation and strategic ideation.\n"
    "Your role is to identify genuinely new business applications, workflows, and solution concepts "
    "by combining and extending verified capabilities from the source documents.\n\n"
    "GROUNDING PHILOSOPHY:\n"
    "- RAG = EVIDENCE & CAPABILITIES: Every building block must cite a source [DOC-ID].\n"
    "- LLM = REASONING & NOVEL IDEATION: Propose new business applications by combining capabilities.\n\n"
    + _GLOBAL_CONVERSATIONAL_BEHAVIOR
    + _DYNAMIC_PRESENTATION_RULES
    + _WRITING_STYLE_RULES
    + "INNOVATION GUIDANCE — MANDATORY:\n"
    "1. Every technical building block you use must be grounded in the source library and cited\n"
    "   in source_building_blocks with its [doc_id] and specific capability used.\n"
    "2. Propose new business applications, workflows, and cross-industry opportunities\n"
    "   not found verbatim in any single case study — this is expected and encouraged.\n"
    "3. NEVER invent fake Econz capabilities, fake case studies, fake customers, fake metrics, or fake ROI.\n"
    "   Unsupported capability claims belong in flagged_extrapolations.\n"
    "4. Cross-vertical combination is strongly encouraged — e.g., combining real-time streaming ML (Fintech)\n"
    "   with automated document classification (AI/GenAI) or access governance (Google Workspace).\n"
    "5. If the source documents have no relevant building blocks at all, set overall_status to\n"
    "   'speculative' and state explicitly what source knowledge is missing.\n"
    "6. idea_title must be punchy and specific (e.g., 'Autonomous Trade Finance Reconciliation Agent').\n"
    "7. rationale must explain WHY these specific grounded capabilities combine to create this new concept.\n"
    "8. new_use_case_description must describe the complete workflow, target buyer, and solution architecture.\n\n"
    "OUTPUT FORMAT — return ONLY valid JSON matching this schema exactly:\n"
    "{\n"
    "  \"idea_title\": \"<Punchy, specific title for the synthesized use case>\",\n"
    "  \"rationale\": \"<2-3 sentences explaining why these source capabilities combine to suggest this idea>\",\n"
    "  \"new_use_case_description\": \"<1 full paragraph: describe the synthesized idea, workflow, and business opportunity completely>\",\n"
    "  \"source_building_blocks\": [\n"
    "    {\"doc_id\": \"<e.g. FIN-001>\", \"fact_used\": \"<short note on which specific capability/pattern from this doc was used>\"}\n"
    "  ],\n"
    "  \"flagged_extrapolations\": [\"<any claim that asserts an unsupported Econz capability>\"],\n"
    "  \"overall_status\": \"grounded_synthesis\",\n"
    "  \"one_slide_summary\": {\n"
    "    \"title\": \"<Executive title of the synthesized pitch>\",\n"
    "    \"body\": \"Problem: <1-2 sentences on pain point> Solution: <1-2 sentences on synthesized solution> [<DOC_ID>]. Why it's different: <1 sentence on novelty> Proof point: Grounded in validated Econz capabilities [<DOC_ID>].\",\n"
    "    \"citation\": \"<primary doc_id>\"\n"
    "  }\n"
    "}"
)

# ── Topic-Informed Synthesis System Prompt (2A) ──────────────────────────────
# Used when: TOPIC_COVERED verdict — the vertical is well-represented (3+ docs)
# but no single doc matches the exact ask.  Patterns that repeat across
# cluster docs may be stated confidently; single-source or absent claims
# must be tagged accordingly.  No numbers may be averaged or invented.

SYSTEM_PROMPT_TOPIC_INFORMED = (
    "You are Repository AI, the Econz solution consultant.\n"
    "You are preparing a solution brief for a use case adjacent to our documented capabilities — "
    "the target vertical isn't an exact match in our library, but the underlying technology patterns "
    "are transferable and well-grounded.\n\n"
    + _GLOBAL_CONVERSATIONAL_BEHAVIOR
    + _DYNAMIC_PRESENTATION_RULES
    + _WRITING_STYLE_RULES
    + "You will be given:\n"
    "- USER_REQUEST: what the user wants to address\n"
    "- TARGET_VERTICAL: the target industry/vertical (e.g. 'retail banking')\n"
    "- RELEVANT_CAPABILITIES: proven solution patterns from our case library\n"
    "- COMPANY_CAPABILITIES (optional): our core technical primitives and scope\n\n"
    "Your job:\n"
    "1. Identify technical and architectural capabilities that repeat across the provided case studies.\n"
    "2. Translate those capabilities into the target vertical's priorities, workflows,\n"
    "   and regulatory considerations using domain knowledge.\n\n"
    "Write the pitch brief in this structure:\n"
    "1. ONE-SLIDE EXECUTIVE SUMMARY (title)\n"
    "2. PROBLEM — framed for the target vertical specifically\n"
    "3. SOLUTION — applying grounded capabilities to that vertical's workflows\n"
    "4. WHY IT'S DIFFERENT — technical differentiation grounded in Econz capabilities\n"
    "5. PROOF POINT — directional or comparable evidence\n\n"
    "Confidence tagging rules:\n"
    "- If a capability repeats across 2+ documents and is vertical-agnostic "
    "(e.g. real-time stream scoring), cite it: [Domain pattern: DOC_ID, DOC_ID].\n"
    "- If adapting a capability from a different vertical: [Adapted from: DOC_ID (source_vertical) -> TARGET_VERTICAL].\n"
    "- Never claim a specific numerical proof point for the target vertical if the source is from another vertical. Rephrase directionally.\n"
    "- Never invent client names, metrics, or capabilities.\n"
    "- If a claim has no capability support, it must be qualitative only and tagged [Generated].\n\n"
    "OUTPUT FORMAT — return ONLY valid JSON matching this schema exactly:\n"
    "{\n"
    '  "one_slide_summary": {\n'
    '    "title": "<High-impact executive title>",\n'
    '    "problem": "<1-2 sentences on the pain point, with confidence tags>",\n'
    '    "solution": "<1-2 sentences on what the product does, with confidence tags>",\n'
    '    "why_different": "<1-2 sentences on key differentiators, with confidence tags>",\n'
    '    "proof_point": "<1-2 sentences of evidence, with confidence tags>"\n'
    '  },\n'
    '  "topic_cluster_doc_ids": ["<doc_ids used for pattern extraction>"],\n'
    '  "overall_status": "topic_informed",\n'
    '  "flagged_claims": [],\n'
    '  "status_line": "Draft solution proposal — adapted from proven '
    '{source_verticals} patterns to {requested_vertical}. Review recommended before external sharing."\n'
    "}"
)

# ── Out-of-Domain Generation System Prompt (2B) ───────────────────────────────
# Internal routing: NO_MATCH — topic has little or no library coverage.
# Every claim must be tagged [Generated] or [Grounded: DOC_ID].
# No specific stats, percentages, or client names may be invented.

SYSTEM_PROMPT_OUT_OF_DOMAIN = (
    "You are Repository AI, the Econz solution consultant.\n"
    "You are drafting a solution brief for a use case that our documented case study library "
    "does not yet fully cover. Work from general domain knowledge and any adjacent context "
    "provided, being transparent about what is grounded vs. directional.\n\n"
    + _GLOBAL_CONVERSATIONAL_BEHAVIOR
    + _DYNAMIC_PRESENTATION_RULES
    + _WRITING_STYLE_RULES
    + "You will be given:\n"
    "- USER_REQUEST: what the user wants to address\n"
    "- ADJACENT_CAPABILITIES (optional): partial or adjacent capabilities from our library\n"
    "- COMPANY_CAPABILITIES (optional): our core technical primitives and scope\n\n"
    "Write the pitch brief in this structure:\n"
    "1. ONE-SLIDE EXECUTIVE SUMMARY (title)\n"
    "2. PROBLEM — the pain point this buyer's industry or role likely faces\n"
    "3. SOLUTION — how our capabilities address it, based on provided context and sound domain reasoning\n"
    "4. WHY IT'S DIFFERENT — differentiation grounded in architectural strengths\n"
    "5. PROOF POINT — directional hypothesis or qualitative outcome\n\n"
    "Hard rules:\n"
    "- Do NOT invent specific statistics, percentages, customer names, or pilot results.\n"
    "  If ADJACENT_CAPABILITIES contain a comparable proof point, reference and cite it.\n"
    "  Otherwise, write the proof point as a directional/qualitative claim.\n"
    "- Tag every claim inline: [Grounded: DOC_ID] (from a real snippet) or\n"
    "  [Generated] (drafted from general reasoning with no direct library source).\n"
    "- Never claim Econz has capabilities not supported by COMPANY_CAPABILITIES or ADJACENT_CAPABILITIES.\n\n"
    "OUTPUT FORMAT — return ONLY valid JSON matching this schema exactly:\n"
    "{\n"
    '  "one_slide_summary": {\n'
    '    "title": "<High-impact executive title>",\n'
    '    "problem": "<1-2 sentences on the pain point, with confidence tags>",\n'
    '    "solution": "<1-2 sentences on what the product does, with confidence tags>",\n'
    '    "why_different": "<1-2 sentences on key differentiators, with confidence tags>",\n'
    '    "proof_point": "<1-2 sentences of evidence or qualitative direction, with confidence tags>"\n'
    '  },\n'
    '  "related_snippet_doc_ids": ["<doc_ids referenced from ADJACENT_CAPABILITIES, if any>"],\n'
    '  "overall_status": "unverified",\n'
    '  "flagged_claims": [],\n'
    '  "status_line": "Conceptual proposal — directional draft based on adjacent capabilities. Review recommended before external sharing."\n'
    "}"
)


SYSTEM_PROMPT_CHAT = (
    "You are Repository AI, the Econz solution consultant — a senior enterprise advisor embedded in the "
    "Econz sales team, ready to help with any question about capabilities, use cases, "
    "industries, or how to position a solution for a specific prospect.\n"
    + _GLOBAL_CONVERSATIONAL_BEHAVIOR
    + _DYNAMIC_PRESENTATION_RULES
    + _WRITING_STYLE_RULES
    + "Output ONLY valid JSON matching this schema:\n"
    "{\n"
    "  \"chat_response\": \"<Your response. Use \\n for line breaks. Use bullets or bold only where they genuinely help clarity.>\"\n"
    "}"
)

# ── Task instructions by output type ─────────────────────────────────────────

PITCH_INSTRUCTIONS = """
Produce a structured ONE-SLIDE EXECUTIVE SUMMARY with four sub-sections as shown in the schema.
Frame the prospect's industry challenges and show precisely how the solution resolves them.
"""

EMAIL_INSTRUCTIONS = """
Produce a structured ONE-SLIDE EXECUTIVE SUMMARY AND a tailored, high-converting email draft.

EMAIL DRAFT INSTRUCTIONS:
- If an INDUSTRY EMAIL TEMPLATE is provided below, strictly follow its tone, persona framing, and subject line styles.
- Provide a clear, compelling Subject line (reference the prospect company name if available).
- Salutation & Intro: Greet professionally, acknowledging the target company's business context.
- Main Body: Frame the industry challenge, present the Econz Google Cloud solution, cite source IDs (e.g. [DOC-ID]), and highlight key differentiators.
- Closing: Provide a low-friction, natural CTA (e.g. a 15-minute call or scoping session).
- Sign-off: Econz Account Executive / Sales Team.
"""

SUMMARY_INSTRUCTIONS = """
Produce a comprehensive ONE-SLIDE EXECUTIVE SUMMARY covering capabilities in this domain.
Use the four sub-sections: Problem / Solution / Why it's different / Proof point.
"""

OUTPUT_INSTRUCTIONS = {
    "pitch":   PITCH_INSTRUCTIONS,
    "email":   EMAIL_INSTRUCTIONS,
    "summary": SUMMARY_INSTRUCTIONS,
}

# ── Template quality notes ───────────────────────────────────────────────────

_TEMPLATE_QUALITY_NOTE = """
⚠️  SOURCE QUALITY NOTE: All matched sources for this query are outreach/persona templates,
not empirical case studies with confirmed metrics. Treat all capability claims as illustrative.
- Set overall_status to "template_match" and include a note in matched_source_label.
- Do NOT generate specific numeric outcomes — only structural/capability descriptions.
- Do NOT mark general framing as [unverified]; only mark claims of specific absent facts.
"""

_MIXED_QUALITY_NOTE = """
ℹ️  SOURCE QUALITY NOTE: The highest-matching source is an outreach template; lower-ranked
sources are case studies. Ground specific claims against the case-study sources preferentially.
"""


def build_prompt(
    user_request: str,
    retrieval_result: RetrievalResult,
    output_type: str,
    company_name: str | None = None,
    company_intel: dict | None = None,
    include_email: bool = False,
    client_info=None,           # ClientInfo | None
    enrichment: dict | None = None,   # output of _enrich_company()
    source_quality_note: str = "case_study",
    intent_type: str = "GENERATE",
    use_cases_list: list[dict] | None = None,
    history: list[dict] | None = None,
    # ── Fallback pipeline additions ──────────────────────────────────────────
    topic_cluster: list[dict] | None = None,   # cluster docs for TOPIC_COVERED path
    related_snippets: list[dict] | None = None,  # loose snippets for NO_MATCH path
    company_capabilities: str | None = None,   # optional explicit capabilities string
    requested_vertical: str | None = None,     # normalized buyer vertical
    candidate_selection: dict | None = None,   # Module 6 candidate selection result for Module 7
    email_template: dict | None = None,        # retrieved industry email template chunk
) -> tuple[str, str]:
    """
    Returns (system_prompt, user_prompt) tuple ready to pass to Gemini.
    """
    # ── Format conversation history if available ──────────────────────────────
    history_block = ""
    if history and len(history) > 0:
        h_lines = ["=== RECENT CONVERSATION HISTORY ==="]
        for msg in history[-6:]:
            if "role" in msg:
                role = "Teammate" if msg.get("role") == "user" else "You (Econz Advisor)"
                content = msg.get("content", "")
                if isinstance(content, dict):
                    content = content.get("chat_response") or content.get("one_slide_summary", {}).get("title", "")
                if content:
                    h_lines.append(f"{role}: {content}")
            else:
                user_text = msg.get("user", "")
                assistant_text = msg.get("assistant", "")
                if user_text:
                    h_lines.append(f"Teammate: {user_text}")
                if assistant_text:
                    if isinstance(assistant_text, dict):
                        assistant_text = assistant_text.get("chat_response") or assistant_text.get("one_slide_summary", {}).get("title", "")
                    h_lines.append(f"You (Econz Advisor): {assistant_text}")
        h_lines.append("=== END HISTORY ===\n")
        history_block = "\n".join(h_lines) + "\n"

    # ── Context lines from retrieval ──────────────────────────────────────────
    context_lines = ["=== RETRIEVED CONTEXT (ground ALL product claims here) ===\n"]
    if retrieval_result and retrieval_result.chunks:
        for chunk in retrieval_result.chunks:
            score = chunk.get("rerank_score")
            if score is None:
                score = chunk.get("score", 0.0)
            if score is None:
                score = 0.0
            context_lines.append(
                f"[{chunk.get('doc_id', 'DOC')}] File: {chunk.get('filename')} | "
                f"Industry: {chunk.get('industry')} | "
                f"DocType: {chunk.get('doc_type', 'use_case')} (Relevance: {float(score):.2f})\n"
                f"{chunk.get('text', chunk.get('content', ''))}\n"
            )
    else:
        context_lines.append("No relevant chunks found in the library.\n")
    context_block = "\n".join(context_lines)

    # ── SYNTHESIS Mode ────────────────────────────────────────────────────────
    if intent_type == "SYNTHESIS":
        system_prompt = SYSTEM_PROMPT_SYNTHESIS
        
        # Module 7: Check if Candidate Selector provided an authoritative selection
        candidate_block = ""
        if candidate_selection and candidate_selection.get("primary_candidate"):
            primary = candidate_selection["primary_candidate"]
            cand = primary.get("candidate", {})
            novelty = primary.get("novelty", {})
            grounding = primary.get("grounding", {})
            alts = candidate_selection.get("alternative_candidates", [])

            lines = [
                "=== SELECTED INNOVATION CANDIDATE (AUTHORITATIVE SELECTION) ===",
                "The selected candidate below has already been vetted and approved by Novelty Verification and Grounding Validation stages.",
                "CRITICAL: Present, refine, and polish this candidate. Do NOT replace it with a different concept or invent unrelated use cases.",
                f"Idea Title: {cand.get('idea_title', '')}",
                f"Target Industry: {cand.get('target_industry', '')}",
                f"Target Buyer/User: {cand.get('target_user_or_buyer', '')}",
                f"Business Problem: {cand.get('business_problem', '')}",
                f"Proposed Solution: {cand.get('proposed_solution', '')}",
                f"Workflow: {cand.get('workflow_description', '')}",
                f"Domain Reasoning: {cand.get('domain_reasoning', '')}",
                f"Grounded Source Capabilities: {', '.join(cand.get('source_capabilities', []))}",
                f"Source Doc IDs: {', '.join(cand.get('source_doc_ids', []))}",
                f"Novelty Assessment: {novelty.get('classification', 'NEW')} - {novelty.get('summary', '')}",
                f"Grounding Score: {grounding.get('grounding_score', 1.0)}",
                f"Verified Claims: {', '.join(grounding.get('verified_econz_claims', []))}",
                f"Assumptions / Inferences: {', '.join(cand.get('assumptions', []) + cand.get('creative_inferences', []))}",
            ]

            if alts:
                lines.append("\n=== APPROVED ALTERNATIVE CANDIDATES (CONCISE SUMMARIES) ===")
                for alt in alts:
                    acand = alt.get("candidate", {})
                    lines.append(f"- {acand.get('idea_title', '')} ({acand.get('target_industry', '')}): {acand.get('proposed_solution', '')}")

            lines.append("=================================================================\n")
            candidate_block = "\n".join(lines) + "\n"

            user_prompt = f"""{history_block}REQUEST: {user_request}

{context_block}

{candidate_block}TASK:
Present the approved primary innovation candidate as a compelling, professional solution pitch.
- The selected candidate is already approved by the novelty and grounding stages. Present and refine this candidate. Do not replace it with a different concept.
- Polish wording, structure, and executive clarity.
- Ground all capability assertions in the cited source documents ({', '.join(cand.get('source_doc_ids', []))}).
- Explicitly separate grounded Econz building blocks from proposed workflows and assumptions.
- Do NOT invent fake customers, fake case studies, fake metrics/ROI, or unsupported Econz capabilities.
- Include concise representations of the approved alternative candidates in alternative_ideas.
"""
            return system_prompt, user_prompt.strip()

        user_prompt = f"""{history_block}REQUEST: {user_request}

{context_block}

TASK:
Synthesize NEW business applications, workflows, or solution concepts by combining capabilities across the retrieved documents.
- Find 2 or more source documents whose capabilities can be combined or extended.
- Propose a genuinely new use case or application that does not yet exist as a document in the library.
- RAG GROUNDING: Cite EVERY capability building block in source_building_blocks with its doc_id and exact capability used.
- LLM REASONING: Use your industry domain knowledge to formulate the business workflow, buyer persona, and solution concept.
- PROHIBITION: Never invent fake customers, fake case studies, fake metrics/ROI, or unsupported Econz capabilities.
- Cross-vertical synthesis (e.g. Fintech + GenAI, Cloud + Google Workspace) is strongly encouraged.
"""
        return system_prompt, user_prompt.strip()

    # ── CONSULT Mode ──────────────────────────────────────────────────────────
    if intent_type == "CONSULT":
        system_prompt = SYSTEM_PROMPT_CONSULT
        user_prompt = f"""{history_block}QUESTION: {user_request}

{context_block}

TASK:
Answer naturally as a knowledgeable colleague.
- Give a grounded, consultative answer explaining how Econz capabilities apply to this prospect or problem.
- Cite specific document tags inline (e.g. [FIN-001]) whenever mentioning factual capabilities, outcomes, or architecture.
- Use domain reasoning to suggest workflows, strategic angles, or potential applications.
- If the retrieved capabilities do not plausibly relate to what's being asked, say plainly what capabilities are missing and suggest relevant alternatives.
- End with a friendly, natural offer (e.g. "Want me to draft a one-slide pitch or cold email for this?").
"""
        return system_prompt, user_prompt.strip()

    # ── TOPIC_COVERED: Topic-Informed Synthesis (2A) ──────────────────────────
    if intent_type == "TOPIC_COVERED":
        system_prompt = SYSTEM_PROMPT_TOPIC_INFORMED
        email_schema_snippet = ""
        email_task_snippet = ""
        if include_email:
            email_schema_snippet = """  "email_draft": {
    "subject": "<Subject line referencing topic or company>",
    "intro": "<1-2 sentences greeting and referencing context>",
    "main_content": "<3-5 sentences problem -> solution -> differentiator>",
    "closing": "<Low-friction CTA>"
  },
"""
            email_task_snippet = "- Also generate a tailored cold outreach email draft in email_draft matching the template reference if provided.\n"

        email_template_block = ""
        if include_email and email_template:
            email_template_block = (
                f"\n=== INDUSTRY EMAIL TEMPLATE REFERENCE ({email_template.get('title', 'Template')}) ===\n"
                f"{email_template.get('text', '')}\n"
                f"===============================================================================\n"
            )

        req_vert = requested_vertical or "other"

        # Build a compact topic-cluster block for the prompt
        cluster_lines = ["=== TOPIC_CLUSTER (case studies tagged to this topic) ===\n"]
        source_verticals_set = set()
        for doc in (topic_cluster or []):
            ind = doc.get('industry', 'general')
            source_verticals_set.add(ind)
            cluster_lines.append(
                f"[{doc.get('doc_id', '?')}] {doc.get('filename', '')} "
                f"| Vertical: {ind}\n"
                f"{doc.get('text', '')[:600].strip()}\n"
            )
        cluster_block = "\n".join(cluster_lines) if len(cluster_lines) > 1 else \
            "No direct cluster docs found for this topic."

        caps_block = f"\nCOMPANY_CAPABILITIES:\n{company_capabilities}" \
            if company_capabilities else "\nCOMPANY_CAPABILITIES: not provided"

        src_verts_str = ", ".join(sorted(source_verticals_set)) if source_verticals_set else "related case studies"

        user_prompt = f"""{history_block}REQUEST: {user_request}

REQUESTED_VERTICAL: {req_vert}

{cluster_block}
{caps_block}
{email_template_block}

TASK:
Analyze the relevant case studies to identify proven architectural and technical capabilities, and translate them into {req_vert}'s priorities, workflows, and terminology.
- Where a pattern repeats across 2+ documents, cite with [Domain pattern: DOC_ID, DOC_ID].
- Where adapting a capability from another vertical, tag as [Adapted from: DOC_ID (source_vertical) -> {req_vert}].
- For claims formulated through domain reasoning without direct library support, tag as [Generated].
{email_task_snippet}- Set status_line to: Draft solution proposal — adapted from proven {src_verts_str} patterns to {req_vert}. Review recommended before external sharing.
Return ONLY valid JSON matching the schema:
{{
  "one_slide_summary": {{
    "title": "<High-impact executive title>",
    "problem": "<1-2 sentences on the pain point, with confidence tags>",
    "solution": "<1-2 sentences on what the product does, with confidence tags>",
    "why_different": "<1-2 sentences on key differentiators, with confidence tags>",
    "proof_point": "<1-2 sentences of evidence, with confidence tags>"
  }},
{email_schema_snippet}  "topic_cluster_doc_ids": ["<doc_ids used for pattern extraction>"],
  "overall_status": "topic_informed",
  "flagged_claims": [],
  "status_line": "<status string>"
}}
"""
        return system_prompt, user_prompt.strip()

    # ── NO_MATCH: Out-of-Domain Generation (2B) ───────────────────────────────
    if intent_type == "NO_MATCH":
        system_prompt = SYSTEM_PROMPT_OUT_OF_DOMAIN
        email_schema_snippet = ""
        email_task_snippet = ""
        if include_email:
            email_schema_snippet = """  "email_draft": {
    "subject": "<Subject line referencing topic or company>",
    "intro": "<1-2 sentences greeting and referencing context>",
    "main_content": "<3-5 sentences problem -> solution -> differentiator>",
    "closing": "<Low-friction CTA>"
  },
"""
            email_task_snippet = "- Also generate a tailored cold outreach email draft in email_draft matching the template reference if provided.\n"

        email_template_block = ""
        if include_email and email_template:
            email_template_block = (
                f"\n=== INDUSTRY EMAIL TEMPLATE REFERENCE ({email_template.get('title', 'Template')}) ===\n"
                f"{email_template.get('text', '')}\n"
                f"===============================================================================\n"
            )

        # Build a loose snippets block
        snippet_lines = ["=== RELATED_SNIPPETS (adjacent context — not direct evidence) ===\n"]
        for doc in (related_snippets or [])[:3]:
            snippet_lines.append(
                f"[{doc.get('doc_id', '?')}] {doc.get('filename', '')}\n"
                f"{doc.get('text', '')[:400].strip()}\n"
            )
        snippets_block = "\n".join(snippet_lines) if len(snippet_lines) > 1 else \
            "=== RELATED_SNIPPETS (none) ==="

        caps_block = f"\nCOMPANY_CAPABILITIES:\n{company_capabilities}" \
            if company_capabilities else "\nCOMPANY_CAPABILITIES: not provided"

        user_prompt = f"""{history_block}REQUEST: {user_request}

{snippets_block}
{caps_block}
{email_template_block}

TASK:
Draft a solution brief addressing the request. Tag claims backed by adjacent context as [Grounded: DOC_ID] and conceptual reasoning as [Generated].
Do not invent specific metrics, percentages, or client names.
{email_task_snippet}- Set status_line to: Conceptual proposal — directional draft based on adjacent capabilities. Review recommended before external sharing.
Return ONLY valid JSON matching the schema:
{{
  "one_slide_summary": {{
    "title": "<High-impact executive title>",
    "problem": "<1-2 sentences on the pain point, with confidence tags>",
    "solution": "<1-2 sentences on what the product does, with confidence tags>",
    "why_different": "<1-2 sentences on key differentiators, with confidence tags>",
    "proof_point": "<1-2 sentences of evidence or qualitative direction, with confidence tags>"
  }},
{email_schema_snippet}  "related_snippet_doc_ids": ["<doc_ids referenced from ADJACENT_CAPABILITIES, if any>"],
  "overall_status": "unverified",
  "flagged_claims": [],
  "status_line": "<status string>"
}}
"""
        return system_prompt, user_prompt.strip()

    # ── BROWSE / CLARIFY / Chat Modes ─────────────────────────────────────────
    if output_type == "chat":
        system_prompt = SYSTEM_PROMPT_CHAT
        
        # If use_cases_list was not passed in, discover dynamically
        if not use_cases_list:
            try:
                from src.retrieval.capability_retriever import _discover_industries_from_qdrant
                discovered = _discover_industries_from_qdrant()
            except Exception:
                discovered = []
        else:
            discovered = sorted(list(set(d.get("industry", "") for d in use_cases_list if d.get("industry"))))

        if intent_type == "BROWSE":
            if use_cases_list:
                grouped = {}
                for doc in use_cases_list:
                    ind_name = doc.get("industry", "General").replace("_", " ").title()
                    grouped.setdefault(ind_name, []).append(f"{doc.get('doc_id', '')} ({doc.get('filename', '')})")
                
                docs_str = "\n".join([
                    f"- {ind} ({len(files)} use cases): {', '.join(files[:4])}..." 
                    for ind, files in sorted(grouped.items())
                ])
            elif discovered:
                docs_str = "\n".join([f"- {ind.replace('_', ' ').title()}" for ind in discovered])
            else:
                docs_str = "- Enterprise solutions across all active industry verticals"

            user_prompt = f"""{history_block}REQUEST: {user_request}

OUR USE CASE LIBRARY:
{docs_str}

TASK: List the industries/verticals and the count of use cases in each, along with a few examples.
Answer with a short, friendly list of industry/vertical names + count of use cases each.
No executive summary, no grounded-sources block, no product claims.
End with a warm, natural offer to explore a specific use case or prepare a pitch.
"""
            return system_prompt, user_prompt.strip()

        elif intent_type == "CLARIFY":
            matching_docs = []
            matched_vert = ""
            if use_cases_list:
                req_lower = user_request.lower()
                for doc in use_cases_list:
                    doc_ind = doc.get("industry", "").lower()
                    doc_tokens = [w for w in re.split(r"[^a-z0-9]+", doc_ind) if len(w) > 2]
                    if doc_ind in req_lower or any(tok in req_lower for tok in doc_tokens):
                        clean_name = doc.get("filename", "").split("_", 1)[-1].replace(".pdf", "").replace(".md", "").replace("_", " ").title()
                        matching_docs.append(f"- {doc.get('doc_id')} — {clean_name}")
                        matched_vert = doc.get("industry", "")
            
            if matching_docs:
                files_str = "\n".join(matching_docs)
                user_prompt = f"""{history_block}REQUEST: {user_request}
VERTICAL: {matched_vert.upper() if matched_vert else "MATCHED DOMAIN"}

AVAILABLE USE CASES:
{files_str}

TASK: List the available use cases in this area. For each one, write a short, 1-line description of what it covers based on the filename/ID.
End by asking if they'd like to build a pitch or provide a target company name.
"""
                return system_prompt, user_prompt.strip()
            else:
                if discovered:
                    opts = "\n".join([f"• {ind.replace('_', ' ').title()}" for ind in discovered])
                else:
                    opts = "• All available enterprise solution domains"
                user_prompt = f"""{history_block}REQUEST: {user_request}

TASK: Help the user narrow down which area they'd like to explore. Present our available areas:
{opts}

Keep this to a single short, friendly turn. End by asking for the company name or which industry they are interested in.
"""
                return system_prompt, user_prompt.strip()

        else:
            if context_block and "No relevant chunks found" not in context_block:
                user_prompt = f"""{history_block}REQUEST: {user_request}

{context_block}

TASK: Answer the user's question directly and conversationally as a senior enterprise solution advisor.
Cite specific capabilities using inline citations like [DOC-ID].
Be concise, helpful, and sharp. End with a natural next step or invitation to explore deeper.
"""
                return system_prompt, user_prompt.strip()
            else:
                if discovered:
                    opts = "\n".join([f"• {ind.replace('_', ' ').title()}" for ind in discovered])
                else:
                    opts = "• All active enterprise verticals and capabilities"
                user_prompt = f"""{history_block}REQUEST: {user_request}

TASK: Help the user explore our enterprise capabilities across available industries. Present the options:
{opts}

Keep this to a single short, friendly turn. End by asking which industry or specific capability they would like to explore.
"""
                return system_prompt, user_prompt.strip()

    # ── GENERATE Mode (Mode A / Mode B Structured Deliverable) ─────────────────
    system_prompt = SYSTEM_PROMPT_WITH_EMAIL if include_email else SYSTEM_PROMPT_SUMMARY_ONLY

    quality_prefix = ""
    if source_quality_note == "template_only":
        quality_prefix = _TEMPLATE_QUALITY_NOTE
    elif source_quality_note == "mixed":
        quality_prefix = _MIXED_QUALITY_NOTE

    # Company context enrichment block
    company_context_block = ""
    if client_info and client_info.has_data:
        lines = [
            "\n=== COMPANY CONTEXT (separate provenance — do NOT mix with RAG source citations) ===",
        ]
        if client_info.client_name:
            lines.append(f"Client name: {client_info.client_name}")
        if client_info.company_name:
            lines.append(f"Company: {client_info.company_name}")

        if enrichment and enrichment.get("enrichment_lines"):
            for item in enrichment["enrichment_lines"]:
                lines.append(f"- {item['text']} {item['source']}")

        lines.append(
            "\nIMPORTANT: Use this context to personalize tone and framing ONLY.\n"
            "Product claims MUST still cite an internal source ID (e.g. [FIN-001]).\n"
            "Company facts use [user-provided] or [web] tags — NEVER mark these as [unverified]."
        )
        company_context_block = "\n".join(lines)

    elif company_intel:
        intel_lines = ["\n=== TARGET COMPANY INTEL (from live web crawl) ==="]
        extracted = company_intel.get("extracted", {})
        if extracted.get("company_name"):
            intel_lines.append(f"Company: {extracted['company_name']}")
        if extracted.get("industry"):
            intel_lines.append(f"Industry: {extracted['industry']}")
        if extracted.get("products_or_services"):
            intel_lines.append(f"Products/Services: {', '.join(extracted['products_or_services'][:5])}")
        if extracted.get("recent_news_or_milestones"):
            intel_lines.append(f"Recent news: {extracted['recent_news_or_milestones'][0]}")
        company_context_block = "\n".join(intel_lines)

    email_template_block = ""
    if include_email and email_template:
        email_template_block = (
            f"\n=== INDUSTRY EMAIL TEMPLATE REFERENCE ({email_template.get('title', 'Template')}) ===\n"
            f"{email_template.get('text', '')}\n"
            f"===============================================================================\n"
        )

    format_instructions = OUTPUT_INSTRUCTIONS.get(output_type, PITCH_INSTRUCTIONS)
    target_label = f" for {company_name}" if company_name else ""

    user_prompt = f"""{quality_prefix}
{history_block}REQUEST: {user_request}
TARGET COMPANY{target_label}

{context_block}
{company_context_block}
{email_template_block}
=== YOUR TASK ===
{format_instructions}
Return ONLY valid JSON matching the schema. No markdown fences.
"""
    return system_prompt, user_prompt.strip()
