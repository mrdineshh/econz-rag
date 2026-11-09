"""
src/generation/output_schemas.py

Defines the three fixed output schemas for Node 4 (generate_structured_output)
and the per-content-type Gemini response_schema + system-prompt addenda.

Design rules:
  - Each content_type maps to exactly one Pydantic schema.
  - The schema is passed to Gemini as response_schema so minItems/maxItems
    are enforced at the API call level.
  - A companion system-prompt addendum (CONTENT_TYPE_PROMPT_ADDENDA) is
    appended to the main system prompt for every content_type that has one.
  - structure_guard.py performs code-level post-call checks for rules that
    Gemini's schema enforcement cannot guarantee (slide order, char limits).

No citations field appears anywhere in these schemas — the citation-leak
guard runs separately after structure validation.
"""

from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field


# ── 1. pitch_outline ──────────────────────────────────────────────────────────

PITCH_LAYOUT_ORDER: List[str] = [
    "title",
    "snapshot",
    "problem",
    "capability",
    "proof",
    "cta",
]

PitchLayoutType = Literal["title", "snapshot", "problem", "capability", "proof", "cta"]


class PitchSlide(BaseModel):
    """One slide in the fixed 6-slide pitch deck."""

    slide_number: int = Field(..., ge=1, le=6)
    layout_type: PitchLayoutType = Field(
        ...,
        description="Fixed slot identifier — must appear in canonical order.",
    )
    slide_title: str = Field(..., description="Under 8 words.")
    bullets: List[str] = Field(
        default_factory=list,
        min_length=0,
        max_length=4,
        description=(
            "Empty list for title slide. "
            "2-3 for snapshot/problem/proof. "
            "3-4 for capability. "
            "1-2 for cta."
        ),
    )


class PitchOutline(BaseModel):
    """
    Fixed 6-slide pitch deck schema.

    render_output (Node 5) maps slides[N] → PPTX layout by index/layout_type
    without any content-sniffing logic.
    """

    company_name: str = Field(..., description="Prospect or target company name.")
    tagline: str = Field(..., description="One line, under 12 words.")
    slides: List[PitchSlide] = Field(
        ...,
        min_length=6,
        max_length=6,
        description="Exactly 6 slides in canonical layout order.",
    )


# ── 2. one_slide_summary ──────────────────────────────────────────────────────

class OneSlideSummary(BaseModel):
    """
    Single-slide executive summary.

    Exactly 3 bullets, each covering a distinct point.
    """

    title: str = Field(..., description="Under 8 words.")
    subtitle: str = Field(..., description="One line, under 15 words.")
    bullets: List[str] = Field(
        ...,
        min_length=3,
        max_length=3,
        description="Exactly 3 bullets, ordered by prospect importance (most compelling first).",
    )
    cta: str = Field(..., description="One sentence stating a concrete next step.")


# ── 3. email_draft ────────────────────────────────────────────────────────────

class EmailDraft(BaseModel):
    """
    Fixed-section cold-outreach email.

    render_output (Node 5) appends sign-off with name/title from the user's
    profile — do NOT include a full signature block here.
    """

    subject: str = Field(..., description="Under 60 characters, specific to prospect/industry.")
    opening_hook: str = Field(
        ...,
        description="1-2 sentences referencing something specific to the prospect.",
    )
    body_paragraphs: List[str] = Field(
        ...,
        min_length=2,
        max_length=3,
        description=(
            "2-3 paragraphs, each 2-4 sentences. "
            "para[0]=business problem/context, "
            "para[1]=relevant capability/solution, "
            "para[2] (optional)=proof point only if facts support it."
        ),
    )
    cta: str = Field(..., description="Exactly one sentence, one clear ask.")
    sign_off: str = Field(..., description="Short sign-off phrase only, e.g. 'Best,' or 'Looking forward,'")


# ── Schema registry ────────────────────────────────────────────────────────────

CONTENT_TYPE_SCHEMA: dict[str, type] = {
    "pitch_outline":     PitchOutline,
    "one_slide_summary": OneSlideSummary,
    "email_draft":       EmailDraft,
}

VALID_CONTENT_TYPES = frozenset(CONTENT_TYPE_SCHEMA.keys())


# ── System-prompt addenda ──────────────────────────────────────────────────────
# Appended verbatim to the main system prompt in Node 4 when content_type is set.

CONTENT_TYPE_PROMPT_ADDENDA: dict[str, str] = {

    "pitch_outline": """\
## OUTPUT STRUCTURE — pitch_outline (MANDATORY)

Produce exactly 6 slides in this fixed order: title, snapshot, problem,
capability, proof, cta. Do not add, remove, merge, or reorder slides.

Bullet rules:
- title slide:   bullets = [] (empty array), fill company_name and tagline only.
- snapshot:      2-3 bullets — company/industry context relevant to the prospect.
- problem:       2-3 bullets — the business problem being addressed.
- capability:    3-4 bullets — what Econz's solution/capability does.
- proof:         2-3 bullets — use case, outcome, or metric from the evidence.
                 If the evidence contains no proof point/use case/metric, write
                 bullets stating relevant capability fit instead.
                 NEVER invent a metric or case study that is not in the evidence.
- cta:           1-2 bullets ending in a clear proposed next step (e.g. discovery
                 call, pilot, demo).

Each bullet is one sentence, under 20 words. No sub-bullets. No markdown bold.
tagline is one line, under 12 words. slide_title is under 8 words.
""",

    "one_slide_summary": """\
## OUTPUT STRUCTURE — one_slide_summary (MANDATORY)

Produce exactly 3 bullets — no more, no fewer.
Each bullet covers a distinct point (do not split one idea across two bullets
or combine two ideas into one).
Order bullets by importance to the prospect, most compelling first.
cta is one sentence and states a concrete, specific next step.
title is under 8 words. subtitle is under 15 words.
""",

    "email_draft": """\
## OUTPUT STRUCTURE — email_draft (MANDATORY)

Structure:
1. subject:         Under 60 characters, specific to the prospect/industry.
                    No generic subject lines such as "Quick question" or "Following up".
2. opening_hook:    1-2 sentences referencing something specific to the prospect
                    (industry, company context). Not a generic greeting.
3. body_paragraphs: 2-3 paragraphs, each 2-4 sentences:
                    - paragraph 1: the business problem/context
                    - paragraph 2: the relevant capability/solution
                    - paragraph 3 (optional): proof point only if the evidence
                      contains one — do not fabricate.
4. cta:             Exactly one sentence, one clear ask (e.g. "Worth a 20-minute
                    call next week?"). Not multiple asks in one sentence.
5. sign_off:        Short phrase only — no full name, title, or signature block
                    (those are added by render_output from the user's profile).
""",
}
