"""
src/generation/response_schema.py

Unified response schema separating clean, user-facing formatted content
from internal provenance, audit metadata, and grounding information.
"""

from pydantic import BaseModel, Field
from typing import Optional, Any


class SectionBlock(BaseModel):
    """Clean structured section with heading and text."""
    title: str
    content: str
    bullets: list[str] = Field(default_factory=list)


class CleanEmailCard(BaseModel):
    """Sanitized cold outreach email draft."""
    subject: str
    intro: str
    main_content: str
    closing: str
    full_email_text: str = ""


class UserFacingResponse(BaseModel):
    """
    Clean, human-readable response formatted for seamless display
    like ChatGPT or Gemini. Free of internal IDs and provenance markers.
    """
    title: Optional[str] = None
    opening: Optional[str] = None
    formatted_markdown: str = ""   # Primary clean markdown text for chat rendering
    summary: Optional[str] = None
    sections: list[SectionBlock] = Field(default_factory=list)
    bullets: list[str] = Field(default_factory=list)
    closing: Optional[str] = None
    business_value: Optional[str] = None
    status_badge: str = "Evidence-backed"  # "Evidence-backed" | "Adapted from related capabilities" | "Proposed application" | "Illustrative template match"
    email_draft: Optional[CleanEmailCard] = None


class EvidenceItem(BaseModel):
    """One grounded source capability in the expandable evidence drawer."""
    doc_id: str
    filename: str
    capability: str
    relevance_explanation: str
    industry: str = "General"
    score: Optional[float] = None
    doc_type: str = "use_case"


class AuditClaim(BaseModel):
    """A claim mapped to its underlying document provenance."""
    claim_text: str
    tag_type: str                  # "grounded" | "adapted" | "pattern" | "generated" | "unverified"
    source_doc_ids: list[str] = Field(default_factory=list)
    source_vertical: Optional[str] = None
    target_vertical: Optional[str] = None


class ProvenanceMetadata(BaseModel):
    """
    Internal provenance, audit trail, and capability metadata.
    Consumed by expandable evidence drawers and administrative audit logs.
    """
    source_doc_ids: list[str] = Field(default_factory=list)
    retrieval_verdict: str = "MATCH"   # "MATCH" | "TOPIC_COVERED" | "NO_MATCH"
    status_badge: str = "Evidence-backed"
    confidence_score: float = 1.0
    grounding_info: dict = Field(default_factory=dict)
    novelty_classification: Optional[str] = None
    claim_classifications: list[dict] = Field(default_factory=list)
    audit_trail: list[AuditClaim] = Field(default_factory=list)
    evidence_drawer: list[EvidenceItem] = Field(default_factory=list)
    innovation_trace: Optional[dict] = None


class UnifiedResponse(BaseModel):
    """Complete response payload containing both user-facing and provenance layers."""
    user_facing: UserFacingResponse
    provenance: ProvenanceMetadata
