"""
src/conversation/conversation_models.py

Phase 7: Conversational Grounded Intelligence — Data Models

Core data structures representing conversation turns, conversational state,
reference resolutions, rewritten standalone queries, and multi-turn responses.

Invariants:
  - Conversation history is context, NOT evidence.
  - Previous assistant responses are non-authoritative.
  - ResolvedQuery separates the original user turn from the standalone retrieval query.
  - Ambiguous references are tracked with is_clarification_needed=True without guessing.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.generation.response_models import GroundedResponse


# ── Conversational Turn Intent ────────────────────────────────────────────────

class TurnIntent(str, Enum):
    """
    Classification of conversational flow across turns.
    Determines how preceding turns inform the current query rewriting.
    """
    NEW_QUERY            = "NEW_QUERY"            # Independent query requiring no antecedent
    CONTINUE_PREVIOUS    = "CONTINUE_PREVIOUS"    # Follow-up directly building on prior topic/entities
    TOPIC_FOLLOWUP       = "TOPIC_FOLLOWUP"       # Follow-up on the same topic (same domain, different angle)
    DOMAIN_SWITCH        = "DOMAIN_SWITCH"        # Shift to a different industry/domain
    DEEPER_SYNTHESIS     = "DEEPER_SYNTHESIS"     # Multi-domain or multi-concept synthesis follow-up
    CLARIFICATION_NEEDED = "CLARIFICATION_NEEDED" # Ambiguous pronoun/demonstrative requiring user input
    CONTEXT_RESET        = "CONTEXT_RESET"        # Explicit reset instruction ("forget previous topic")
    CHAT                 = "CHAT"                 # Greeting, thanks, or conversational filler — no retrieval


# ── Reference Resolution & Query Rewriting ────────────────────────────────────

class ResolvedReference(BaseModel):
    """Details of an anaphoric or demonstrative reference resolved from context."""
    original_phrase: str = Field(..., description="The pronoun or reference phrase (e.g., 'that', 'those', 'the previous solution').")
    resolved_to: str = Field(..., description="The resolved antecedent concept/entity (e.g., 'BFSI fraud detection capabilities').")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence score of resolution.")
    is_ambiguous: bool = Field(default=False, description="True if multiple plausible antecedents conflict.")


class ResolvedQuery(BaseModel):
    """
    The output of contextual resolution and query rewriting.
    Provides the standalone query used for Phase 5 vector and metadata retrieval.
    """
    original_user_query: str = Field(..., description="Exact raw text entered by the user for this turn.")
    standalone_query: str = Field(..., description="De-contextualized standalone query suitable for retrieval.")
    turn_intent: TurnIntent = Field(..., description="Classified turn flow intent.")
    resolved_references: List[ResolvedReference] = Field(default_factory=list, description="References resolved in this turn.")
    active_domains: List[str] = Field(default_factory=list, description="Canonical industry domains relevant to this turn.")
    active_entities: List[str] = Field(default_factory=list, description="Key concepts, capabilities, or topics active in this turn.")
    is_clarification_needed: bool = Field(default=False, description="True if ambiguity requires asking the user for clarification.")
    clarification_prompt: Optional[str] = Field(default=None, description="Prompt asking user to clarify ambiguous reference.")
    is_context_reset: bool = Field(default=False, description="True if the user explicitly requested a context reset.")
    retrieval_plan: Optional[Any] = Field(default=None, description="Structured retrieval plan containing retrieval mode, scope, and filters.")


# ── Conversation Turn & State ─────────────────────────────────────────────────

class ConversationTurn(BaseModel):
    """A single completed turn in a multi-turn conversation."""
    turn_id: int = Field(..., description="1-indexed sequence number of the turn.")
    user_query: str = Field(..., description="Original user message for this turn.")
    resolved_query: ResolvedQuery = Field(..., description="Resolved standalone query and metadata.")
    grounded_response: Optional[GroundedResponse] = Field(default=None, description="Grounded response from Phase 6 (if generated).")
    timestamp_iso: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO 8601 timestamp of turn execution.",
    )


class ConversationState(BaseModel):
    """
    Lightweight state representing the conversational history for a single conversation_id.
    Maintains ONLY context necessary for query rewriting and reference resolution.
    Never stores private profiling or treats previous claims as authoritative evidence.
    """
    conversation_id: str = Field(..., description="Unique conversation identifier.")
    turns: List[ConversationTurn] = Field(default_factory=list, description="History of turns in chronological order.")
    active_domains: List[str] = Field(default_factory=list, description="Currently active industry domains.")
    active_entities: List[str] = Field(default_factory=list, description="Currently active concept / capability entities.")
    last_standalone_query: Optional[str] = Field(default=None, description="Standalone query from the most recent turn.")
    last_chunk_ids: List[str] = Field(default_factory=list, description="Chunk IDs cited in the most recent grounded response.")
    last_turn_intent: Optional[TurnIntent] = Field(default=None, description="Turn intent from the most recent turn.")
    generated_types: List[str] = Field(
        default_factory=list,
        description="Deliverable types already produced in this conversation (drives progressive next-step suggestions).",
    )
    pending_email: Optional[Dict[str, Any]] = Field(
        default=None,
        description="An email request waiting for the recipient details the assistant asked for: "
                    "{'request': original message, 'details': what is known so far}.",
    )
    created_at_iso: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO timestamp of conversation creation.",
    )
    updated_at_iso: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO timestamp of last state update.",
    )
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Optional system metadata.")

    def get_turn_count(self) -> int:
        return len(self.turns)

    def get_last_turn(self) -> Optional[ConversationTurn]:
        return self.turns[-1] if self.turns else None


# ── Conversational Pipeline Final Response ────────────────────────────────────

class ConversationResponse(BaseModel):
    """The final response object returned by the Phase 7 Conversational Pipeline."""
    conversation_id: str = Field(..., description="Conversation identifier.")
    turn_id: int = Field(..., description="Turn sequence number.")
    user_query: str = Field(..., description="Original user query.")
    resolved_query: ResolvedQuery = Field(..., description="Contextually resolved and rewritten query details.")
    grounded_response: Optional[GroundedResponse] = Field(
        default=None,
        description="Authoritative Phase 6 grounded response (None if clarification was requested).",
    )
    clarification_needed: bool = Field(default=False, description="True if system halted to request user clarification.")
    clarification_message: Optional[str] = Field(default=None, description="Clarification request message.")
    context_reset: bool = Field(default=False, description="True if this turn reset conversational context.")
    evidence_package: Optional[Any] = Field(default=None, description="Authoritative Phase 5 EvidencePackage.")
    total_latency_ms: float = Field(default=0.0, description="End-to-end conversational pipeline latency in ms.")
    error: str = Field(default="", description="Error description if pipeline encountered an unrecoverable failure.")
    route: str = Field(default="", description="Set when a turn took a dedicated route: rework | detail | analysis | file (an answer that says what the customer's own file is about).")
    trace: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Per-turn timing: time in each pipeline stage and every model call (never prompt or answer text). Not sent to users.",
    )
    coverage_note: str = Field(
        default="",
        description="Set when the user asked for several things and the answer left some out: names what it did not cover.",
    )
    proposal_basis: bool = Field(
        default=False,
        description="True when a deliverable was built on a generated answer, ideas or the user's own file: it is a proposal, not a delivered offering.",
    )
    list_paging: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Set when a long complete-list answer was paged: which documents were written in full and what remains.",
    )
    deliverables: Optional[List[Any]] = Field(
        default=None,
        description="List of DeliverableContent objects from the Content & Deliverable Sub-Agent. "
                    "None when deliverable_type == NONE (plain Q&A path).",
    )
