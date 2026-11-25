"""
src/config.py

Central configuration for all tunable pipeline parameters.
Every value reads from an environment variable so nothing is hardcoded.

Usage:
    from src.config import cfg

    turns = state.turns[-cfg.CHAT_HISTORY_WINDOW:]
    temperature = cfg.CHAT_TEMPERATURE
"""
from __future__ import annotations
import os


def _int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except (ValueError, TypeError):
        return default


def _float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except (ValueError, TypeError):
        return default


def _bool(key: str, default: bool) -> bool:
    val = os.environ.get(key, "").lower()
    if val in ("1", "true", "yes"):
        return True
    if val in ("0", "false", "no"):
        return False
    return default


def _str(key: str, default: str) -> str:
    return os.environ.get(key, default)


class _Config:
    """
    All pipeline tunables in one place.
    Every attribute maps 1-to-1 to an env var.
    Changing an env var takes effect on next request.
    """

    # LLM Models
    @property
    def GENERATION_MODEL(self) -> str:
        return _str("GEMINI_GENERATION_MODEL", "gemini-2.5-flash")

    @property
    def CHAT_MODEL(self) -> str:
        return _str("GEMINI_CHAT_MODEL", self.GENERATION_MODEL)

    @property
    def FALLBACK_MODEL(self) -> str:
        """The model a call is retried on ONCE, only when it failed (rate limit, server error, timeout, connection error,
        retired model). Never used for a weak answer. Defaults to the generation model, so a call already on that model has no fallback."""
        return _str("GEMINI_FALLBACK_MODEL", self.GENERATION_MODEL)

    @property
    def MODEL_FALLBACK(self) -> bool:
        """Kill switch for the failure-only fallback above."""
        return _bool("MODEL_FALLBACK", True)

    def deck_label(self, key: str) -> str:
        """Name of a slide this system adds to the template deck (env DECK_<KEY> overrides)."""
        defaults = {
            "ARCHITECTURE_TITLE": "ARCHITECTURE AT A GLANCE",
            "RECOMMENDED_STEPS_TITLE": "RECOMMENDED NEXT STEPS",
            "CALLOUT_LABEL": "CRITICAL IMPACT",
        }
        return _str(f"DECK_{key}", defaults.get(key, ""))

    @property
    def HYBRID_SEARCH(self) -> bool:
        """Fuse keyword (BM25) results with vector results (Reciprocal Rank Fusion)."""
        return _str("HYBRID_SEARCH", "true").lower() in ("1", "true", "yes", "on")

    @property
    def RERANKER(self) -> str:
        """"none" (fusion order), "llm" (Gemini re-orders the best candidates), "vertex" (Google's Ranking API scores them; needs the
        Discovery Engine API enabled and google-cloud-discoveryengine) or "cross" (a local cross-encoder; needs requirements-rerank.txt).
        Every option falls back to the fusion order when it cannot run."""
        return _str("RERANKER", "none").lower()

    @property
    def RERANK_SNIPPET_CHARS(self) -> int:
        """How much of each candidate the LLM reranker reads. Measured on eval/retrieval_gold.json (MRR, recall@8 = 1.0 for all
        three): 260 chars 0.825, 600 chars 0.918, 1000 chars 0.893. The answer is often past the first 260 characters."""
        return max(80, _int("RERANK_SNIPPET_CHARS", 600))

    @property
    def RERANK_BLEND_K(self) -> int:
        """0: the LLM reranker's order is final. N>0: its order is blended with the fusion order (reciprocal rank, constant N)."""
        return max(0, _int("RERANK_BLEND_K", 0))

    @property
    def RERANK_VERTEX_MODEL(self) -> str:
        """The Ranking API model for RERANKER=vertex: semantic-ranker-fast@latest (lower latency) or semantic-ranker-default@latest."""
        return _str("RERANK_VERTEX_MODEL", "semantic-ranker-fast@latest")

    @property
    def RERANK_VERTEX_CANDIDATES(self) -> int:
        """How many of the best chunks the Ranking API scores. Measured (fast model, MRR): 8 x 1500 chars 0.921, 12 x 1500 0.902,
        20 x 1500 0.897, 30 x 1000 0.874."""
        return max(2, min(200, _int("RERANK_VERTEX_CANDIDATES", 8)))

    @property
    def RERANK_VERTEX_CHARS(self) -> int:
        """How much of each chunk the Ranking API reads (most chunks are under 1,500 characters: this is nearly all of one)."""
        return max(80, _int("RERANK_VERTEX_CHARS", 1500))

    @property
    def RERANK_VERTEX_TIMEOUT_S(self) -> float:
        try:
            return max(1.0, float(_str("RERANK_VERTEX_TIMEOUT_S", "5")))
        except ValueError:
            return 5.0

    @property
    def RERANK_SKIP_RATIO(self) -> float:
        """0: always rerank. R>0: skip the LLM call when the best candidate's fusion score is at least R times the next one's.
        Measured on eval/retrieval_gold.json: 1.15 skips 4 of 39 searches with MRR unchanged (0.918); 1.05 skips 13 but MRR falls to 0.863."""
        try:
            return max(0.0, float(_str("RERANK_SKIP_RATIO", "1.15")))
        except ValueError:
            return 0.0

    @property
    def CROSS_ENCODER_MODEL(self) -> str:
        return _str("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2")

    @property
    def RERANK_CANDIDATES(self) -> int:
        return _int("RERANK_CANDIDATES", 12)

    @property
    def GENERATED_USE_CASE_LABEL(self) -> str:
        """Badge shown on an answer that proposes a use case which is not in the knowledge base."""
        return _str("GENERATED_USE_CASE_LABEL", "Generated use case")

    @property
    def GENERATED_USE_CASE_NOTICE(self) -> str:
        """Text shown at the top of such an answer."""
        return _str(
            "GENERATED_USE_CASE_NOTICE",
            "This is not an existing Econz use case. It was composed from related capabilities in the knowledge "
            "base and should be validated with the solutions team before it is presented to a client.",
        )

    @property
    def ADMIN_EMAILS(self) -> frozenset:
        """Verified sign-in emails that are administrators (comma separated, case-insensitive). Everyone else is a user."""
        raw = _str("ADMIN_EMAILS", "vaishnavi.n@econz.net,dinesh.h@econz.net")
        return frozenset(e.strip().lower() for e in raw.split(",") if e.strip())

    @property
    def ALLOWED_EMAIL_DOMAINS(self) -> frozenset:
        """Email domains allowed to sign in (comma separated, e.g. "econz.net"). Empty means no restriction."""
        raw = _str("ALLOWED_EMAIL_DOMAINS", "")
        return frozenset(d.strip().lower().lstrip("@") for d in raw.split(",") if d.strip())

    @property
    def ATTACHMENT_USE_CASE_NOTICE(self) -> str:
        """Text shown at the top of a use case drafted from the user's attached material."""
        return _str(
            "ATTACHMENT_USE_CASE_NOTICE",
            "This is not an existing Econz use case. It was drafted from the material you attached, with Econz "
            "capabilities only where the library supports them, and should be validated with the solutions team "
            "before it is presented to a client.",
        )

    @property
    def SCOPE_GATE(self) -> bool:
        """Refuse (instead of composing) a new-use-case request the knowledge base does not cover."""
        return _bool("SCOPE_GATE", True)

    @property
    def REVIEW_GUIDANCE(self) -> bool:
        """Show the model what the solutions team said about answers to similar questions (corrections and
        confirmations), so it does not repeat a mistake. Never replaces the evidence."""
        return _bool("REVIEW_GUIDANCE", True)

    @property
    def LIBRARY_SUPPORT_MIN(self) -> float:
        """An answer whose claims are backed by the library text they cite less than this (0 to 1) counts as COMPOSED, not found. Measured:
        real library lists 0.66 - 0.73, an invented use case 0.14 - 0.15; so 0.4 sits in the middle with room on both sides."""
        try:
            return float(os.environ.get("LIBRARY_SUPPORT_MIN", "0.4"))
        except ValueError:
            return 0.4

    @property
    def FEEDBACK_LEARNING(self) -> bool:
        """A "not useful" rating with a written expectation is checked against the library. If the library supports it,
        it guides answers to similar questions; if not, it is reported to the administrator as a gap."""
        return _bool("FEEDBACK_LEARNING", True)

    @property
    def CAPABILITY_IDEAS(self) -> bool:
        """When a requested use case is not in the library, suggest ideas from capabilities Econz already has
        (instead of only declining). Falls back to declining when no capability genuinely fits."""
        return _bool("CAPABILITY_IDEAS", True)

    # ── Cost and speed switches. Each can be turned off alone, so a change that hurts quality can be bisected and reverted.
    @property
    def SMALL_TALK_SHORTCUT(self) -> bool:
        """Answer a bare greeting / thanks / goodbye from a fixed reply, with no model call (conversation/small_talk.py)."""
        return _bool("SMALL_TALK_SHORTCUT", True)

    @property
    def ROUTING_READER(self) -> bool:
        """Ask the model-based turn reader (conversation/turn_reader.py) for a second opinion on a SHORT message that comes
        after an answer, where the keyword rules for follow-ups miss ("which do you recommend", "make it a pitch for the CFO").
        It only adds to what the rules and the understanding step decide when it is confident; any failure changes nothing."""
        return _bool("ROUTING_READER", True)

    @property
    def ROUTING_READER_MIN_CONFIDENCE(self) -> float:
        try:
            return min(1.0, max(0.0, float(os.environ.get("ROUTING_READER_MIN_CONFIDENCE", "0.6"))))
        except (TypeError, ValueError):
            return 0.6

    @property
    def DIRECTOR_LLM(self) -> bool:
        """Let the model plan retrieval when no rule does. Off: the rule-based plan is used (one model call fewer per turn)."""
        return _bool("DIRECTOR_LLM", True)

    @property
    def LLM_CLAIM_LABELS(self) -> bool:
        """Ask the model to label answer sentences Challenge / Solution / Outcome when the writer left them unlabelled."""
        return _bool("LLM_CLAIM_LABELS", True)

    @property
    def CAPABILITY_CONFIRM_LOOKS(self) -> int:
        """Sceptical reviews of a proposed idea; all must agree (1 = a single review at temperature 0). Measured: one review
        gave 24/24 clean case-runs on the ideas, refusal and paste cases (critical 9/9) with 10% fewer model calls than three."""
        return max(1, _int("CAPABILITY_CONFIRM_LOOKS", 1))

    @property
    def UTILITY_MODEL(self) -> str:
        """Model for the small classification / judging calls (understanding, scope gate, planner, judges, labels).
        Defaults to the generation model, so nothing changes until it is set (for example to a smaller, cheaper model)."""
        return _str("GEMINI_UTILITY_MODEL", "") or self.GENERATION_MODEL

    @property
    def NEED_UNCLEAR_MESSAGE(self) -> str:
        """Said when a requested topic is not in the library and the request does not say what to achieve."""
        return _str(
            "NEED_UNCLEAR_MESSAGE",
            "I don't have a use case for this topic yet, and the request doesn't say what you want to achieve. "
            "Tell me the problem it should solve, or attach the brief, and I'll suggest ideas from capabilities "
            "Econz already has. To have a full use case added, contact the administrator.",
        )

    @property
    def DELIVERABLE_OUT_OF_SCOPE_MESSAGE(self) -> str:
        """Said instead of a deck, email or document when the library holds nothing to build it from."""
        return _str(
            "DELIVERABLE_OUT_OF_SCOPE_MESSAGE",
            "I can't build that from the Econz library: nothing in it covers this topic, and a deck or document made "
            "from unrelated material would be invented. Ask me for ideas from capabilities Econz already has, and I can "
            "turn those into a proposal deck. To have a full use case added, contact the administrator.",
        )

    @property
    def FILE_SUMMARY_LABEL(self) -> str:
        """Badge on an answer that only says what the customer's own file is about (it is not a use case, so it is never 'generated')."""
        return _str("FILE_SUMMARY_LABEL", "About your file")

    @property
    def ATTACHMENT_NEXT_STEP_QUESTION(self) -> str:
        """Asked after a question about a freshly attached file is answered: the offer to look for what Econz could pitch for it."""
        return _str(
            "ATTACHMENT_NEXT_STEP_QUESTION",
            "Would you like me to find the Econz use cases and capabilities that could fit this, and shape a pitch around them? "
            "Tell me who it is for, or what they want to achieve, and I will aim it there.",
        )

    @property
    def MATERIAL_NO_RELATED_MESSAGE(self) -> str:
        """Said when the user shared material and asked for relevant use cases, but nothing in the library relates."""
        return _str(
            "MATERIAL_NO_RELATED_MESSAGE",
            "I read what you shared, but nothing in the Econz library relates closely enough to suggest as an existing "
            "use case, and I won't just repeat your text back. If you tell me the problem you want to solve with it, I "
            "can look for capabilities that fit. To have a full use case added, contact the administrator.",
        )

    @property
    def IDEAS_LABEL(self) -> str:
        return _str("IDEAS_LABEL", "Ideas from existing capabilities")

    @property
    def IDEAS_NOTICE(self) -> str:
        return _str(
            "IDEAS_NOTICE",
            "Here are practical ways Econz's existing capabilities can help with this. There is no documented "
            "Econz use case for the topic yet, so treat them as proposals rather than delivered work: validate them "
            "with the solutions team before presenting.",
        )

    @property
    def NOT_IN_LIBRARY_TAG(self) -> str:
        """The tag under the notice of ideas and generated use cases: they are not in the library, so say who can add them."""
        return _str("NOT_IN_LIBRARY_TAG", "**Not in the library.** Please contact the administrator to have it added.")

    @property
    def SCOPE_GATE_ADMIN_CONTACT(self) -> str:
        """Who to contact when a request is outside the library (empty = just 'the administrator')."""
        return _str("SCOPE_GATE_ADMIN_CONTACT", "")

    @property
    def SCOPE_GATE_OUT_OF_SCOPE_MESSAGE(self) -> str:
        return _str(
            "SCOPE_GATE_OUT_OF_SCOPE_MESSAGE",
            "This topic is outside the current Econz use-case library, so I can't produce a use case for it "
            "without making things up. Please contact the administrator to have it added or reviewed.",
        )

    @property
    def EXPLANATORY_NOTE(self) -> str:
        """One closing line for an answer that explains or illustrates beyond what its documents state."""
        return _str("EXPLANATORY_NOTE", "Some points explain or illustrate beyond what the documents state.")

    @property
    def COMPANY_NAME(self) -> str:
        """The company name printed in generated files (deck footer, presenter line, fallback contact)."""
        return _str("COMPANY_NAME", "Econz")

    @property
    def TURN_READER_SHADOW(self) -> bool:
        """Run the turn reader beside every turn and log whether it agrees with the routing that ran (no effect on answers)."""
        return _str("TURN_READER_SHADOW", "false").lower() in ("1", "true", "yes", "on")

    @property
    def TURN_READER_LOG(self) -> str:
        """Optional JSONL file the shadow comparison is appended to (otherwise it is only printed)."""
        return _str("TURN_READER_LOG", "")

    @property
    def LLM_THINKING_BUDGET(self) -> int:
        """Thinking tokens for Flash models: 0 = off (fast, default), -1 = model default."""
        return _int("LLM_THINKING_BUDGET", 0)

    @property
    def LIST_PAGE_SIZE(self) -> int:
        """How many documents of a long "list all" answer are written in full (the rest are listed by
        title and can be continued). 0 = no paging: every document is written in full."""
        return max(0, _int("LIST_PAGE_SIZE", 10))

    @property
    def UNDERSTANDING_MODE(self) -> str:
        """"model": the language model decides what a message means and the keyword rules are only a
        fallback for when it is unavailable. "rules": the keyword rules decide first (offline / tests)."""
        return "rules" if _str("UNDERSTANDING_MODE", "model").strip().lower() == "rules" else "model"

    @property
    def LLM_TIMEOUT_MS(self) -> int:
        """Per-request timeout for deliverable-generation LLM calls, in milliseconds."""
        return _int("LLM_TIMEOUT_MS", 90000)

    # Temperature
    @property
    def CHAT_TEMPERATURE(self) -> float:
        return _float("CHAT_TEMPERATURE", 0.7)

    @property
    def RAG_TEMPERATURE(self) -> float:
        # 0 by default: the same question over the same evidence should give the same answer.
        return _float("RAG_TEMPERATURE", 0.0)

    @property
    def COPY_MIN_RUN(self) -> int:
        """Consecutive words copied from the evidence that count as copy-pasting."""
        return _int("COPY_MIN_RUN", 8)

    @property
    def COPY_RETRY_RATIO(self) -> float:
        """If at least this share of claims copy the evidence, ask for ONE rewrite."""
        return _float("COPY_RETRY_RATIO", 0.34)

    @property
    def RAG_SEED(self) -> int:
        return _int("RAG_SEED", 7)

    @property
    def REWRITER_TEMPERATURE(self) -> float:
        return _float("REWRITER_TEMPERATURE", 0.0)

    @property
    def FALLBACK_TEMPERATURE(self) -> float:
        return _float("FALLBACK_TEMPERATURE", 0.4)

    # History Windows
    @property
    def CHAT_HISTORY_WINDOW(self) -> int:
        return _int("CHAT_HISTORY_WINDOW", 5)

    @property
    def PLAIN_LANGUAGE_GUARD(self) -> bool:
        """A "Solution" line that still names cloud services or tools is rewritten once into what the customer's people get
        (src/generation/plain_language.py). Off = the writer's wording is shown as it is."""
        return _bool("PLAIN_LANGUAGE_GUARD", True)

    @property
    def CONVERSATION_MEMORY(self) -> bool:
        """One shared conversation memory (pinned facts + earlier one-liners + recent turns, within a size budget) for the follow-up,
        drafting and turn-reading stages, in place of separate fixed turn counts. Off until the conversation gate has passed with it."""
        return _bool("CONVERSATION_MEMORY", False)

    @property
    def CONVERSATION_MEMORY_CHARS(self) -> int:
        return max(600, _int("CONVERSATION_MEMORY_CHARS", 3000))

    @property
    def RAG_HISTORY_WINDOW(self) -> int:
        return _int("RAG_HISTORY_WINDOW", 3)

    @property
    def QUERY_UNDERSTANDING_HISTORY_WINDOW(self) -> int:
        return _int("QUERY_UNDERSTANDING_HISTORY_WINDOW", 3)

    @property
    def QUERY_REWRITER_HISTORY_WINDOW(self) -> int:
        return _int("QUERY_REWRITER_HISTORY_WINDOW", 3)

    # Retrieval Depths
    @property
    def DEFAULT_TOP_K(self) -> int:
        return _int("DEFAULT_TOP_K", 30)

    @property
    def DEFAULT_TOP_N(self) -> int:
        return _int("DEFAULT_TOP_N", 10)

    @property
    def SYNTHESIS_TOP_K(self) -> int:
        return _int("SYNTHESIS_TOP_K", 30)

    @property
    def SYNTHESIS_TOP_N(self) -> int:
        return _int("SYNTHESIS_TOP_N", 10)

    @property
    def STANDARD_TOP_K(self) -> int:
        return _int("STANDARD_TOP_K", 20)

    @property
    def NARROW_TOP_K(self) -> int:
        return _int("NARROW_TOP_K", 15)

    # Retry / Resilience
    @property
    def GENERATION_MAX_RETRIES(self) -> int:
        return _int("GENERATION_MAX_RETRIES", 1)

    @property
    def DELIVERABLE_MAX_RETRIES(self) -> int:
        return _int("DELIVERABLE_MAX_RETRIES", 1)

    # Context Limits
    @property
    def CONTEXT_MAX_CHARS(self) -> int:
        return _int("CONTEXT_MAX_CHARS", 5000)

    @property
    def HISTORY_MAX_CHARS_PER_TURN(self) -> int:
        return _int("HISTORY_MAX_CHARS_PER_TURN", 300)

    # Feature Flags
    @property
    def ENABLE_FALLBACK_RESPONSE(self) -> bool:
        return _bool("ENABLE_FALLBACK_RESPONSE", True)

    @property
    def ENABLE_RAG_HISTORY_INJECTION(self) -> bool:
        return _bool("ENABLE_RAG_HISTORY_INJECTION", True)

    @property
    def ENABLE_CHAT_HISTORY(self) -> bool:
        return _bool("ENABLE_CHAT_HISTORY", True)

    @property
    def ENABLE_STREAMING(self) -> bool:
        return _bool("ENABLE_STREAMING", False)


# Singleton - import and use everywhere
cfg = _Config()
