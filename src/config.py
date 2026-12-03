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


# ── the pipeline profile: one switch for every setting the redesign added ───────────────────────────────────────────────────────────
# RAG_PROFILE=legacy restores the behaviour from before the redesign in one step (the earlier answer layout and sales voice, the plain-language
# rewrite, the earlier context packing, no diversity, the earlier claim validator, no capability expansion, no transient-error retries, and the
# keyword-and-rules retrieval). RAG_PROFILE=v2 turns the whole redesigned pipeline on, smart retrieval included. Unset, every setting keeps its
# own default. A setting that is set by name always wins over the profile, so one part can be rolled back (or forward) alone.
def _profile() -> str:
    value = os.environ.get("RAG_PROFILE", "").strip().lower()
    return value if value in ("legacy", "v2") else ""


def _explicit(key: str) -> bool:
    return os.environ.get(key, "").strip() != ""


def _pick(key: str, default, legacy=None, v2=None):
    """The profile's value for `key` when it is not set by name: (explicit?, value)."""
    if _explicit(key):
        return True, None
    profile = _profile()
    if profile == "legacy" and legacy is not None:
        return False, legacy
    if profile == "v2" and v2 is not None:
        return False, v2
    return False, default


def _pbool(key: str, default: bool, legacy=None, v2=None) -> bool:
    explicit, value = _pick(key, default, legacy, v2)
    return _bool(key, default) if explicit else bool(value)


def _pint(key: str, default: int, legacy=None, v2=None) -> int:
    explicit, value = _pick(key, default, legacy, v2)
    return _int(key, default) if explicit else int(value)


def _pfloat(key: str, default: float, legacy=None, v2=None) -> float:
    explicit, value = _pick(key, default, legacy, v2)
    return _float(key, default) if explicit else float(value)


def _pstr(key: str, default: str, legacy=None, v2=None) -> str:
    explicit, value = _pick(key, default, legacy, v2)
    return _str(key, default) if explicit else str(value)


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

    # Smart retrieval (off by default): one model call reads what the person needs before the library is searched.
    @property
    def SMART_RETRIEVAL(self) -> bool:
        return _pbool("SMART_RETRIEVAL", False, legacy=False, v2=True)

    # ── Query understanding and retrieval planning: every tunable of those steps, so none is fixed in code ─────────────────────────────
    # Spelling help for library names (src/conversation/query_vocab.py)
    @property
    def SPELLING_AUTO_MIN_LENGTH(self) -> int:
        """A misspelt name is corrected without asking only if it has at least this many letters (a shorter word is too easily another word)."""
        return max(3, _int("SPELLING_AUTO_MIN_LENGTH", 7))

    @property
    def SPELLING_AUTO_MAX_EDITS(self) -> int:
        """...and is at most this many single-letter edits (swap, missing, extra, wrong) from the library name."""
        return max(0, _int("SPELLING_AUTO_MAX_EDITS", 1))

    @property
    def SPELLING_HINT_MIN_LENGTH(self) -> int:
        """A less certain match (not applied) is only mentioned to the model when the word has at least this many letters."""
        return max(3, _int("SPELLING_HINT_MIN_LENGTH", 5))

    @property
    def SPELLING_HINT_MAX_EDITS(self) -> int:
        return max(0, _int("SPELLING_HINT_MAX_EDITS", 2))

    @property
    def SPELLING_MAX_PHRASE_WORDS(self) -> int:
        """Library names longer than this many words are not used for spelling matches."""
        return max(1, _int("SPELLING_MAX_PHRASE_WORDS", 4))

    @property
    def SPELLING_TRUSTED_SIMILARITY(self) -> float:
        """The model's "corrected question" is accepted as a spelling fix only if it is at least this similar (0-100) to what was typed."""
        return _float("SPELLING_TRUSTED_SIMILARITY", 90.0)

    # The understanding step (src/conversation/query_understanding_agent.py, need_reader.py)
    @property
    def UNDERSTANDING_RECENT_TURNS(self) -> int:
        """The latest turns that are always read when understanding a message."""
        return max(0, _int("UNDERSTANDING_RECENT_TURNS", 3))

    @property
    def UNDERSTANDING_EARLIER_TURNS(self) -> int:
        """Up to this many older turns are read too, when the message is clearly about them."""
        return max(0, _int("UNDERSTANDING_EARLIER_TURNS", 2))

    @property
    def UNDERSTANDING_EARLIER_MIN_SIMILARITY(self) -> float:
        """An older turn counts as "what the message is about" at this similarity (0-100) or more."""
        return _float("UNDERSTANDING_EARLIER_MIN_SIMILARITY", 45.0)

    @property
    def UNDERSTANDING_SIMPLE_MAX_WORDS(self) -> int:
        """Only a message of at most this many words may be decided by the keyword rules; a longer one is read by the model."""
        return max(1, _int("UNDERSTANDING_SIMPLE_MAX_WORDS", 14))

    @property
    def UNDERSTANDING_CONFIRM_BELOW(self) -> float:
        """Below this confidence a reading that carries a doubt is asked about instead of guessed."""
        return _float("UNDERSTANDING_CONFIRM_BELOW", 0.7)

    @property
    def UNDERSTANDING_TIMEOUT_S(self) -> float:
        """How long the understanding call may take before the keyword rules are used instead."""
        return max(1.0, _float("UNDERSTANDING_TIMEOUT_S", 12.0))

    @property
    def UNDERSTANDING_TEXT_CHARS(self) -> int:
        """Longest free-text field (a corrected question, a subject, a clarifying question) accepted from the model."""
        return max(40, _int("UNDERSTANDING_TEXT_CHARS", 600))

    @property
    def UNDERSTANDING_LABEL_CHARS(self) -> int:
        """Longest label (an intent, an answer type, an entity type) accepted from the model."""
        return max(8, _int("UNDERSTANDING_LABEL_CHARS", 40))

    @property
    def UNDERSTANDING_MAX_ENTITIES(self) -> int:
        return max(1, _int("UNDERSTANDING_MAX_ENTITIES", 12))

    @property
    def NEED_MAX_CAPABILITIES(self) -> int:
        return max(1, _int("NEED_MAX_CAPABILITIES", 6))

    @property
    def NEED_MAX_QUERIES(self) -> int:
        return max(1, _int("NEED_MAX_QUERIES", 6))

    @property
    def NEED_TIMEOUT_MS(self) -> int:
        return max(1000, _int("NEED_TIMEOUT_MS", 12000))

    @property
    def NEED_TEXT_CHARS(self) -> int:
        """Longest need or search phrase kept from the model's reading."""
        return max(40, _int("NEED_TEXT_CHARS", 400))

    @property
    def NEED_INPUT_CHARS(self) -> int:
        """How much of the message is sent to the model that reads the need."""
        return max(200, _int("NEED_INPUT_CHARS", 4000))

    @property
    def NEED_HISTORY_CHARS(self) -> int:
        return max(100, _int("NEED_HISTORY_CHARS", 600))

    # Planning the searches (src/retrieval/query_plan.py)
    @property
    def SEARCH_MAX_QUERIES(self) -> int:
        """Most searches run for one question (the person's own question counts as one)."""
        return max(1, _int("SEARCH_MAX_QUERIES", 4))

    @property
    def SEARCH_CONFIDENT_ENOUGH(self) -> float:
        """At or above this confidence a clear question is searched as asked, with no extra phrasings."""
        return _float("SEARCH_CONFIDENT_ENOUGH", 0.9)

    @property
    def SEARCH_MAX_ALTERNATIVE_WORDS(self) -> int:
        return max(3, _int("SEARCH_MAX_ALTERNATIVE_WORDS", 12))

    @property
    def SEARCH_PRIMARY_MAX_WORDS(self) -> int:
        """A question longer than this is searched by its understood form instead of its own words."""
        return max(5, _int("SEARCH_PRIMARY_MAX_WORDS", 60))

    @property
    def SEARCH_WEIGHT_PRIMARY(self) -> float:
        """Weights in the rank fusion of the searches: the person's own question, the understood need, a part of the question, a rewording."""
        return _float("SEARCH_WEIGHT_PRIMARY", 1.0)

    @property
    def SEARCH_WEIGHT_NEED(self) -> float:
        return _float("SEARCH_WEIGHT_NEED", 0.8)

    @property
    def SEARCH_WEIGHT_CAPABILITY(self) -> float:
        return _float("SEARCH_WEIGHT_CAPABILITY", 0.5)

    @property
    def SEARCH_WEIGHT_ALTERNATIVE(self) -> float:
        return _float("SEARCH_WEIGHT_ALTERNATIVE", 0.6)

    @property
    def NEAR_DUPLICATE_SHARE(self) -> float:
        """Two chunks are one when at least this share of their words is the same (and they are about as long)."""
        return _float("NEAR_DUPLICATE_SHARE", 0.92)

    @property
    def NEAR_DUPLICATE_LENGTH_RATIO(self) -> float:
        return _float("NEAR_DUPLICATE_LENGTH_RATIO", 0.8)

    @property
    def LEX_DEPTH(self) -> int:
        """How many keyword-search hits are fused with the vector hits."""
        return max(1, _int("LEX_DEPTH", 30))

    @property
    def LEX_WEIGHT(self) -> float:
        """Weight of the keyword ranking against the vector ranking in the fusion."""
        return _float("LEX_WEIGHT", 0.3)

    # Keeping an answer short (src/generation/tighten.py, and the instruction given to the writer)
    @property
    def ANSWER_STYLE(self) -> str:
        """natural: the answer is written to fit what was asked (a fact, an explanation, a comparison, a summary, a list, a recommendation, a
        technical walk-through), as prose or bullets as fits, in the library's own terminology, with no fixed Challenge / Solution / Outcome layout,
        no sentence or section limits, no sales voice and no removal of technical terms. legacy: the earlier fixed layout and sales voice, the
        plain-language rewrite and the trimming limits (kept so the two can be compared and the change rolled back). A deliverable the person
        asks for (a deck, an email, a one-pager) has its own schema either way."""
        return "legacy" if _pstr("ANSWER_STYLE", "natural", legacy="legacy").strip().lower() == "legacy" else "natural"

    @property
    def RAG_PROFILE(self) -> str:
        """legacy | v2 | "" (see the note above the helpers). The one variable that rolls the whole redesign back, or forward."""
        return _profile()

    @property
    def CLAIM_VERIFY_MODE(self) -> str:
        """full: every claim, FACT or DERIVED, is verified against all the chunks it cites (src/generation/claim_verifier.py). legacy: the earlier
        validator: a FACT needs 40% of its words in a cited chunk, a DERIVED claim needs only a citation, and a guarantee, certification or metric phrase
        is blocked even when the evidence states it."""
        return "legacy" if _pstr("CLAIM_VERIFY_MODE", "full", legacy="legacy").strip().lower() == "legacy" else "full"

    @property
    def ANSWER_DISCOVERY_QUESTION(self) -> bool:
        """After an answer the writer gave no follow-up for, add a scripted discovery question ("What is your customer trying to achieve?", "How does
        your customer handle this today?", "Which team would use this first?"). Default: on for the legacy style, off for the natural one, where the
        writer's own follow-up (only when a specific answer would help) is the only one."""
        if _explicit("ANSWER_DISCOVERY_QUESTION"):
            return _bool("ANSWER_DISCOVERY_QUESTION", False)
        return self.ANSWER_STYLE == "legacy"

    @property
    def LIBRARY_SUPPORT_MIN_NATURAL(self) -> float:
        """The 'composed, not found' floor for a NATURAL answer (LIBRARY_SUPPORT_MIN is the legacy one). Every claim of a natural answer is already
        verified one by one (an unbacked claim is dropped, a figure or name the sources lack is blocked), so the answer-level average only has to catch an
        answer that is mostly not from the library, not an explanation whose claims are each partly backed inferences."""
        return min(1.0, max(0.0, _float("LIBRARY_SUPPORT_MIN_NATURAL", 0.25)))

    @property
    def ANSWER_INLINE_CITATIONS(self) -> bool:
        """Show a numbered marker ([1], [2]) after each statement, numbered by the document it rests on (the sources are listed with the same numbers in
        the response's provenance). Off: citations are kept on every statement and shown as the cited sources, with no marker in the text."""
        return _bool("ANSWER_INLINE_CITATIONS", False)

    @property
    def ANSWER_DUPLICATE_SHARE(self) -> float:
        """A statement is a repeat (and is merged into the earlier one, keeping its citations) only when at most this much of it is NEW words (1 minus
        this share), it adds no figure or name, and the earlier statement says it. Used by the natural style; the legacy trimming has its own rule."""
        return min(1.0, max(0.5, _float("ANSWER_DUPLICATE_SHARE", 0.85)))

    @property
    def ANSWER_MAX_SECTIONS(self) -> int:
        return max(1, _int("ANSWER_MAX_SECTIONS", 3))

    @property
    def ANSWER_MAX_CHALLENGE(self) -> int:
        return max(1, _int("ANSWER_MAX_CHALLENGE", 1))

    @property
    def ANSWER_MAX_SOLUTION(self) -> int:
        return max(1, _int("ANSWER_MAX_SOLUTION", 3))

    @property
    def ANSWER_MAX_OUTCOME(self) -> int:
        return max(1, _int("ANSWER_MAX_OUTCOME", 2))

    @property
    def ANSWER_MAX_OTHER(self) -> int:
        """Most sentences kept under a label other than the three above (or none)."""
        return max(1, _int("ANSWER_MAX_OTHER", 3))

    @property
    def ANSWER_REPEAT_SHARE(self) -> float:
        """A line is a repeat when this share of the shorter line's words is already in a line that was kept."""
        return _float("ANSWER_REPEAT_SHARE", 0.7)

    @property
    def ANSWER_MIN_WORDS_TO_COMPARE(self) -> int:
        return max(1, _int("ANSWER_MIN_WORDS_TO_COMPARE", 4))

    @property
    def RELEVANCE_ENTITY_TYPES(self) -> list:
        """Which of the entities the model finds in a question count as names the evidence must not lose (comma-separated)."""
        return [t.strip() for t in _str("RELEVANCE_ENTITY_TYPES", "industry,product,company,technology").split(",") if t.strip()]

    # ── Relevance selection (src/retrieval/relevance.py): which retrieved chunks reach the answer ─────────────────────────────────────
    # Every value below can be set in the environment and is meant to be calibrated, not guessed: scripts/calibrate_relevance.py measures
    # the scores of relevant and irrelevant chunks on the gold set and recommends them for the scorer in use.
    @property
    def RELEVANCE_SELECTION(self) -> bool:
        """Choose evidence by relevance to the question (instead of simply the top N). Used by smart retrieval."""
        return _bool("RELEVANCE_SELECTION", True)

    @property
    def RELEVANCE_SCORER(self) -> str:
        """auto (the scorer that matches RERANKER: vertex / cross, else keyword overlap) | vertex | cross | lexical."""
        return _str("RELEVANCE_SCORER", "auto").lower()

    @property
    def RELEVANCE_CANDIDATES(self) -> int:
        """How many of the best-ranked candidates are scored for relevance (not how many chunks reach the answer)."""
        return max(2, min(200, _int("RELEVANCE_CANDIDATES", 20)))

    # The defaults below were measured with scripts/calibrate_relevance.py on eval/retrieval_gold.json (39 questions, 780 chunks scored by
    # Google's semantic ranker, 2 December 2026): relevant chunks have median 0.95 and 10th percentile 0.50. A minimum of 0.20 alone keeps
    # 95% of them; adding a relative floor of 0.5-0.7 keeps 90-92% of them with 3.8-5.5 chunks per question instead of 20 candidates.
    # They belong to THAT scorer: measure again after changing RELEVANCE_SCORER, RERANK_VERTEX_MODEL or the library.
    @property
    def RELEVANCE_MIN_SCORE(self) -> float:
        """A chunk whose combined relevance (0-1) is below this is not selected, unless a protection below applies."""
        return _float("RELEVANCE_MIN_SCORE", 0.20)

    @property
    def RELEVANCE_RELATIVE_FLOOR(self) -> float:
        """...nor a chunk below this share of the best chunk's relevance (so one strong match is not diluted by weak ones)."""
        return _float("RELEVANCE_RELATIVE_FLOOR", 0.60)

    @property
    def RELEVANCE_MIN_KEEP(self) -> int:
        """At least this many chunks are always returned, so the next step can judge them (the package is then marked insufficient)."""
        return max(0, _int("RELEVANCE_MIN_KEEP", 2))

    @property
    def RELEVANCE_MAX_KEEP(self) -> int:
        """At most this many chunks are returned; 0 = the caller's top_n."""
        return max(0, _int("RELEVANCE_MAX_KEEP", 0))

    @property
    def RELEVANCE_WEIGHT_QUESTION(self) -> float:
        """Weight of relevance to the person's own words in the combined score."""
        return _float("RELEVANCE_WEIGHT_QUESTION", 0.6)

    @property
    def RELEVANCE_WEIGHT_INTENT(self) -> float:
        """Weight of relevance to the understood need in the combined score."""
        return _float("RELEVANCE_WEIGHT_INTENT", 0.4)

    @property
    def RELEVANCE_ENTITY_BONUS(self) -> float:
        """Added to a chunk that names an entity (a product, an industry) the question names. Such a chunk is also never dropped."""
        return _float("RELEVANCE_ENTITY_BONUS", 0.15)

    @property
    def RELEVANCE_CONTEXT_BONUS(self) -> float:
        """Added to a chunk from a document that another selected chunk comes from (its surrounding context)."""
        return _float("RELEVANCE_CONTEXT_BONUS", 0.05)

    @property
    def RELEVANCE_SUPPORT_RANK(self) -> int:
        """A chunk among the best this-many by the first-stage (vector + keyword) ranking is kept if it reaches RELEVANCE_SUPPORT_MIN_SCORE:
        supporting evidence that is worded differently from the question is not discarded for that alone."""
        return max(0, _int("RELEVANCE_SUPPORT_RANK", 3))

    @property
    def RELEVANCE_SUPPORT_MIN_SCORE(self) -> float:
        return _float("RELEVANCE_SUPPORT_MIN_SCORE", 0.12)

    @property
    def RELEVANCE_PART_MIN_SCORE(self) -> float:
        """The best chunk for one part of a multi-part question is kept if it reaches this; a part with none is reported as not covered.
        (0.50 is the 10th percentile of relevant chunks for a whole question; the short phrase for one part has not been measured on its own.)"""
        return _float("RELEVANCE_PART_MIN_SCORE", 0.50)

    @property
    def RELEVANCE_MAX_PARTS(self) -> int:
        return max(1, _int("RELEVANCE_MAX_PARTS", 4))

    @property
    def CONTEXT_MIN_SCORE(self) -> float:
        """The later vector-similarity cut-off of the context step (was an environment constant inside it)."""
        return _float("CONTEXT_MIN_SCORE", 0.30)

    @property
    def CONTEXT_SYNTHESIS_MIN_SCORE(self) -> float:
        return _float("CONTEXT_SYNTHESIS_MIN_SCORE", 0.20)

    @property
    def SEARCH_MIN_SIMILARITY(self) -> float:
        """An extra search phrasing is run only if its embedding is at least this close (cosine) to the person's question or the need read
        from it. Measured with gemini-embedding-001 on real pairs: faithful rewordings 0.62 and above, drifts to another subject 0.56 and
        below. Another embedding model needs this measured again."""
        return _float("SEARCH_MIN_SIMILARITY", 0.60)

    @property
    def NEED_MODEL(self) -> str:
        """The model that reads the need (src/conversation/need_reader.py), on Vertex AI: a small, cheap one."""
        return _str("GEMINI_NEED_MODEL", "gemini-3.1-flash-lite")

    @property
    def VERTEX_LOCATION(self) -> str:
        """Where Vertex AI generation runs. The Gemini 3.x models answer from "global", not from us-central1."""
        return _str("VERTEX_LOCATION", "global")

    # ── retrieval, relevance and context calibration ─────────────────────────────────────────────────────────────
    # These numbers belong to THIS library, embedding model and ranker, and were measured, not guessed: scripts/benchmark_retrieval.py runs the
    # gold sets (eval/retrieval_gold.json, eval/retrieval_multidoc_gold.json) through the real retrieval and context steps for any number of
    # configurations ("--config name:SETTING=value"), reporting recall, evidence spread, what the context step loses, and latency. Measure again
    # after changing the library, the embedding model or the ranker (and rebuild the multi-document set with scripts/build_multidoc_gold.py).
    # (search depth, chunks kept) by retrieval mode: how many candidates each search returns and how many chunks reach the answer. The depth is the
    # pool the ranker and the relevance selection choose FROM; the second number is what the answer is written from and is the figure a deeper pool
    # must not raise. Override one mode with TOP_K_<MODE> / TOP_N_<MODE>.
    _MODE_LIMITS = {
        "FILTERED_LIST": (300, 200),     # a high depth so the scroll catches every document (the scroll ignores top_n)
        "COMPARISON": (50, 20),          # a wider pool across several industries
        "SYNTHESIS": (40, 15),           # moderately wide, for cross-domain candidates
        "SEMANTIC": (30, 10),
        "BROAD_DISCOVERY": (20, 8),
    }

    @property
    def SCOPE_GATE_ADVISORY(self) -> bool:
        """With smart retrieval, the scope check runs on EVERY search, not only on requests to compose a use case. For an ordinary question (a lookup, an
        explanation, a comparison, a synthesis of several documents) its verdict must not decide what is answered: ADJACENT used to send the question into
        the use-case 'ideas' path (a Goal / Capability / Idea layout, up to 10 model calls) and NONE refused it, although half of the question was
        answerable. Advisory: no verdict trims the evidence (relevance selection, a semantic ranker with part and entity coverage, already chose it; trimming
        it again to the documents the check named dropped supporting chunks); NONE refuses only when relevance selection also found nothing usable;
        otherwise the writer answers from what was retrieved and says what the library does not hold. False restores the earlier behaviour."""
        return _pbool("SCOPE_GATE_ADVISORY", True, legacy=False, v2=True)

    @property
    def SCOPE_GATE_EXPLICIT_COMPOSITION(self) -> bool:
        """With SCOPE_GATE_ADVISORY, count only an explicit ask to create / design a use case (or a named target domain) as a request to COMPOSE one. Off (default):
        the earlier rule decides (a SYNTHESIS retrieval mode, a synthesis knowledge type, a target domain, "create a use case"). Measured by the release gate: the
        explicit-only reading answered need statements ("a hotel chain wants AI to set room prices") as plain library lookups instead of labelled ideas, so it is
        not the default. It would also stop "how does the proposed solution work" being read as a composition request; that needs the need reader to say which
        kind of request it is, not a keyword rule either way."""
        return _bool("SCOPE_GATE_EXPLICIT_COMPOSITION", False)

    @property
    def COPY_GUARD_FOR_LISTS(self) -> bool:
        """Whether the copy guard (one rewrite when an answer repeats the source word for word) also runs on a LIST of existing use cases and on ideas built from
        capabilities. Off (default) in the natural style: their lines are the library's own approved wording, names and figures are protected anyway, and the rewrite
        cost a second full generation plus two more verification calls (over the release gate's call and token budget). The legacy style always ran it."""
        if _explicit("COPY_GUARD_FOR_LISTS"):
            return _bool("COPY_GUARD_FOR_LISTS", False)
        return self.ANSWER_STYLE == "legacy"

    @property
    def CLAIM_JUDGE_SCOPE(self) -> str:
        """Which claims the small judge model reads: "uncertain" (default) those the numbers (exact facts, closeness in meaning to the cited text) did not already settle
        as backed; "all" every claim of the answer (the earlier scope: one judge call per batch even for an answer of plain paraphrases, which put list answers over
        the release gate's call and token budget). A claim close to its source cannot be blocked by the judge anyway: two signals must agree."""
        return "all" if _str("CLAIM_JUDGE_SCOPE", "uncertain").strip().lower() == "all" else "uncertain"

    @property
    def COMPOSED_GATE_FOR_LOOKUPS(self) -> bool:
        """Whether an ordinary answer whose claims are weakly backed is refused as a 'composed use case'. That gate was built to stop an invented use case.
        In the natural style every claim is already verified one by one (an unbacked one is dropped, a figure or name the sources lack is blocked), and the
        answer says when it reasons beyond the documents, so refusing the remainder threw away answers that were mostly right (a good answer about the
        Cloud Healthcare API was refused in 1 run of 2). Default: on for the legacy style, off for the natural one."""
        if _explicit("COMPOSED_GATE_FOR_LOOKUPS"):
            return _bool("COMPOSED_GATE_FOR_LOOKUPS", True)
        return self.ANSWER_STYLE == "legacy"

    @property
    def LOOKUP_NOT_FOUND_MESSAGE(self) -> str:
        """Said when an ordinary question finds nothing relevant in the library (the use-case wording of SCOPE_GATE_OUT_OF_SCOPE_MESSAGE does not fit one)."""
        return _str(
            "LOOKUP_NOT_FOUND_MESSAGE",
            "I couldn't find anything in the Econz library that answers this, so I would rather not guess. If it should be covered, "
            "please contact the administrator to have it added or reviewed.",
        )

    def rag_flags(self) -> dict:
        """The effective value of every setting the redesign added (after the profile and any variable set by name): for the logs and the reports."""
        names = ("RAG_PROFILE", "SMART_RETRIEVAL", "ANSWER_STYLE", "ANSWER_DISCOVERY_QUESTION", "ANSWER_INLINE_CITATIONS", "CONTEXT_PACKING", "RELEVANCE_DIVERSITY",
                 "ADAPTIVE_EXPANSION", "CLAIM_VERIFY_MODE", "CLAIM_VERIFY_SEMANTIC", "CLAIM_VERIFY_JUDGE", "EXPANSION_FOR_ADJACENT",
                 "EXPANSION_FOR_DELIVERABLES", "EXPANSION_MAX_ROUNDS", "MODEL_RETRIES", "LIBRARY_SUPPORT_MIN", "LIBRARY_SUPPORT_MIN_NATURAL",
                 "SCOPE_GATE_ADVISORY", "SCOPE_GATE_EXPLICIT_COMPOSITION", "COMPOSED_GATE_FOR_LOOKUPS", "CLAIM_JUDGE_SCOPE", "COPY_GUARD_FOR_LISTS")
        return {name: getattr(self, name) for name in names}

    def mode_limits(self, mode: str, fallback: tuple = (30, 10)) -> tuple:
        """(top_k, top_n) for a retrieval mode, with any TOP_K_<MODE> / TOP_N_<MODE> override."""
        top_k, top_n = self._MODE_LIMITS.get(mode, fallback)
        return max(1, _int(f"TOP_K_{mode}", top_k)), max(1, _int(f"TOP_N_{mode}", top_n))

    @property
    def BM25_K1(self) -> float:
        """BM25 term-frequency saturation of the keyword search."""
        return _float("BM25_K1", 1.4)

    @property
    def BM25_B(self) -> float:
        """BM25 length normalisation of the keyword search."""
        return _float("BM25_B", 0.75)

    @property
    def BM25_WEIGHT_SECTION(self) -> int:
        """How many times a chunk's section name counts in its keyword index (a match in a heading says more than one in the body)."""
        return max(0, _int("BM25_WEIGHT_SECTION", 3))

    @property
    def BM25_WEIGHT_TITLE(self) -> int:
        return max(0, _int("BM25_WEIGHT_TITLE", 2))

    @property
    def BM25_WEIGHT_TAGS(self) -> int:
        return max(0, _int("BM25_WEIGHT_TAGS", 2))

    @property
    def RRF_K(self) -> int:
        """Reciprocal Rank Fusion constant: higher flattens the difference between ranks, lower rewards the top ranks of each search."""
        return max(1, _int("RRF_K", 60))

    @property
    def ADAPTIVE_EXPANSION(self) -> bool:
        """Search again with more queries when what came back is thin (nothing relevant enough, a part of the question uncovered, or the best
        chunk only weakly relevant). A clear question that finds good evidence is searched once. Off by default: on the gold sets it ran a second
        retrieval for 17-25% of the questions (the most latency of any setting) and recovered no supporting chunk, because what the retrieval missed
        was not reachable by more phrasings. It stays for a library whose questions are vaguer than these."""
        return _bool("ADAPTIVE_EXPANSION", False)

    @property
    def ADAPTIVE_EXPAND_BELOW(self) -> float:
        """The first pass is called thin when its best relevance is below this (0 to 1, on the relevance scorer's scale)."""
        return _float("ADAPTIVE_EXPAND_BELOW", 0.5)

    @property
    def ADAPTIVE_MAX_EXTRA_QUERIES(self) -> int:
        return max(1, _int("ADAPTIVE_MAX_EXTRA_QUERIES", 3))

    @property
    def RELEVANCE_DIVERSITY(self) -> float:
        """0 = chunks are ordered by relevance alone. Above 0, a chunk that repeats what an already chosen chunk says (the same document, the
        same section, nearly the same words) loses this share of its relevance, so supporting evidence from other documents is not crowded
        out by several chunks of one. Never changes how many chunks are chosen. Measured on the gold sets (single-document 39, multi-document 36):
        0.3 puts about 0.4-0.5 more documents in front of the writer for the same chunk count, with recall and MRR unchanged (0.865 vs 0.864) and
        no change in latency beyond noise. 0 = relevance order alone."""
        return max(0.0, _pfloat("RELEVANCE_DIVERSITY", 0.3, legacy=0.0))

    @property
    def RELEVANCE_DIVERSITY_SAME_DOCUMENT(self) -> float:
        """How alike two chunks of the same document count as (0 to 1) when judging redundancy; the same section counts as 1."""
        return min(1.0, max(0.0, _float("RELEVANCE_DIVERSITY_SAME_DOCUMENT", 0.5)))

    @property
    def CONTEXT_PACKING(self) -> str:
        """adaptive: the context for deliverables is packed by relevance within the character budget, every relevant document gets a place first, and
        no per-category cap or absolute score cut-off applies. legacy: the earlier per-category caps and score cut-offs. Measured (single-document 39,
        multi-document 36): the legacy step lost 3.8% of the supporting chunks the retrieval had found (recall 0.910 -> 0.872); adaptive loses none
        (0.910), and keeps about 0.8-1.1 more documents per answer at 12-15% more context characters."""
        return _pstr("CONTEXT_PACKING", "adaptive", legacy="legacy").lower()

    @property
    def CONTEXT_PACK_CHARS(self) -> int:
        """Character budget of the packed context (CONTEXT_MAX_CHARS is the older name and still counts)."""
        return max(500, _int("CONTEXT_PACK_CHARS", _int("CONTEXT_MAX_CHARS", 8000)))

    @property
    def CONTEXT_RELATIVE_FLOOR(self) -> float:
        """Adaptive packing drops a chunk only when its vector score is below this share of the best one's (and it was not chosen by relevance
        selection). It replaces the absolute CONTEXT_MIN_SCORE, which has no meaning across queries."""
        return min(1.0, max(0.0, _float("CONTEXT_RELATIVE_FLOOR", 0.6)))

    @property
    def CONTEXT_JACCARD_THRESHOLD(self) -> float:
        """Two chunks of the same document that share this share of their words count as one text in the packed context."""
        return min(1.0, max(0.1, _float("CONTEXT_JACCARD_THRESHOLD", 0.75)))

    @property
    def CONTEXT_MIN_FRAGMENT_CHARS(self) -> int:
        """A relevant document whose chunk does not fit whole in what is left of the budget still gets its opening sentences, if at least this
        many characters are left (0 = never cut a chunk)."""
        return max(0, _int("CONTEXT_MIN_FRAGMENT_CHARS", 400))

    @property
    def CONTEXT_CROSS_DOCUMENT_DEDUPE(self) -> bool:
        """Whether near-identical text in DIFFERENT documents is collapsed. Off: it is corroboration (the same capability in two industries'
        documents) and both are kept; only repeats inside one document are collapsed."""
        return _bool("CONTEXT_CROSS_DOCUMENT_DEDUPE", False)

    # ── scope check and staged evidence expansion (scope_gate.py, capability_ideas.py) ─────────────────────────
    @property
    def SCOPE_GATE_MAX_DOCS(self) -> int:
        """Documents the scope check reads (evidence can be spread over several)."""
        return max(1, _int("SCOPE_GATE_MAX_DOCS", 12))

    @property
    def SCOPE_GATE_CHUNKS_PER_DOC(self) -> int:
        return max(1, _int("SCOPE_GATE_CHUNKS_PER_DOC", 2))

    @property
    def SCOPE_GATE_SNIPPET_CHARS(self) -> int:
        return max(80, _int("SCOPE_GATE_SNIPPET_CHARS", 500))

    @property
    def EXPANSION_MAX_ROUNDS(self) -> int:
        """Rounds of evidence expansion for a request the first retrieval does not directly cover (1 = related capabilities only; 2 adds a
        round that searches for what the first round found missing)."""
        return max(1, _pint("EXPANSION_MAX_ROUNDS", 2, legacy=1))

    @property
    def EXPANSION_MAX_SEARCHES(self) -> int:
        """Most library searches one request may spend on expansion, across all rounds."""
        return max(1, _int("EXPANSION_MAX_SEARCHES", 12))

    @property
    def EXPANSION_PER_QUERY(self) -> int:
        return max(1, _int("EXPANSION_PER_QUERY", 4))

    @property
    def EXPANSION_DEEP_PER_QUERY(self) -> int:
        """Chunks taken per search in the second round (it looks for something specific, so it looks deeper)."""
        return max(1, _int("EXPANSION_DEEP_PER_QUERY", 8))

    @property
    def EXPANSION_MAX_CANDIDATES(self) -> int:
        """Documents the capability judge reads (seeds and both rounds together)."""
        return max(4, _int("EXPANSION_MAX_CANDIDATES", 20))

    @property
    def EXPANSION_FOR_ADJACENT(self) -> bool:
        """Also search for more evidence when the gate found only related documents (they are kept either way)."""
        return _pbool("EXPANSION_FOR_ADJACENT", True, legacy=False)

    @property
    def EXPANSION_FOR_DELIVERABLES(self) -> bool:
        """A deck, email or document on a topic the library covers only through related capabilities is built as a PROPOSAL (marked as one)
        instead of refused. Off: such a request is refused as before."""
        return _pbool("EXPANSION_FOR_DELIVERABLES", True, legacy=False)

    @property
    def CAPABILITY_LINK_MIN_SIMILARITY(self) -> float:
        """Meaning-similarity between the part of the need a capability is said to serve and the need itself, below which the link is not
        believed (it replaces the old rule that the reviewer copy three consecutive words of the need). Measured with gemini-embedding-001 on 3
        needs: parts that serve the need 0.60-0.83; unrelated parts 0.48-0.58, except two that share a word with the need ("staffing of launch
        crews" 0.61, "hospital cafeterias" 0.64). So this rejects what is clearly off the need; a part that is merely adjacent to it is the
        reviewer's relation (side_need) and the check of the capability against its document, not similarity."""
        return _float("CAPABILITY_LINK_MIN_SIMILARITY", 0.58)

    @property
    def CAPABILITY_LINK_MIN_OVERLAP(self) -> float:
        """The same check by wording, used only when meaning cannot be measured (share of the part's words found in the need)."""
        return _float("CAPABILITY_LINK_MIN_OVERLAP", 0.3)

    # ── claim verification (src/generation/claim_verifier.py) ────────────────────
    @property
    def CLAIM_VERIFY_SEMANTIC(self) -> bool:
        """Verify each claim against the text it cites by MEANING (embeddings). Off: the older wording-overlap measure, plus the same checks of
        numbers, names, certifications and contradictions."""
        return _pbool("CLAIM_VERIFY_SEMANTIC", True, legacy=False)

    @property
    def CLAIM_SIM_SUPPORTED(self) -> float:
        """Meaning-similarity (0 to 1) between a claim and the closest passage of what it cites, from which it counts as backed WHEN THE JUDGE IS
        UNAVAILABLE. Measured on real library chunks: faithful paraphrases 0.71-0.90 (median 0.79), same-topic claims the source does not state
        0.60-0.79 (median 0.72), contradictions 0.74-0.97. Similarity alone cannot settle support; the judge does."""
        return _float("CLAIM_SIM_SUPPORTED", 0.78)

    @property
    def CLAIM_SIM_RELATED(self) -> float:
        """Below this the claim is about something else than what it cites: it is blocked (measured: the least similar of the same-topic claims
        was 0.60). Between the two it is partly backed."""
        return _float("CLAIM_SIM_RELATED", 0.55)

    @property
    def CLAIM_CONTRADICTION_OVERLAP(self) -> float:
        """A claim that uses (nearly) the same words as a passage but is its opposite (a negation on one side only) is a contradiction
        from this share of shared words (a paraphrase that negates differently, "operates without manual entry" for "automates entry", shares
        fewer); a looser match is sent to the judge instead."""
        return _float("CLAIM_CONTRADICTION_OVERLAP", 0.75)

    @property
    def CLAIM_FRAGMENT_MIN_WORDS(self) -> int:
        """A claim this long is also checked part by part, each part against ALL the chunks it cites (a claim drawing on two documents)."""
        return _int("CLAIM_FRAGMENT_MIN_WORDS", 14)

    @property
    def CLAIM_WINDOW_MAX_PER_CHUNK(self) -> int:
        return _int("CLAIM_WINDOW_MAX_PER_CHUNK", 40)

    @property
    def CLAIM_WINDOW_MAX_CHARS(self) -> int:
        return _int("CLAIM_WINDOW_MAX_CHARS", 500)

    @property
    def CLAIM_EMBED_BATCH(self) -> int:
        return _int("CLAIM_EMBED_BATCH", 96)

    @property
    def CLAIM_LEXICAL_SUPPORTED(self) -> float:
        """Share of a claim's words found in what it cites, from which it counts as backed when meaning cannot be measured."""
        return _float("CLAIM_LEXICAL_SUPPORTED", 0.4)

    @property
    def CLAIM_VERIFY_JUDGE(self) -> bool:
        """A small model reads every claim that survives the exact checks with its closest passages and says whether they entail it (ONE batched call per answer)."""
        return _pbool("CLAIM_VERIFY_JUDGE", True, legacy=False)

    @property
    def CLAIM_JUDGE_MODEL(self) -> str:
        """Measured on 70 labelled claims from real library chunks: gemini-3.5-flash-lite accepted 26 of 28 faithful paraphrases, all 7 claims drawing
        on two documents, and blocked every unsupported claim and 7 of 14 inferences that add effects the source does not state. gemini-3.1-flash-lite
        accepted every inference; gemini-3.8-flash is stricter but twice as slow and timed out on some calls."""
        return _str("CLAIM_JUDGE_MODEL", "gemini-3.5-flash-lite")

    @property
    def CLAIM_JUDGE_MAX_CLAIMS(self) -> int:
        return _int("CLAIM_JUDGE_MAX_CLAIMS", 24)

    @property
    def CLAIM_JUDGE_MAX_CALLS(self) -> int:
        """Most judge calls for one answer (each takes CLAIM_JUDGE_MAX_CLAIMS claims). Claims beyond that stay unsettled, never passed as backed."""
        return _int("CLAIM_JUDGE_MAX_CALLS", 3)

    @property
    def CLAIM_JUDGE_CHUNK_CHARS(self) -> int:
        """How much of each cited chunk the judge reads."""
        return _int("CLAIM_JUDGE_CHUNK_CHARS", 2500)

    @property
    def LIBRARY_BLOCKED_SHARE_MAX(self) -> float:
        """From this share of an answer's claims blocked, the blocked claims count against its library support (the answer is mostly not from
        the library); below it, only the lines that remain are measured."""
        return _float("LIBRARY_BLOCKED_SHARE_MAX", 0.5)

    @property
    def CLAIM_JUDGE_TIMEOUT_MS(self) -> int:
        return _int("CLAIM_JUDGE_TIMEOUT_MS", 15000)

    @property
    def CLAIM_DOWN_SECONDS(self) -> int:
        """After the embedding service fails, how long the verifier uses the wording measure instead before trying it again."""
        return _int("CLAIM_DOWN_SECONDS", 60)

    @property
    def MODEL_RETRIES(self) -> int:
        """Extra tries for a model call that failed with a timeout, rate limit or server error (not for bad requests or bad output)."""
        return _pint("MODEL_RETRIES", 2, legacy=0)

    @property
    def RETRY_BASE_SECONDS(self) -> float:
        """First wait before a retry; it doubles each time (with jitter), up to RETRY_MAX_SECONDS."""
        return _float("RETRY_BASE_SECONDS", 1.0)

    @property
    def RETRY_MAX_SECONDS(self) -> float:
        return _float("RETRY_MAX_SECONDS", 8.0)

    @property
    def GENERATION_TIMEOUT_MS(self) -> int:
        """Longest one answer-generation attempt may take before it is cancelled and retried."""
        return _int("GENERATION_TIMEOUT_MS", 90000)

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
    def COPY_REWRITE_SUPPORT_TOLERANCE(self) -> float:
        """A rewrite (after the copy guard) is taken only if its claims are backed at least this close to the first answer's (0 to 1)."""
        return _float("COPY_REWRITE_SUPPORT_TOLERANCE", 0.05)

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
    def QUERY_UNDERSTANDING_HISTORY_POOL(self) -> int:
        """How many past turns the understanding step may choose from: it always reads the last few, and also any older turn the new
        message is about (see query_understanding_agent._select_history). The window above is what it would read without that."""
        return max(self.QUERY_UNDERSTANDING_HISTORY_WINDOW, _int("QUERY_UNDERSTANDING_HISTORY_POOL", 12))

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
        """The older name of CONTEXT_PACK_CHARS (it said 5000 here while the optimizer used 8000: the optimizer's value is the one that applied)."""
        return self.CONTEXT_PACK_CHARS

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
