"""
src/retrieval/query_plan.py

From an understood question to the searches that are run.

  - The person's own question is the PRIMARY search and the reference for relevance. It is replaced by the understood standalone
    question only when it cannot be searched alone ("and for banking?", "tell me more about that").
  - Other searches are added only when they are needed: the understanding step says the question describes a need without naming the
    solution or is open to several readings (or is not sure of it), or the question asks for several separate things at once.
  - An added search must keep the question's intent. It may use only the question's own words, the understood need and capabilities,
    and words that exist in the library. A search that brings in an unrelated subject (a made-up assumption) is dropped.
  - Names from the library that the question mentions (a product, an industry) are passed on so the keyword search can weigh them.
  - Searches that were NOT added (the question looked clear) are kept in reserve as `expansions`. They are run only if the first pass comes
    back thin (src/retrieval/adaptive.py), so a clear question is searched once and a hard one is searched wider, on evidence, not on a guess.

Pure functions: no model call, nothing read from the network.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set

# (how many searches, their weights, and what counts as clear are settings: SEARCH_MAX_QUERIES, SEARCH_CONFIDENT_ENOUGH,
#  SEARCH_MAX_ALTERNATIVE_WORDS, SEARCH_PRIMARY_MAX_WORDS, SEARCH_WEIGHT_*; the stop-words and reference words are in language_data.json)
from src.config import cfg
from src.utils import language_data

_WORD = re.compile(r"[a-z0-9][a-z0-9&+'-]*")
_STOP = language_data.words("stopwords_search")

# a message that cannot be searched on its own: it points back ("that", "them") or opens as a follow-up ("and for banking?")
_NEEDS_CONTEXT = re.compile(
    r"(?i:\b(" + "|".join(re.escape(w) for w in language_data.lines("referential_words")) + r")\b)|\b("
    + "|".join(re.escape(w) for w in language_data.lines("referential_words_case_sensitive")) + r")\b"
    r"|^\s*(?:" + "|".join(re.escape(w).replace(r"\ ", r"\s+") for w in language_data.lines("followup_openers")) + r")\b"
)


@dataclass
class SearchQuery:
    text: str
    weight: float
    role: str                       # "original" | "core" | "need" | "alternative" | "capability" | "expansion"


@dataclass
class QueryPlan:
    primary: str
    queries: List[SearchQuery] = field(default_factory=list)
    entities: List[str] = field(default_factory=list)           # library names the question mentions (weighed by the keyword search)
    reasons: List[str] = field(default_factory=list)            # why searches were added or dropped, for the trace
    expansions: List[SearchQuery] = field(default_factory=list)  # searches held in reserve for a thin first pass (run by adaptive retrieval)

    def texts(self) -> List[str]:
        return [q.text for q in self.queries]

    def weights(self) -> List[float]:
        return [q.weight for q in self.queries]

    def trace(self) -> Dict[str, Any]:
        return {"primary": self.primary, "queries": [{"text": q.text, "weight": q.weight, "role": q.role} for q in self.queries],
                "entities": self.entities, "reasons": self.reasons,
                "expansions": [{"text": q.text, "weight": q.weight, "role": q.role} for q in self.expansions]}


def _content_words(text: str) -> Set[str]:
    return {w for w in _WORD.findall((text or "").lower()) if w not in _STOP and len(w) > 1}


def can_be_searched_alone(text: str) -> bool:
    """Whether the message makes sense without the conversation before it."""
    return bool((text or "").strip()) and not _NEEDS_CONTEXT.search(text)


def choose_primary(original: str, standalone: str, self_contained: Optional[bool] = None) -> str:
    """The person's own words when they stand alone; otherwise the understood standalone question.
    `self_contained` is the reading of the message (need_reader); the word check is used only when it was not said."""
    original, standalone = " ".join((original or "").split()), " ".join((standalone or "").split())
    alone = can_be_searched_alone(original) if self_contained is None else bool(self_contained)
    if original and alone and len(original.split()) <= cfg.SEARCH_PRIMARY_MAX_WORDS:
        return original
    return standalone or original


def is_intent_preserving(alternative: str, anchors: Set[str], known_words: Iterable[str] = ()) -> bool:
    """
    A cheap first check that a search stays on the question: it shares a word with the question, the understood need or the
    capabilities, or every word it uses is one the library itself uses. (A rewording that shares no word, such as "customer relationship
    management" for "keep track of who we sell to", is judged by meaning instead: the retrieval compares the searches' embeddings and
    drops one that is not close to the question, see `min_similarity` in retrieve_evidence_multi_query.)
    """
    words = _content_words(alternative)
    if not words or len(alternative.split()) > cfg.SEARCH_MAX_ALTERNATIVE_WORDS:
        return False
    known = {w.lower() for w in known_words}
    return bool(words & anchors) or all(w in known for w in words)


def _vocabulary_words(vocab: Any) -> Set[str]:
    if not vocab:
        return set()
    words = set(getattr(vocab, "known_words", ()) or ())
    for name in getattr(vocab, "terms", {}) or {}:
        words.update(_content_words(name))
    return words


def entities_in_library(texts: Iterable[str], entities: Iterable[Dict[str, str]], vocab: Any) -> List[str]:
    """The library's own names (products, industries) that the question or its understood entities mention."""
    terms = getattr(vocab, "terms", {}) or {}
    found: List[str] = []
    candidates = [str(e.get("text", "")) for e in entities or []] + [t for t in texts if t]
    haystack = " ".join(candidates).lower()
    for key, (name, kind) in terms.items():
        if len(key) >= 4 and re.search(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])", haystack) and name not in found:
            found.append(name)
    return found[:6]


def build_query_plan(original: str, standalone: str, need: Any = None, entities: Optional[List[Dict[str, str]]] = None,
                     confidence: float = 1.0, vocab: Any = None) -> QueryPlan:
    """The searches for one question. `need` is a need_reader.Need (or None), `entities` the understood entities."""
    primary = choose_primary(original, standalone, getattr(need, "self_contained", None))
    plan = QueryPlan(primary=primary, queries=[SearchQuery(primary, cfg.SEARCH_WEIGHT_PRIMARY, "original")])
    if not primary:
        return plan
    seen = {" ".join(primary.lower().split())}

    def add(text: str, weight: float, role: str) -> bool:
        key = " ".join((text or "").lower().split())
        if not key or key in seen or len(plan.queries) >= cfg.SEARCH_MAX_QUERIES:
            return False
        seen.add(key)
        plan.queries.append(SearchQuery(" ".join(text.split()), weight, role))
        return True

    if need is not None:
        capabilities = [c for c in getattr(need, "capabilities", []) if c]
        anchors = _content_words(primary) | _content_words(getattr(need, "need", "")) | {
            w for c in capabilities for w in _content_words(c)}
        anchors |= {w for e in entities or [] for w in _content_words(str(e.get("text", "")))}
        known = _vocabulary_words(vocab)

        # What the question needs is judged from its meaning by the understanding step (not from how its words compare with the need's
        # words: a plain rewording and a vague question can look equally different). Searches are added when that step says the
        # question is vague or open to several readings, or is not sure of it; or when it asks for several separate things.
        # The question without who is asking or their sector (read by the need step): searched at full weight beside the person's own
        # words, so a client's sector named as background does not decide which documents are found.
        core = getattr(need, "core_question", "") or ""
        if core and is_intent_preserving(core, anchors, known):
            add(core, cfg.SEARCH_WEIGHT_PRIMARY, "core")
        vague = bool(getattr(need, "needs_extra_searches", False))
        unsure = confidence < cfg.SEARCH_CONFIDENT_ENOUGH
        several = len(capabilities) >= 2
        if vague or unsure:
            plan.reasons.append("the question describes a need without naming the solution, or is open to several readings"
                                if vague else "the understanding is not certain")
            if add(getattr(need, "need", ""), cfg.SEARCH_WEIGHT_NEED, "need"):
                pass
            for alt in getattr(need, "search_queries", []):
                if not is_intent_preserving(alt, anchors, known):
                    plan.reasons.append(f"dropped a search that leaves the question's subject: {alt!r}")
                    continue
                add(alt, cfg.SEARCH_WEIGHT_ALTERNATIVE, "alternative")
        if several and len(plan.queries) < cfg.SEARCH_MAX_QUERIES:
            plan.reasons.append("the question asks for several things")
            for cap in capabilities:
                if is_intent_preserving(cap, anchors, known):
                    add(cap, cfg.SEARCH_WEIGHT_CAPABILITY, "capability")
        if len(plan.queries) == 1:
            plan.reasons.append("the question is clear: searched as asked")

        # In reserve: every intent-preserving search that was not used above, for a first pass that comes back thin.
        reserve: List[SearchQuery] = []
        in_use = {" ".join(q.text.lower().split()) for q in plan.queries}
        for text, weight, role in ([(getattr(need, "need", ""), cfg.SEARCH_WEIGHT_NEED, "expansion")]
                                   + [(a, cfg.SEARCH_WEIGHT_ALTERNATIVE, "expansion") for a in getattr(need, "search_queries", [])]
                                   + [(c, cfg.SEARCH_WEIGHT_CAPABILITY, "expansion") for c in capabilities]):
            key = " ".join((text or "").lower().split())
            if not key or key in in_use or not is_intent_preserving(text, anchors, known):
                continue
            in_use.add(key)
            reserve.append(SearchQuery(" ".join(text.split()), weight, role))
        plan.expansions = reserve[: cfg.ADAPTIVE_MAX_EXTRA_QUERIES]

    plan.entities = entities_in_library([primary] + [q.text for q in plan.queries[1:]], entities or [], vocab)
    return plan


def configure_plan(retrieval_plan: Any, search: QueryPlan, need: Any, entities: Optional[List[Dict[str, str]]] = None) -> None:
    """
    Put a query plan onto the retrieval plan the retrieval reads: the searches and their weights, the drift check, the entity terms, near-duplicate
    folding, what every candidate is judged against (the person's own question, the understood need, the separate parts, the named entities), and
    the searches held in reserve. The conversation and the benchmark both call this, so the benchmark measures the path production takes.
    """
    if retrieval_plan is None:
        return
    retrieval_plan.search_queries = search.texts()
    retrieval_plan.query_weights = search.weights()               # (read by the retrieval: weighted rank fusion across the searches)
    retrieval_plan.query_roles = [q.role for q in search.queries]
    retrieval_plan.min_similarity = cfg.SEARCH_MIN_SIMILARITY     # a search too far from the question, by meaning, is not run
    retrieval_plan.entity_terms = search.entities                 # library names the question mentions: weighed by the keyword search
    retrieval_plan.near_dedupe = True                             # the same text found twice is shown once, naming where else it was
    retrieval_plan.expansion_queries = [q.text for q in search.expansions]
    retrieval_plan.expansion_weights = [q.weight for q in search.expansions]
    capabilities = list(getattr(need, "capabilities", []) or [])
    retrieval_plan.relevance = {
        "question": search.primary,
        "intent": getattr(need, "need", ""),
        "parts": capabilities if len(capabilities) >= 2 else [],
        "entities": [e.get("text", "") for e in (entities or []) if e.get("type") in cfg.RELEVANCE_ENTITY_TYPES],
    }
