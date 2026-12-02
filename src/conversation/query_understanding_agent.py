"""
src/conversation/query_understanding_agent.py

Google ADK-powered Query Understanding Agent  (v2 - Fuzzy NLP Edition)
=======================================================================
Full intelligence layer:
  1. Fuzzy NLP pre-processing: typo correction, acronym expansion, synonym normalization
  2. Multi-signal CHAT detection with hard RAG veto
  3. Fast deterministic path (0ms) for ~70 percent of queries
  4. ADK/Gemini agent for complex/ambiguous queries
  5. Returns rich QueryUnderstandingResult
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class QueryCategory(str, Enum):
    CHAT                 = "CHAT"
    RAG_QUERY            = "RAG_QUERY"
    DELIVERABLE          = "DELIVERABLE"
    DELIVERABLE_FOLLOWUP = "DELIVERABLE_FOLLOWUP"
    CLARIFICATION        = "CLARIFICATION"


@dataclass
class QueryUnderstandingResult:
    category: QueryCategory
    standalone_query: str
    deliverable_type: str
    deliverable_types: List[str]
    chat_response: str
    active_industries: List[str]
    resolved_reference: str
    confidence: float
    source: str
    rationale: str
    continues_list: bool = False     # the user asks for the next part of a list that was shown in pieces
    # What was understood, in layers. Every field below has a default and comes last, so every existing constructor still works.
    original_query: str = ""         # exactly what the person typed
    corrected_query: str = ""        # the original with only the safe spelling corrections made (see query_vocab.py)
    normalized_query: str = ""       # the corrected query in the form the keyword rules read (acronyms and phrases made plain)
    # (the final standalone retrieval query is `standalone_query`)
    intent: str = ""                 # find_solution | explain | list | compare | how_to | price | deliverable | chat | other
    entities: List[Dict[str, str]] = field(default_factory=list)       # [{"text": ..., "type": industry|product|capability|technology|company|other}]
    subject: str = ""                # what the question is mainly about
    answer_type: str = ""            # single_solution | list | comparison | explanation | steps | yes_no | document
    corrections: List[Dict[str, Any]] = field(default_factory=list)    # spelling changes and doubts: [{original, suggestion, score, applied}]
    need: Any = None                 # the need_reader.Need read in the same call (smart retrieval), or None


# ---------------------------------------------------------------------------
# FUZZY NLP LAYER
# ---------------------------------------------------------------------------

# The plain-language data (acronyms, everyday typos, phrase equivalents, domain signal words, reference words) lives in
# src/conversation/language_data.json and is read here: change the file, not the code. Names of industries and products are NOT in it;
# they come from the library (query_vocab.py).
from src.utils import language_data as _language

# Short forms that are also ordinary text ("k" a thousand, "pos" a position, "uc" a university). They are expanded only when the whole
# message is that word, or when the person wrote it in capitals as an acronym.
_AMBIGUOUS_SHORT_FORMS = _language.words("ambiguous_short_forms")
_ACRONYM_MAP: Dict[str, str] = _language.mapping("acronyms")
# Everyday words only, for the keyword-rule path that runs when no model is available. Misspelt industry and product names are NOT
# listed: they are matched against the library's own vocabulary (query_vocab.py), so a new industry needs no code change.
_TYPO_CORRECTIONS: Dict[str, str] = _language.mapping("typos_everyday")
_SYNONYM_MAP: Dict[str, str] = _language.mapping("synonym_phrases")


def _spelling_checked(raw: str):
    """(the text with only the safe spelling corrections made, every correction and doubt found). Names come from the library's own
    vocabulary (query_vocab.py); a failure to read it means no correction, never a wrong one."""
    text = unicodedata.normalize("NFKC", (raw or "").strip())
    try:
        from src.conversation import query_vocab
        return query_vocab.correct(text)
    except Exception as exc:
        print(f"[query_understanding_agent] spelling check skipped ({type(exc).__name__}: {exc})")
        return text, []


def _normalize_text(raw: str) -> str:
    """
    The form the keyword rules read: names spelt as the library spells them, acronyms and a few phrases made plain.
    Only whole words and phrases are ever replaced (never part of a longer word), and an ambiguous short form ("pos", "pd", "k") is
    expanded only when it is the whole message or was written in capitals.
    """
    text, _ = _spelling_checked(raw)
    acronyms, typos, synonyms = _language.mapping("acronyms"), _language.mapping("typos_everyday"), _language.mapping("synonym_phrases")
    ambiguous = _language.words("ambiguous_short_forms")
    words = text.split()
    only_word = len(words) == 1
    corrected = []
    for word in words:
        clean_word = re.sub(r"[^\w/]", "", word.lower())
        written_as_acronym = len(clean_word) >= 2 and re.sub(r"[^\w/]", "", word).isupper()
        if clean_word in typos:
            corrected.append(typos[clean_word])
        elif clean_word in acronyms and (clean_word not in ambiguous or only_word or written_as_acronym):
            corrected.append(acronyms[clean_word])
        else:
            corrected.append(word.lower())
    text = " ".join(corrected)
    for phrase in sorted(synonyms, key=len, reverse=True):
        text = re.sub(rf"(?<![\w-]){re.escape(phrase)}(?![\w-])", synonyms[phrase], text)
    return text.strip()


# Strong RAG signal keywords - if present, it is NOT a CHAT query
_RAG_SIGNAL_WORDS: List[str] = _language.lines("rag_signal_words")


# Action words take verb endings ("create" also matches "creating"); every other signal takes only a plural ("case" matches "cases"),
# so "meet" is not found in "meeting" nor "drive" in "driving".
_VERB_SIGNALS = _language.words("verb_signals")


def _signal_pattern(signal: str, verbs=None) -> str:
    """The signal as a whole word or phrase, with only the endings that keep its meaning."""
    if signal in (verbs if verbs is not None else _VERB_SIGNALS):
        if signal.endswith("e"):
            return re.escape(signal[:-1]) + r"(?:e|es|ed|d|ing)"
        return re.escape(signal) + r"(?:s|es|ed|ing)?"
    if signal.endswith("y"):
        return re.escape(signal[:-1]) + r"(?:y|ies)"
    return re.escape(signal) + r"(?:s|es)?"


_signal_cache: dict = {}


def _signal_regex():
    """The domain-word pattern, rebuilt when the language data file changes."""
    stamp = _language.version()
    if _signal_cache.get("stamp") != stamp:
        words = _language.lines("rag_signal_words")
        verbs = _language.words("verb_signals")
        _signal_cache.update(stamp=stamp, regex=re.compile(
            r"(?<![a-z0-9])(?:" + "|".join(_signal_pattern(s, verbs) for s in sorted(words, key=len, reverse=True)) + r")(?![a-z0-9])"))
    return _signal_cache["regex"]


def _has_strong_rag_signal(text: str) -> bool:
    """
    Whether the text contains a domain word: one from the language data, or (dynamically) the name of an industry or product the library
    holds. Whole words only: "meet" is not found in "meeting", "plant" not in "implant".
    """
    low = text.lower()
    if _signal_regex().search(low):
        return True
    try:
        from src.conversation import query_vocab
        return query_vocab.mentions_a_library_name(low)
    except Exception:                       # the library vocabulary is a bonus: without it only the language data counts
        return False


_CHAT_PATTERNS: List[re.Pattern] = [
    re.compile(r"^(hi+|hey+|hello+|howdy|heya|yo+|sup|hiya|greetings|salut|namaste)\b", re.I),
    re.compile(r"\bgood\s*(morning|afternoon|evening|night|day)\b", re.I),
    re.compile(r"^(thanks?|thank\s*you|ty|thnks?|thnaks?|many\s+thanks|much\s+appreciated|cheers|thx+)\b", re.I),
    re.compile(
        r"^(ok(ay)?|k+|kk|got\s*(it|that)|noted|understood|roger|sure|sounds?\s+good|"
        r"cool+|nice+|great+|perfect+|awesome+|brilliant|wonderful|excellent|"
        r"fantastic|amazing|superb|makes?\s+sense|that\s+(makes|helped)|"
        r"good\s+to\s+know|fair\s+enough|fair\s+point|i\s+see)\b",
        re.I,
    ),
    re.compile(
        r"\b(what\s+can\s+you\s+do|what\s+are\s+you|who\s+are\s+you|"
        r"what\s+is\s+this|how\s+does\s+this\s+work|"
        r"what\s+can\s+you\s+help\s+(me\s+)?with|"
        r"what\s+do\s+you\s+do|"
        r"are\s+you\s+there|you\s+there|"
        r"how\s+can\s+you\s+help(\s+me)?|can\s+you\s+help(\s+me)?|"
        r"and\s+how\s+can\s+you\s+help(\s+me)?|"
        r"tell\s+me\s+(more\s+)?about\s+yourself)\b",
        re.I,
    ),
    re.compile(
        r"^(that\s+(was|is)\s+(very\s+)?(helpful|great|good|awesome|useful|clear|"
        r"interesting|insightful|excellent|amazing|fantastic|brilliant|perfect)|"
        r"very\s+(helpful|useful|clear|good|great)|"
        r"this\s+(is|was)\s+(very\s+)?(helpful|useful|clear)|"
        r"i\s+(appreciate|loved?|liked?)\s+(it|that|this)|"
        r"well\s+done|nice\s+work|good\s+job|great\s+job)\b",
        re.I,
    ),
    re.compile(
        r"^(bye+|goodbye+|see\s+you|take\s+care|later+|ttyl|cya|"
        r"have\s+a\s+(good|great|nice)\s+(day|one)|"
        r"talk\s+(to\s+you\s+)?later|catch\s+you\s+later)\b",
        re.I,
    ),
]


def _is_chat_signal(raw_query: str, normalized: str) -> bool:
    # Veto order: normalized first (post-synonym-expansion), then raw.
    # Rationale: "what are your capabilities" normalizes to "what can you do"
    # which has no RAG signal — raw veto would wrongly block it.
    if _has_strong_rag_signal(normalized):
        return False
    # Secondary veto on raw only when normalized is clean
    # (prevents cases where normalization missed a domain keyword)
    if _has_strong_rag_signal(raw_query.lower()) and not any(
        p.search(raw_query.strip()) or p.search(normalized.strip())
        for p in _CHAT_PATTERNS
    ):
        return False
    # Deliverable veto: short queries containing action+format keywords are
    # deliverable requests, not chat (e.g. "make a deck", "build a ppt")
    _DELIVERABLE_VETO_RE = re.compile(
        r"\b(generate|create|make|build|draft|prepare|write)\b.*"
        r"\b(deck|presentation|ppt|pptx|slide|email|pitch|document|report|one.pager)\b",
        re.I,
    )
    if _DELIVERABLE_VETO_RE.search(raw_query) or _DELIVERABLE_VETO_RE.search(normalized):
        return False
    # Conversational-intent veto: "make this client-ready", "turn this into a deck",
    # "prepare something for the client meeting" etc. must never be CHAT.
    # This inline pattern is intentionally minimal (the full _CONVERSATIONAL_INTENT_RE
    # is defined later in the file and cannot be referenced here).
    _CONV_INTENT_VETO_RE = re.compile(
        r"\b("
        r"client[- ]ready|presentation[- ]ready|customer[- ]facing|shareable"
        r"|(turn|convert)\s+(this|that|it)\s+into"
        r"|(make|get)\s+(this|that|it)\s+(ready|client|customer)"
        r"|(prepare|create|make|put\s+together)\s+(something|material|content|deck|document|asset)\s+(for\s+)?(the\s+)?(client|customer|prospect|meeting)"
        r"|(something|material)\s+(i\s+can\s+(present|share|send))"
        r"|sales\s+(material|collateral|kit|asset)"
        r")\b",
        re.I,
    )
    if _CONV_INTENT_VETO_RE.search(raw_query) or _CONV_INTENT_VETO_RE.search(normalized):
        return False
    for pattern in _CHAT_PATTERNS:
        if pattern.search(raw_query.strip()) or pattern.search(normalized.strip()):
            return True
    return False


_PURE_DELIVERABLE_RE = re.compile(
    r"^(now\s+)?(generate|create|make|build|draft|prepare|write|give\s+me)\s+"
    r"(a\s+|an\s+|the\s+|me\s+a\s+|me\s+an\s+)?"
    r"(ppt|pptx|presentation|deck|slide\s*deck|powerpoint|slides|"
    r"email|mail\b|outreach|cold\s*email|"
    r"document|doc|report|one\s*pager|one-pager|"
    r"pitch|call\s*pitch|call\s*script|talk\s*track|pitch\s*deck|"
    r"one[- ]slide|summary\s*slide|executive\s*summary)"
    r"(\s+(presentation|deck|slides?|summary))?"
    r"(\s+(on|for|about|from|based\s+on|of))?\s*(this|it|that|them)?(\s+to\s+\w+\s+(it|them|us|me|them))?",
    re.I,
)

# Matches any query containing a deliverable format keyword (used for topic extraction)
_DELIVERABLE_WITH_TOPIC_RE = re.compile(
    r"\b(ppt|pptx|presentation|deck|slide|email|mail\b|document|doc|report|pitch|call\s*pitch|"
    r"executive\s*summary|one\s*pager|cold\s*email|outreach)\b",
    re.I,
)

# Matches the ACTION verb anywhere in the query (not just at start)
# Catches: "can u generate a call pitch", "could you draft an email", "i want a pitch"
_FLEXIBLE_DELIVERABLE_RE = re.compile(
    r"\b(generate|create|make|build|draft|prepare|write|give\s+me|i\s+want|i\s+need|can\s+(?:you|u)|could\s+you)\b"
    r".*?"
    r"\b(ppt|pptx|presentation|deck|slides?|email|mail\b|pitch|call\s*pitch|call\s*script|"
    r"document|doc|report|one[- ]pager|one[- ]slide|executive\s*summary|outreach)\b",
    re.I | re.DOTALL,
)

_DELIVERABLE_TYPE_MAP = {
    r"\b(ppt|pptx|presentation|deck|slide\s*deck|powerpoint|multi[- ]slide|\d+\s*slides?)\b": "PRESENTATION",
    r"\b(one[- ]pager|1[- ]pager|exec[- ]brief|executive[- ]brief|single[- ]page|one[- ]slide|summary[- ]slide)\b": "ONE_PAGER",
    r"\b(email|mail\b|outreach|cold\s*email|follow[- ]?up\s*email|intro\s*email|send|customer\s+message)\b": "EMAIL",
    r"\b(pitch|call\s*pitch|call\s*script|talk\s*track|sales\s*pitch|pitch\s*deck)\b": "PITCH",
    r"\b(document|doc\b|report|white\s*paper|brief\s+doc|solution\s+brief|proposal)\b": "DOCUMENT",
}

# Conversational intent patterns that imply a deliverable without naming a format.
# These only fire when prior_standalone is available (i.e. there's context to reference).
# HIGH CONFIDENCE patterns (own format can be inferred from verb):
_CONVERSATIONAL_INTENT_RE = re.compile(
    r"\b("
    # Present/share with client
    r"(turn|convert)\s+(this|that|it|them|the\s+(above|previous))\s+into\s+(something|a\s+(deck|presentation|ppt|doc|document|brief|email|pitch|report))"
    r"|(make|create|prepare|get)\s+(this|that|it|them)\s+(client[- ]ready|presentation[- ]ready|customer[- ]facing|shareable|ready\s+to\s+(present|send|share))"
    r"|(something|material[s]?)\s+(i\s+can\s+(present|share|send)|to\s+(present|share|send)\s+(to|with))"
    r"|(prepare|create|make|put\s+together)\s+(something|material[s]?|content|document[s]?|asset[s]?|deck)\s+(for\s+)?(the\s+)?(client|customer|prospect|meeting|presentation)"
    r"|(i\s+need\s+(to|something)\s+(present|share|send))"
    r"|(create|prepare|make|build|draft|generate)\s+(sales?\s+)?(material[s]?|collateral|asset[s]?|content|kit)"
    r"|(for\s+the\s+(client|customer|prospect|meeting)\s+(meeting|session|call))"
    r")\b",
    re.I | re.DOTALL,
)


# "pitch" used as a VERB ("where I can pitch it", "to pitch", "we pitch") describes what the user will do
# with the answer; it is not a request for a sales pitch. Only a pitch used as a thing ("a pitch", "the
# sales pitch", "pitch deck", "give me a pitch") names a deliverable.
_PITCH_VERB_RE = re.compile(
    r"\b(can|could|would|will|should|shall|may|might|to|i|we|they|and|then|gonna|going\s+to|want\s+to|"
    r"need\s+to|plan\s+to|able\s+to)\s+pitch(ing|ed)?\b(?!\s+(?:deck|script|call|narrative)\b)",
    re.I,
)


def _pitch_verb_to_plain(text: str) -> str:
    """"...where I can pitch it to a bank" -> "...where I can sell it to a bank" (meaning kept, keyword gone)."""
    def swap(m: "re.Match[str]") -> str:
        suffix = (m.group(2) or "").lower()
        return f"{m.group(1)} " + {"ing": "selling", "ed": "sold"}.get(suffix, "sell")
    return _PITCH_VERB_RE.sub(swap, text or "")


def _pitch_deck_as_pitch(text: str) -> str:
    """
    Rewrite every deliverable word to its canonical form ("slides", "ppt" -> "presentation"; "keynote" -> "one-pager", a short summary;
    "pitch deck" -> "sales pitch"; typos such as "presenation" are corrected). The vocabulary lives in
    deliverable_vocabulary.json, so routing never depends on which synonym the user happened to type.
    """
    from src.conversation.deliverable_vocabulary import canonicalize
    return canonicalize(text or "")


def _detect_deliverable_type(text: str) -> str:
    """Detect the first (primary) deliverable type."""
    text = _pitch_deck_as_pitch(text)
    t = text.lower()
    # ONE_PAGER: check before PRESENTATION and DOCUMENT to avoid misclassification
    if re.search(r"\b(one[- ]pager|1[- ]pager|exec[- ]brief|executive[- ]brief|single[- ]page|one[- ]slide|summary[- ]slide)\b", t, re.I):
        return "ONE_PAGER"
    for pattern, dtype in _DELIVERABLE_TYPE_MAP.items():
        if re.search(pattern, t, re.I):
            return dtype
    return ""


def _detect_all_deliverable_types(text: str) -> List[str]:
    """
    Detect ALL deliverable types mentioned in a query.
    Used for multi-deliverable requests like "create a presentation and document".
    Returns an ordered, deduplicated list (primary type first).
    """
    t = _pitch_deck_as_pitch(text).lower()
    found: List[str] = []
    # ONE_PAGER first (before PRESENTATION to avoid misclassification)
    if re.search(r"\b(one[- ]pager|1[- ]pager|exec[- ]brief|executive[- ]brief|single[- ]page|one[- ]slide|summary[- ]slide)\b", t, re.I):
        found.append("ONE_PAGER")
    for pattern, dtype in _DELIVERABLE_TYPE_MAP.items():
        if re.search(pattern, t, re.I) and dtype not in found:
            found.append(dtype)
    return found


def _extract_topic_from_deliverable_query(text: str) -> str:
    """Cleanly extract the core topic from a deliverable request."""
    t = text.strip()
    # Remove leading deliverable actions
    t = re.sub(
        r"^(now\s+)?(can\s+(you|u)\s+|could\s+you\s+|please\s+)?(generate|create|make|build|draft|prepare|write|give\s+me|i\s+want|i\s+need)\s+"
        r"(a\s+|an\s+|the\s+|me\s+a\s+|me\s+an\s+)?"
        r"(ppt|pptx|presentation|deck|slide\s*deck|slides?|email|mail\b|document|doc\b|report|pitch|call\s*pitch|call\s*script|one[- ]pager|executive\s*summary|outreach)\s*"
        r"(presentation|deck|slides?|summary|brief|doc)?\s*"
        r"(on|for|about|from|based\s+on|of)?\s*",
        "", t, flags=re.I
    )
    # Remove trailing deliverable actions
    t = re.sub(
        r"\s*(please\s+)?(generate|create|make|build|draft|prepare|write|give\s+me)\s+"
        r"(a\s+|an\s+|the\s+|me\s+a\s+|me\s+an\s+)?"
        r"(ppt|pptx|presentation|deck|slide\s*deck|slides?|email|mail\b|document|doc\b|report|pitch|call\s*pitch|call\s*script|one[- ]pager|executive\s*summary|outreach)\s*"
        r"(presentation|deck|slides?|summary|brief|doc)?\s*"
        r"(on|for|about|from|based\s+on|of)?\s*(this|it|that|these|them|the\s+above|the\s+previous)?\s*(use\s*cases?|topic|case)?\s*$",
        "", t, flags=re.I
    )
    # Remove trailing references like "on this use case", "for this topic", "on this"
    t = re.sub(r"\s*(on|for|about|based\s+on)\s+(this|it|that|these|them|the\s+above)?\s*(use\s*cases?|topic|case)?\s*$", "", t, flags=re.I)
    t = t.strip(" ,.-?:;")
    return t


# Questions ABOUT Econz (what it is / does / offers). These must be answered from the knowledge
# base, never from small talk: a chat reply would be generic text with no evidence behind it.
# Assistant-meta questions ("what can you do", "how can you help me") stay conversational.
_COMPANY_INFO_RE = re.compile(
    r"\b(what|who)\s+(is|are|does|do)\s+(econz|econz\s+intelligence|the\s+company)\b"
    r"|\b(tell|explain|describe|walk)\s+(me\s+)?(more\s+)?about\s+(econz|the\s+company)\b"
    r"|\beconz'?s?\s+(capabilit\w+|offerings?|services?|solutions?|portfolio|expertise|strengths?)\b"
    r"|\b(explore|know|learn|understand|see|list|show)\s+(about\s+|more\s+about\s+)?(our|your|the)\s+(capabilit\w+|offerings?|services|solutions|portfolio)\b"
    r"|\bwhat\s+(are|is)\s+(your|our|the)\s+(capabilit\w+|offerings?|services|solutions|portfolio)\b"
    r"|\bwhat\s+(do|does)\s+(you|we|econz)\s+(offer|provide|support)\b"
    r"|\bwhat\s+(services|solutions|capabilit\w+)\s+(do|does)\s+(you|econz)\s+(offer|provide|have)\b",
    re.I,
)


# Words that point back to an earlier turn. Matched case-sensitively for "it" so the acronym "IT"
# (IT services) does not count as a pronoun.
def _word_alternatives(names) -> str:
    return "|".join(re.escape(n).replace(r"\ ", r"\s+") for n in names)


_REFERENTIAL_RE = re.compile(
    r"(?i:\b(" + _word_alternatives(_language.lines("referential_words")) + r")\b)|\b("
    + _word_alternatives(_language.lines("referential_words_case_sensitive")) + r")\b"
)
_FOLLOWUP_OPENER_RE = re.compile(r"^\s*(" + _word_alternatives(_language.lines("followup_openers")) + r")\b", re.I)


_ORDINAL_OR_NEGATION_RE = re.compile(
    r"\b(the\s+)?(first|second|third|fourth|fifth|last|previous|next)\s+(one|use\s*case|point|item|option|idea)\b"
    r"|\b(not\s+interested|instead|rather\s+than|except|but\s+not|other\s+than|forget\s+(about\s+)?)\b",
    re.I,
)


def _is_self_contained_knowledge_question(raw_query: str, normalized: str) -> bool:
    words = raw_query.split()
    if len(words) < 3:
        return False
    if _REFERENTIAL_RE.search(raw_query) or _FOLLOWUP_OPENER_RE.search(raw_query):
        return False
    if _ORDINAL_OR_NEGATION_RE.search(raw_query):
        return False   # "the second one", "not X, show Y": needs the conversation / careful reading
    if _COMPANY_INFO_RE.search(raw_query) or _COMPANY_INFO_RE.search(normalized):
        return False   # questions about Econz itself have their own, more specific rule
    if not _has_strong_rag_signal(normalized):
        return False
    return _names_specific_subject(raw_query)


# Words that make a question LOOK like a knowledge lookup without saying what it is about
# ("explain the use cases in brief"). Without another subject the topic can only come from the
# conversation, so the question must not take the self-contained shortcut.
_GENERIC_WORDS = {
    "use", "case", "cases", "usecase", "usecases", "capability", "capabilities", "solution", "solutions",
    "list", "show", "give", "tell", "explain", "describe", "brief", "briefly", "short", "detail", "details",
    "detailed", "summary", "summarize", "summarise", "example", "examples", "different", "various", "some",
    "main", "key", "more", "about", "what", "which", "that", "this", "with", "from", "your", "their", "have",
    "does", "offer", "offers", "provide", "provides", "available", "possible", "can", "could", "would",
    "please", "the", "and", "for", "are", "any", "all", "me", "you", "how", "its", "services", "service",
}


def _names_specific_subject(raw_query: str) -> bool:
    from src.retrieval.query_director import extract_all_target_industries

    try:
        if extract_all_target_industries(raw_query):
            return True
    except Exception:
        pass
    words = re.findall(r"[a-z][a-z0-9&+-]{2,}", raw_query.lower())
    return any(w not in _GENERIC_WORDS for w in words)


_CONTACT_INFO_RE = re.compile(
    r"\b(contact\s+(email|e-mail|details|info|information|number|us|person)|email\s+(address|id)|e-?mail\s+(address|id)|"
    r"phone(\s+number)?|how\s+(can|do|to)\s+(i|we|one)?\s*(contact|reach|get\s+in\s+touch)|who\s+(do|can)\s+(i|we)\s+(contact|call|reach))\b",
    re.I,
)
_DRAFT_VERB_RE = re.compile(r"\b(draft|write|compose|create|generate|prepare|make|send)\b", re.I)


def _fast_path(raw_query: str, normalized: str, prior_standalone: str) -> Optional[QueryUnderstandingResult]:
    from src.retrieval.query_director import extract_all_target_industries

    q = raw_query.strip()
    n = normalized.strip()

    if _is_chat_signal(q, n):
        return QueryUnderstandingResult(
            category=QueryCategory.CHAT,
            standalone_query="",
            deliverable_type="",
            deliverable_types=[],
            chat_response="",
            active_industries=[],
            resolved_reference="",
            confidence=0.98,
            source="fast_path",
            rationale="Conversational signal detected (greeting/thanks/acknowledgement/meta).",
        )

    # ── Asking FOR contact details ("what is Econz's contact email / phone"): a knowledge question.
    # The word "email" here names a piece of information, not a request to draft an email.
    if _CONTACT_INFO_RE.search(q) and not _DRAFT_VERB_RE.search(q):
        return QueryUnderstandingResult(
            category=QueryCategory.RAG_QUERY,
            standalone_query="Econz contact details: email, phone and how to schedule a pilot workshop",
            deliverable_type="",
            deliverable_types=[],
            chat_response="",
            active_industries=[],
            resolved_reference="",
            confidence=0.93,
            source="fast_path_contact",
            rationale="Request for contact information, not a deliverable.",
        )

    # ── Conversational client-ready / present / share intent ─────────────────
    # Catches: "turn this into a presentation", "make this client-ready",
    # "prepare something for the client meeting", "create sales material for this"
    # Only fires when prior topic is available to inherit.
    if _CONVERSATIONAL_INTENT_RE.search(q) or _CONVERSATIONAL_INTENT_RE.search(n):
        # Try to extract an explicit format from the query (e.g. "turn this into a deck")
        all_types = _detect_all_deliverable_types(q) or _detect_all_deliverable_types(n)
        primary = all_types[0] if all_types else ""

        if prior_standalone:
            industries = extract_all_target_industries(prior_standalone)
            return QueryUnderstandingResult(
                category=QueryCategory.DELIVERABLE_FOLLOWUP,
                standalone_query=prior_standalone,
                deliverable_type=primary,
                deliverable_types=all_types,
                chat_response="",
                active_industries=industries,
                resolved_reference=prior_standalone,
                confidence=0.91,
                source="fast_path_conversational",
                rationale=(
                    f"Conversational client-ready intent detected. "
                    f"types={all_types or 'ambiguous'} topic='{prior_standalone[:60]}'"
                ),
            )
        else:
            # No prior context to inherit — ask for clarification
            return QueryUnderstandingResult(
                category=QueryCategory.CLARIFICATION,
                standalone_query="",
                deliverable_type="",
                deliverable_types=[],
                chat_response="",
                active_industries=[],
                resolved_reference="",
                confidence=0.5,
                source="fast_path_conversational",
                rationale="Conversational deliverable intent but no prior topic to reference.",
            )

    # ── Pure deliverable follow-up or root request ("create a document", "generate a ppt on this") ──
    if _PURE_DELIVERABLE_RE.match(n):
        all_types = _detect_all_deliverable_types(n)
        primary = all_types[0] if all_types else _detect_deliverable_type(n)
        target_topic = prior_standalone if prior_standalone else "Econz Google Cloud AI, GenAI & Enterprise Cloud Solutions Overview"
        industries = extract_all_target_industries(target_topic)
        return QueryUnderstandingResult(
            category=QueryCategory.DELIVERABLE_FOLLOWUP if prior_standalone else QueryCategory.DELIVERABLE,
            standalone_query=target_topic,
            deliverable_type=primary,
            deliverable_types=all_types or ([primary] if primary else []),
            chat_response="",
            active_industries=industries,
            resolved_reference=target_topic,
            confidence=0.97,
            source="fast_path",
            rationale=f"Pure deliverable request with topic: '{target_topic[:60]}'",
        )

    # ── Flexible deliverable match (natural language, 'can u generate...', 'i want a pitch') ──
    if _FLEXIBLE_DELIVERABLE_RE.search(q) or _FLEXIBLE_DELIVERABLE_RE.search(n):
        all_types = _detect_all_deliverable_types(q) or _detect_all_deliverable_types(n)
        primary = all_types[0] if all_types else ""
        topic = _extract_topic_from_deliverable_query(q)
        if not topic or topic.lower() in ("this", "that", "it", "them", "these", "the above"):
            topic = ""

        # Use prior context as topic if none extracted (e.g. pure follow-up like "can u generate a pitch")
        if not topic and prior_standalone:
            standalone = prior_standalone
            cat = QueryCategory.DELIVERABLE_FOLLOWUP
        else:
            standalone = topic or (prior_standalone if prior_standalone else "Econz Google Cloud AI, GenAI & Enterprise Cloud Solutions Overview")
            cat = QueryCategory.DELIVERABLE

        industries = extract_all_target_industries(standalone)

        return QueryUnderstandingResult(
            category=cat,
            standalone_query=standalone,
            deliverable_type=primary,
            deliverable_types=all_types,
            chat_response="",
            active_industries=industries,
            resolved_reference=prior_standalone if cat == QueryCategory.DELIVERABLE_FOLLOWUP else "",
            confidence=0.93,
            source="fast_path_flexible",
            rationale=f"Natural-language deliverable request. types={all_types} topic='{standalone[:60]}'",
        )

    if _DELIVERABLE_WITH_TOPIC_RE.search(n) and not _PURE_DELIVERABLE_RE.match(n):
        all_types = _detect_all_deliverable_types(n)
        primary = all_types[0] if all_types else _detect_deliverable_type(n)
        topic = _extract_topic_from_deliverable_query(q)
        if topic:
            industries = extract_all_target_industries(topic)
            return QueryUnderstandingResult(
                category=QueryCategory.DELIVERABLE,
                standalone_query=topic or q,
                deliverable_type=primary,
                deliverable_types=all_types or ([primary] if primary else []),
                chat_response="",
                active_industries=industries,
                resolved_reference="",
                confidence=0.92,
                source="fast_path",
                rationale=f"Inline deliverable request. types={all_types} topic='{topic}'",
            )

    # ── Self-contained knowledge question -> RAG without a model call ────────────
    # "what is predictive maintenance", "how does Vertex AI help in healthcare", "use cases for
    # retail": a clear domain/intent keyword and nothing that points back to an earlier turn.
    # Follow-ups ("and for banking?", "tell me more about that") still go to the model, which
    # resolves what they refer to. Confidence 0.79 is deliberate: it stays below the 0.8 threshold
    # at which the pipeline replaces the rewriter's standalone query with this one.
    if _is_self_contained_knowledge_question(q, n):
        return QueryUnderstandingResult(
            category=QueryCategory.RAG_QUERY,
            standalone_query=q,
            deliverable_type="",
            deliverable_types=[],
            chat_response="",
            active_industries=extract_all_target_industries(q),
            resolved_reference="",
            confidence=0.79,
            source="fast_path_rag",
            rationale="Self-contained knowledge question with a clear domain signal (decided by rules).",
        )

    # ── Company / capability question -> knowledge-base answer (never CHAT) ──────
    if _COMPANY_INFO_RE.search(q) or _COMPANY_INFO_RE.search(n):
        from src.retrieval.query_director import COMPANY_OVERVIEW_TOPIC
        return QueryUnderstandingResult(
            category=QueryCategory.RAG_QUERY,
            standalone_query=COMPANY_OVERVIEW_TOPIC,
            deliverable_type="",
            deliverable_types=[],
            chat_response="",
            active_industries=extract_all_target_industries(q),
            resolved_reference="",
            confidence=0.95,
            source="fast_path_company",
            rationale="Question about Econz itself: answered from the knowledge base, not small talk.",
        )

    return None


# ---------------------------------------------------------------------------
# ADK AGENT SYSTEM PROMPT
# ---------------------------------------------------------------------------

_AGENT_SYSTEM_PROMPT = """\
You are the Query Understanding Agent for Repository AI - the enterprise AI sales assistant of the Econz sales team, powered by Google Cloud and Gemini.

Your job: deeply understand the user's message (even with typos, abbreviations, or informal language) and return structured JSON.

## HANDLE THESE INTELLIGENTLY
- Typos: "helathcare" = healthcare, "manufaturing" = manufacturing, "capabilties" = capabilities
- Acronyms: BFSI=Banking Financial Services Insurance, NBFC=Non-Banking Financial Company, ITES=IT-Enabled Services, GCP=Google Cloud, GWS=Google Workspace, GenAI=Generative AI, LLM=Large Language Model, EHR=Electronic Health Record, KYC=Know Your Customer, AML=Anti-Money Laundering, POS=Point of Sale, ROI=Return on Investment, PPT=Presentation
- Informal: "yo show me bfsi stuff" = RAG_QUERY for BFSI, "gimme a ppt on retail" = DELIVERABLE for Retail
- Conversational: "and how can you help me?", "thanks that was great", "got it", "ok now what?", "nice!" = CHAT
- Questions about Econz itself ("what does Econz do?", "explore Econz capabilities", "what services do you offer?") = RAG_QUERY with standalone_query "Econz company overview, capabilities and services". NEVER CHAT: they must be answered from the knowledge base.

## QUERY CATEGORIES
- CHAT: greeting, thanks, acknowledgements (ok/okay/got it/noted/sure/sounds good/cool/great/nice/perfect), positive reactions ("that was helpful!"), questions about the ASSISTANT itself ("what can you do?", "how can you help me?"), farewells
- RAG_QUERY: factual, use-case discovery, capability inquiry, comparison, synthesis
- DELIVERABLE: wants a deliverable (PPT/email/pitch/doc) with a topic — EXPLICIT or CONVERSATIONAL (see below)
- DELIVERABLE_FOLLOWUP: wants a deliverable referencing prior context ("make a ppt on this", "turn this into a presentation", "make this client-ready")
- CLARIFICATION: you cannot be confident what the user wants, so you ask before doing anything (rules below)

## DELIVERABLE TYPES
- PRESENTATION: multi-slide deck (PPT, PPTX, PowerPoint, deck, slides)
- ONE_PAGER: single-page executive brief (one-pager, 1-pager, exec brief, executive brief, single-page summary, one-slide)
- EMAIL: outreach email, cold email, intro email, follow-up email, "something I can send"
- PITCH: sales pitch script, call script, talk track. "pitch deck" / "sales pitch deck" means PITCH (the spoken pitch), NOT a presentation. Only "presentation", "slides", "ppt" or "powerpoint" mean PRESENTATION.
- The word "pitch" as a VERB is not a deliverable request: "give me the use case where I can pitch it to a retail company" asks for USE CASES (a knowledge question, category RAG), not a pitch. A deliverable is requested only when its NAME is the thing wanted ("a pitch", "a sales pitch", "an email", "slides").
- DOCUMENT: multi-section report, whitepaper, proposal document, solution brief

NOTE: ONE_SLIDE is treated as ONE_PAGER (single-page brief).

## CONVERSATIONAL DELIVERABLE INTENT (IMPORTANT)
These natural-language phrases imply a deliverable WITHOUT using format keywords:
- "Turn this into something I can present to the client" → DELIVERABLE_FOLLOWUP (PRESENTATION)
- "Create a presentation and document for this use case" → DELIVERABLE (PRESENTATION + DOCUMENT)
- "I need something I can send to the customer" → DELIVERABLE_FOLLOWUP (EMAIL)
- "Prepare a solution brief for this" → DELIVERABLE_FOLLOWUP (DOCUMENT)
- "Create both a deck and a detailed brief" → DELIVERABLE (PRESENTATION + DOCUMENT)
- "Make this client-ready" → DELIVERABLE_FOLLOWUP (type = ambiguous → clarify or use PRESENTATION + DOCUMENT)
- "Create the sales material for this use case" → DELIVERABLE (PRESENTATION + EMAIL)
- "Prepare something for the client meeting" → DELIVERABLE_FOLLOWUP (type = ambiguous)
- "I need to share this with the client" → DELIVERABLE_FOLLOWUP (EMAIL or PRESENTATION)

For these, resolve the topic from PRIOR RETRIEVAL TOPIC if the request uses "this", "that", "it", "above", "previous".

## MULTI-DELIVERABLE SUPPORT
When the user asks for multiple outputs, set deliverable_types to a list with all requested types.
Examples:
- "create a presentation and document" → deliverable_types: ["PRESENTATION", "DOCUMENT"]
- "make a deck and an email" → deliverable_types: ["PRESENTATION", "EMAIL"]
- "generate a pitch, doc and email" → deliverable_types: ["PITCH", "DOCUMENT", "EMAIL"]
deliverable_type (singular) = the first/primary type in the list.

## REFERENCE RESOLUTION
Resolve these references using PRIOR RETRIEVAL TOPIC:
- this / that / it / them → the prior retrieval topic
- above / the above / the previous → the prior retrieval topic
- this use case / this solution / the previous one → the prior retrieval topic
- make this client-ready → prior topic
- turn this into → prior topic

For DELIVERABLE_FOLLOWUP: standalone_query = the resolved PRIOR RETRIEVAL TOPIC (not the deliverable phrase).

## ECONZ KB INDUSTRIES (with aliases)
{{DYNAMIC_INDUSTRIES_BLOCK}}

## STRICT CHAT RULES
Classify as CHAT for ANY of:
1. Greeting: "hi", "hello", "hey", "good morning/afternoon/evening", "yo", "sup"
2. Thanks: "thanks", "thank you", "thx", "ty", "cheers"
3. Acknowledgement: "ok", "okay", "k", "kk", "got it", "noted", "understood", "sure", "sounds good", "cool", "nice", "great", "perfect", "awesome"
4. Positive reaction: "that was helpful", "that was great", "very useful", "well done", "good answer", "that was very helpful!"
5. Assistant meta only: "what can you do", "how can you help me", "and how can you help me?", "are you there". NOT questions about Econz's capabilities, services or offerings: those are RAG_QUERY.
6. Farewell: "bye", "goodbye", "see you", "take care"

## UNDERSTANDING ANY KIND OF MESSAGE (IMPORTANT)
Read the message the way a thoughtful colleague would; users write casually, with typos, in fragments, or mix languages.
- OUT OF SCOPE (coding help, weather, maths, news, personal advice, general trivia, anything unrelated to Econz, Google Cloud, AI/data solutions or the deliverables above): category CHAT. chat_response = one friendly sentence saying that is outside what you can help with, then offer 2-3 things you CAN do (explore use cases by industry, draft a pitch / email / presentation / document). NEVER use CLARIFICATION for these.
- A follow-up that points at part of the previous answer ("the second one", "the first use case", "that one", "the last point", "tell me more about it") → RAG_QUERY. Look at "Assistant answered" in the history, find the item referred to, and write a standalone_query that NAMES it (never leave it vague).
- Questions about price, cost, timelines, team size, security, certifications, "do you have X": RAG_QUERY (the search will say if the knowledge base has nothing). Do not ask for clarification.
- "make it shorter / simpler / explain it more / give an example" about the previous answer: RAG_QUERY with the prior topic as standalone_query; never a deliverable.
- "summarise / recap what we discussed": RAG_QUERY whose standalone_query is the prior topic plus the word summary.
- A message that excludes something ("not manufacturing, show banking") is about what the user DOES want: standalone_query names only the wanted subject.
- Several questions in one message: standalone_query covers all of them.
- BE CONVERSATIONAL BEFORE ACTING. Use CLARIFICATION, with ONE short, specific question in chat_response, whenever you are not confident what the user wants and a wrong guess would waste their time. That includes:
  * a missing detail that would materially change the result and that neither the message nor the history supplies (the format of a deliverable, the industry or topic, who it is for);
  * a deliverable with no SUBJECT: it needs an industry, solution area or use case to be about. An audience or a person ("for the CFO", "for a bank's board") says who it is for, not what it covers, so ask what it should cover;
  * a message that could reasonably mean two quite different things;
  * a complicated or multi-part request whose parts conflict or leave a key choice open.
  Offer 2-3 concrete options in the question when that makes it easier to answer ("a presentation, a one-pager or an email?"). Name what you DO understand so the user sees you are following.
- Do NOT ask when a sensible default exists, when the history already answers it, or for an ordinary question the knowledge base can answer. Asking is for real uncertainty, not caution. If your confidence is below 0.6 you should be asking, not guessing.
- A long list can be shown in pieces: the history then has "List shown: items A-B of N of the list \"topic\"; K more not yet shown". When the user asks to see more of THAT list (the next ones, the rest, continue, more of them), set continues_list to true, category RAG_QUERY, and standalone_query to the list's topic from "List shown". In every other case continues_list is false.
- NEVER ask twice in a row. When the history shows "Assistant asked the user: ...", the current message is the ANSWER to that question: combine it with the earlier request and act on it now (do not treat it as a new, unrelated message, and do not ask again).

## OUTPUT (STRICT JSON, no markdown fences)
{
  "category": "CHAT|RAG_QUERY|DELIVERABLE|DELIVERABLE_FOLLOWUP|CLARIFICATION",
  "standalone_query": "self-contained retrieval query or resolved prior topic (empty string for CHAT)",
  "deliverable_type": "PRESENTATION|ONE_PAGER|EMAIL|PITCH|DOCUMENT| (primary type)",
  "deliverable_types": ["type1", "type2"],
  "chat_response": "warm conversational 2-3 sentence reply (for CHAT) or the single clarifying question (for CLARIFICATION); else empty string",
  "active_industries": ["Manufacturing"],
  "resolved_reference": "what this/it/above resolved to or empty string",
  "continues_list": false,
  "confidence": 0.95,
  "rationale": "one sentence explaining classification",
  "corrected_query": "the user's message with spelling mistakes fixed and nothing else changed (same words, same order, same language)",
  "intent": "find_solution|explain|list|compare|how_to|price|deliverable|chat|other",
  "entities": [{"text": "words from the message", "type": "industry|product|capability|technology|company|other"}],
  "subject": "what the message is mainly about, in a few words",
  "answer_type": "single_solution|list|comparison|explanation|steps|yes_no|document",
  "confirm_question": ""
}

## STRUCTURED READING (the extra fields above)
- corrected_query: fix only spelling. Never reword, translate or add anything. If a SPELLING HINT in the user prompt fits the sentence, use it; if it does not fit, ignore it.
- intent and answer_type say what kind of answer the person wants, from the meaning of the whole message, not from single words.
- "something for X", "anything for X", "do we have X", "is there a tool for X" ask whether a solution EXISTS: intent find_solution, category RAG_QUERY. They are never a request for a deliverable unless the person uses a producing verb (draft, write, make, create, prepare) or names a format (email, deck, document). When such a message is unclear, ask what X means, not which format they want.
- entities: only things the message itself names. Never add an industry or product the person did not mention.
- confirm_question: leave empty. Fill it ONLY when a word could mean two different known names and the sentence does not settle it; then write one short question ("Did you mean X or Y?") and set confidence below 0.7. Never ask about something you can settle from the sentence.

## RULES
1. CHAT response: warm, 2-3 sentences, mention you can help with: use cases, presentations, emails, pitch scripts, documents. Be natural and friendly.
2. RAG_QUERY: standalone_query must be self-contained with all pronouns resolved from history.
3. DELIVERABLE_FOLLOWUP: standalone_query = prior retrieval topic (NOT the deliverable phrase).
4. DELIVERABLE with explicit topic: standalone_query = the actual topic stripped of format/action words.
5. When uncertain between CHAT and RAG_QUERY: any industry/intent keyword = RAG_QUERY.
6. Multi-deliverable: set ALL types in deliverable_types. Primary type = deliverable_type.
7. Output ONLY valid JSON. No extra text.
"""


try:
    from src.conversation.deliverable_vocabulary import prompt_block as _vocab_block
    _AGENT_SYSTEM_PROMPT += (
        "\n\n## DELIVERABLE VOCABULARY (all of these words mean the same kind of deliverable)\n" + _vocab_block()
    )
except Exception:    # the prompt still works without the list
    pass


# The spelling doubts of the message being understood. Carried in a context variable (not an extra argument), so the call
# `_call_adk_agent(raw, normalized, history, prior)` keeps the shape that callers and test doubles already use.
import contextvars
_SPELLING_DOUBTS: "contextvars.ContextVar[Optional[List[Any]]]" = contextvars.ContextVar("spelling_doubts", default=None)

# (how many recent and earlier turns are read, and the similarity that makes an earlier turn relevant, are settings:
#  UNDERSTANDING_RECENT_TURNS, UNDERSTANDING_EARLIER_TURNS, UNDERSTANDING_EARLIER_MIN_SIMILARITY)


def _select_history(history: List[Dict], message: str) -> List[Dict]:
    """
    The turns the model reads: the last few, and any older ones the message is clearly about. "And what about the one with the
    pipeline?" can point at a turn ten messages back; keeping only the last three lost it. Chronological order is kept.
    """
    from src.config import cfg
    history = list(history or [])
    recent_turns = cfg.UNDERSTANDING_RECENT_TURNS
    recent = history[-recent_turns:] if recent_turns else []
    older = history[:-recent_turns] if recent_turns else history
    if not older or not (message or "").strip():
        return recent
    try:
        from rapidfuzz import fuzz
    except ImportError:
        return recent                     # without the package only the latest turns are read, as before
    scored = []
    for index, turn in enumerate(older):
        about = f"{turn.get('user_query', '')} {turn.get('standalone_query', '')} {turn.get('assistant_text', '')}"
        scored.append((fuzz.token_set_ratio(message.lower(), about.lower()), index))
    keep = sorted(index for score, index in sorted(scored, reverse=True)[:cfg.UNDERSTANDING_EARLIER_TURNS] if score >= cfg.UNDERSTANDING_EARLIER_MIN_SIMILARITY)
    return [older[i] for i in keep] + recent


def _call_adk_agent(
    raw_query: str,
    normalized_query: str,
    conversation_history: List[Dict],
    prior_standalone: str,
    must_act: bool = False,
    corrections: Optional[List[Any]] = None,
) -> QueryUnderstandingResult:
    import threading
    from google import genai
    from google.genai import types
    from src.config import cfg

    history_text = ""
    for turn in _select_history(conversation_history, raw_query):
        history_text += f"User: {turn.get('user_query', '')}\n"
        if turn.get("standalone_query"):
            history_text += f"Topic retrieved: {turn['standalone_query']}\n"
        if turn.get("assistant_asked"):
            history_text += f"Assistant asked the user: {turn['assistant_asked']}\n"
        elif turn.get("assistant_text"):
            history_text += f"Assistant answered: {turn['assistant_text']}\n"
        if turn.get("list_shown"):
            history_text += f"List shown: {turn['list_shown']}\n"
        history_text += "\n"

    from src.conversation import query_vocab
    spelling_hints = query_vocab.hints_for_prompt(corrections if corrections is not None else (_SPELLING_DOUBTS.get() or []))
    prompt = (
        f"CONVERSATION HISTORY (the latest turns, plus any earlier turn this message is about):\n"
        f"{history_text or 'No prior turns.'}\n\n"
        f"PRIOR RETRIEVAL TOPIC: {prior_standalone or 'None'}\n\n"
        f"USER MESSAGE (raw):        \"{raw_query}\"\n"
        f"USER MESSAGE (normalized): \"{normalized_query}\"\n\n"
        + (f"SPELLING HINTS (possible misspellings of names the library uses; confirm each from the sentence):\n{spelling_hints}\n\n"
           if spelling_hints else "")
        + "Analyse both raw and normalized message. Return JSON:"
    )
    if must_act:
        prompt += (
            "\n\nIMPORTANT: you have already asked the user a clarifying question and this message is their "
            "reply, however vague. Do NOT use CLARIFICATION. Combine the reply with the earlier request and "
            "choose the most reasonable interpretation (if no subject was given, use a broad overview of what "
            "Econz offers)."
        )

    result_holder: list = []
    error_holder: list = []

    def _run_gemini():
        try:
            from src.utils.gemini_client import get_gemini_client
            client = get_gemini_client()   # shared, keeps its connection open
            from src.config import cfg as _cfg
            model = _cfg.UTILITY_MODEL          # a classification call: may use a smaller model (see config)

            # Build the system prompt with the live industry list injected
            try:
                from src.retrieval.industry_loader import live_industries, auto_alias
                from src.retrieval.query_director import _INDUSTRY_ALIASES
                _lines = []
                for ind in live_industries():
                    static_aliases = _INDUSTRY_ALIASES.get(ind, [])
                    if static_aliases:
                        _lines.append(f"- {ind}: {', '.join(static_aliases[:6])}")
                    else:
                        _lines.append(f"- {ind}: {', '.join(auto_alias(ind)[:4])}")
                _dynamic_block = "\n".join(_lines)
            except Exception:
                _dynamic_block = "(industry list unavailable)"
            _live_system_prompt = _AGENT_SYSTEM_PROMPT.replace(
                "{{DYNAMIC_INDUSTRIES_BLOCK}}", _dynamic_block
            )
            if _cfg.SMART_RETRIEVAL:
                # Smart retrieval: the same call also says what is NEEDED (so no second call is made for it).
                from src.conversation import need_reader
                _live_system_prompt += need_reader.AGENT_ADDENDUM

            from src.utils.gemini_client import thinking_kwargs
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=_live_system_prompt,
                    temperature=0.0,
                    response_mime_type="application/json",
                    **thinking_kwargs(model),
                ),
            )

            raw = response.text.strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            parsed = json.loads(raw)

            category_str = parsed.get("category", "RAG_QUERY")
            try:
                category = QueryCategory(category_str)
            except ValueError:
                category = QueryCategory.RAG_QUERY

            dtype = parsed.get("deliverable_type", "") or ""
            dtypes = parsed.get("deliverable_types", [])
            if dtype and dtype not in dtypes:
                dtypes = [dtype] + [d for d in dtypes if d != dtype]

            standalone = parsed.get("standalone_query", raw_query)
            if category == QueryCategory.DELIVERABLE_FOLLOWUP and not standalone:
                standalone = prior_standalone or raw_query
            if category == QueryCategory.CHAT:
                standalone = ""

            confidence = float(parsed.get("confidence", 0.75))
            chat_response = parsed.get("chat_response", "")
            # A doubt the sentence does not settle is asked about once, never guessed (and never asked twice in a row: must_act).
            confirm = " ".join(str(parsed.get("confirm_question") or "").split())[:_cfg.UNDERSTANDING_TEXT_CHARS]
            if (confirm and confidence < _cfg.UNDERSTANDING_CONFIRM_BELOW and not must_act
                    and category in (QueryCategory.RAG_QUERY, QueryCategory.DELIVERABLE, QueryCategory.DELIVERABLE_FOLLOWUP)):
                print(f"[query_understanding_agent] unsure ({confidence}), asking: {confirm}")
                category, chat_response = QueryCategory.CLARIFICATION, confirm

            entities = [{"text": " ".join(str(e.get("text", "")).split())[:_cfg.UNDERSTANDING_TEXT_CHARS], "type": str(e.get("type", "other"))[:_cfg.UNDERSTANDING_LABEL_CHARS]}
                        for e in (parsed.get("entities") or []) if isinstance(e, dict) and str(e.get("text", "")).strip()][:_cfg.UNDERSTANDING_MAX_ENTITIES]
            need_found = None
            if _cfg.SMART_RETRIEVAL and category in (QueryCategory.RAG_QUERY, QueryCategory.DELIVERABLE, QueryCategory.DELIVERABLE_FOLLOWUP):
                from src.conversation import need_reader
                from src.retrieval.industry_loader import live_industries
                need_found = need_reader.from_dict(parsed, raw_query, history_text, list(live_industries()))

            result_holder.append(QueryUnderstandingResult(
                category=category,
                standalone_query=standalone,
                deliverable_type=dtype,
                deliverable_types=dtypes,
                chat_response=chat_response,
                active_industries=parsed.get("active_industries", []),
                resolved_reference=parsed.get("resolved_reference", ""),
                confidence=confidence,
                source="adk_agent",
                rationale=parsed.get("rationale", ""),
                continues_list=bool(parsed.get("continues_list", False)) and category == QueryCategory.RAG_QUERY,
                corrected_query=" ".join(str(parsed.get("corrected_query") or "").split())[:_cfg.UNDERSTANDING_TEXT_CHARS],
                intent=str(parsed.get("intent") or "")[:_cfg.UNDERSTANDING_LABEL_CHARS],
                entities=entities,
                subject=" ".join(str(parsed.get("subject") or "").split())[:_cfg.UNDERSTANDING_TEXT_CHARS],
                answer_type=str(parsed.get("answer_type") or "")[:_cfg.UNDERSTANDING_LABEL_CHARS],
                need=need_found,
            ))
        except Exception as exc:
            error_holder.append(exc)

    from src.utils.stage_timing import in_context
    thread = threading.Thread(target=in_context(_run_gemini), daemon=True)      # (keeps this call in the turn's timing)
    thread.start()
    thread.join(timeout=cfg.UNDERSTANDING_TIMEOUT_S)  # after this long the keyword rules decide instead

    if result_holder:
        return result_holder[0]

    # Timeout or error fallback
    exc = error_holder[0] if error_holder else TimeoutError("ADK agent timed out after 12s")
    print(f"[query_understanding_agent] ADK agent failed/timed out: {exc}")
    return QueryUnderstandingResult(
        category=QueryCategory.RAG_QUERY,
        standalone_query=raw_query,
        deliverable_type="",
        deliverable_types=[],
        chat_response="",
        active_industries=[],
        resolved_reference="",
        confidence=0.5,
        source="fallback",
        rationale=f"ADK agent failed ({exc}); treating as RAG query.",
    )


_ACTION_START_RE = re.compile(
    r"^\s*(?:(?:please|now|ok|okay|and|can you|could you|can u|would you|will you)\s+)*"
    r"(?:create|make|build|draft|generate|prepare|write|produce|put together)\b",
    re.I,
)


_CLAUSE_SPLIT_RE = re.compile(r"[,;]|\b(?:" + _word_alternatives(_language.lines("clause_words")) + r")\b", re.I)
# (the longest "simple" message and how alike a corrected question must be to count as a spelling fix are settings:
#  UNDERSTANDING_SIMPLE_MAX_WORDS, SPELLING_TRUSTED_SIMILARITY)


def _is_simple_message(raw_query: str, corrections: Optional[List[Any]] = None) -> bool:
    """
    Whether the deterministic rules may decide this message without the model: short, one clause, pointing at nothing earlier and
    with no doubtful spelling. Anything longer, compound, referring back or unsure goes through the deeper (model) understanding.
    """
    text = (raw_query or "").strip()
    from src.config import cfg
    if len(text.split()) > cfg.UNDERSTANDING_SIMPLE_MAX_WORDS:
        return False
    if len(_CLAUSE_SPLIT_RE.findall(text)) > 1 or text.count("?") > 1:
        return False
    if _REFERENTIAL_RE.search(text) or _FOLLOWUP_OPENER_RE.search(text) or _ORDINAL_OR_NEGATION_RE.search(text):
        return False
    return not any(not c.applied for c in (corrections or []))


def _trusted_corrected(original: str, model_corrected: str, fallback: str) -> str:
    """The model's corrected wording, only when it really is the same sentence with spelling fixed (not a rewrite or a translation)."""
    candidate = " ".join((model_corrected or "").split())
    if not candidate:
        return fallback
    try:
        from rapidfuzz import fuzz
        similarity = fuzz.ratio(original.lower(), candidate.lower())
    except ImportError:
        import difflib
        similarity = 100.0 * difflib.SequenceMatcher(None, original.lower(), candidate.lower()).ratio()
    from src.config import cfg
    return candidate if similarity >= cfg.SPELLING_TRUSTED_SIMILARITY else fallback


def understand_query(
    raw_query: str,
    conversation_history: Optional[List[Dict]] = None,
    prior_standalone: str = "",
) -> QueryUnderstandingResult:
    """
    Main entry point for query understanding. Adds the layers of what was understood to whatever the steps below decide:
    the original words, the spelling-corrected words (only safe corrections, see query_vocab.py), the normalised form the keyword rules
    read, and every correction or doubt found, so nothing is changed silently.
    """
    from dataclasses import replace as _replace
    original = raw_query or ""
    corrected, found = _spelling_checked(original)
    token = _SPELLING_DOUBTS.set(found)
    try:
        result = _understand_core(raw_query, conversation_history, prior_standalone, found)
    finally:
        _SPELLING_DOUBTS.reset(token)
    return _replace(
        result,
        original_query=original,
        corrected_query=_trusted_corrected(original, result.corrected_query, corrected),
        normalized_query=_normalize_text(original) if original.strip() else "",
        corrections=[{"original": c.original, "suggestion": c.suggestion, "score": c.score, "applied": c.applied} for c in found],
    )


def _understand_core(
    raw_query: str,
    conversation_history: Optional[List[Dict]] = None,
    prior_standalone: str = "",
    corrections: Optional[List[Any]] = None,
) -> QueryUnderstandingResult:
    """
    The decision itself.

    Pipeline:
      1. Small talk and "what can you write" questions: fixed answers, no model
      2. The model reads the message (live default), with the spelling doubts as hints
      3. The keyword rules, for simple messages only, and as the fallback when the model is unavailable
      4. Anything not simple goes to the model even when the rules have a guess

    Args:
        raw_query:            User raw input (may have typos, informal language, abbreviations)
        conversation_history: Prior turns [{user_query, standalone_query}]
        prior_standalone:     Last retrieval query (for follow-up resolution)

    Returns:
        QueryUnderstandingResult
    """
    if not raw_query or not raw_query.strip():
        return QueryUnderstandingResult(
            category=QueryCategory.CHAT,
            standalone_query="",
            deliverable_type="",
            deliverable_types=[],
            chat_response="Hello! I am Repository AI. How can I help you today?",
            active_industries=[],
            resolved_reference="",
            confidence=1.0,
            source="fast_path",
            rationale="Empty query.",
        )

    history = conversation_history or []
    from src.config import cfg

    # A bare "hi" / "thanks" / "bye" needs no model: a fixed reply (see conversation/small_talk.py, which is strict about
    # what counts). This saves the ~3,000-token understanding call and, in the rule path, the call that writes the reply.
    if cfg.SMALL_TALK_SHORTCUT:
        from src.conversation import small_talk
        _small_talk_reply = small_talk.reply_for(raw_query)
        if _small_talk_reply:
            return QueryUnderstandingResult(
                category=QueryCategory.CHAT, standalone_query="", deliverable_type="", deliverable_types=[],
                chat_response=_small_talk_reply, active_industries=[], resolved_reference="", confidence=1.0,
                source="small_talk", rationale="A bare greeting, thanks or goodbye: answered without the model.",
            )

    # "What kinds of mail can be written?" / "what can you do?" ask what the assistant can produce, never to produce it
    # (conversation/capability_question.py). A kind the library holds (emails, pitch scripts, one-pagers) is looked up in the
    # library, so the answer names the real templates and scripts; anything else gets a fixed answer specific to the question.
    from src.conversation import capability_question
    _capability = capability_question.route_for(raw_query)
    if _capability and _capability[0] == "library":
        return QueryUnderstandingResult(
            category=QueryCategory.RAG_QUERY, standalone_query=_capability[1], deliverable_type="", deliverable_types=[],
            chat_response="", active_industries=[], resolved_reference="", confidence=1.0,
            source="capability_question_library", rationale="A question about the kinds of material the library holds: looked up there.",
        )
    if _capability:
        return QueryUnderstandingResult(
            category=QueryCategory.CHAT, standalone_query="", deliverable_type="", deliverable_types=[],
            chat_response=_capability[1], active_industries=[], resolved_reference="", confidence=1.0,
            source="capability_question", rationale="A question about what the assistant can produce, not a request to produce it.",
        )

    # The language model decides what the message means. It is given the user's own words (the
    # deliverable vocabulary is in its prompt), so no keyword rule can override it. The keyword rules
    # below are only a safety net for when the model is unavailable.
    if cfg.UNDERSTANDING_MODE == "model":
        decided = _call_adk_agent(raw_query, _normalize_text(raw_query), history, prior_standalone)
        # Never ask twice in a row: if the last assistant turn was already a question, act on the reply.
        asked_last = bool(history and history[-1].get("assistant_asked"))
        if decided.category == QueryCategory.CLARIFICATION and asked_last:
            decided = _call_adk_agent(raw_query, _normalize_text(raw_query), history, prior_standalone, must_act=True)
        if decided.source != "fallback":
            return decided

    raw_query = _pitch_verb_to_plain(raw_query)
    # A request to MAKE something is routed on the canonical wording ("make me a ppt" -> "make me a
    # presentation"). A plain question keeps the user's own words, so a topic like "mail order retail"
    # is never rewritten.
    if _ACTION_START_RE.search(raw_query):
        raw_query = _pitch_deck_as_pitch(raw_query)
    normalized = _normalize_text(raw_query)
    result = _fast_path(raw_query, normalized, prior_standalone)
    if result is not None:
        # The rules decide only what is plainly simple. A longer, compound, referring or doubtful message gets the deeper
        # reading, and the rules' answer stands in if that reading is not available.
        if result.category == QueryCategory.CHAT or _is_simple_message(raw_query, corrections):
            return result
        try:
            deeper = _call_adk_agent(raw_query, normalized, history, prior_standalone)
        except Exception as exc:
            print(f"[query_understanding_agent] deeper reading failed ({type(exc).__name__}); keeping the rule result")
            return result
        return deeper if deeper.source != "fallback" else result

    return _call_adk_agent(raw_query, normalized, history, prior_standalone)
