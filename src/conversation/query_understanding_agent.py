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


# ---------------------------------------------------------------------------
# FUZZY NLP LAYER
# ---------------------------------------------------------------------------

_ACRONYM_MAP: Dict[str, str] = {
    "bfsi": "banking financial services insurance",
    "nbfc": "non-banking financial company",
    "ites": "information technology enabled services",
    "it/ites": "information technology enabled services",
    "ecomm": "ecommerce",
    "ecom": "ecommerce",
    "gws": "google workspace",
    "gcp": "google cloud platform",
    "ai/ml": "artificial intelligence machine learning",
    "genai": "generative ai",
    "llm": "large language model",
    "ppt": "presentation",
    "pptx": "presentation",
    "uc": "use case",
    "ucs": "use cases",
    "pd": "pitch deck",
    "crm": "customer relationship management",
    "erp": "enterprise resource planning",
    "pos": "point of sale",
    "ehr": "electronic health record",
    "kyc": "know your customer",
    "aml": "anti money laundering",
    "roi": "return on investment",
    "thnx": "thanks",
    "thx": "thanks",
    "ty": "thank you",
    "plz": "please",
    "pls": "please",
    "k": "okay",
    "kk": "okay",
    "np": "no problem",
    "btw": "by the way",
    "fyi": "for your information",
    "imo": "in my opinion",
    "tbh": "to be honest",
    "lol": "laughing",
    "asap": "as soon as possible",
}

_TYPO_CORRECTIONS: Dict[str, str] = {
    "helathcare": "healthcare", "healtcare": "healthcare",
    "healthcre": "healthcare", "helthcare": "healthcare",
    "manufaturing": "manufacturing", "manufcturing": "manufacturing",
    "maufacturing": "manufacturing", "manufactuing": "manufacturing",
    "finacial": "financial", "finanical": "financial",
    "insurnace": "insurance", "insurence": "insurance",
    "pharamceutical": "pharmaceutical", "pharmceutical": "pharmaceutical",
    "pharmaceutial": "pharmaceutical",
    "ecomerce": "ecommerce", "ecommerece": "ecommerce", "ecommrece": "ecommerce",
    "retial": "retail", "reatil": "retail",
    "reccomend": "recommend", "recomend": "recommend", "recommed": "recommend",
    "compaire": "compare", "comapre": "compare",
    "summerize": "summarize", "sumarize": "summarize",
    "genrate": "generate", "generte": "generate",
    "creat": "create",
    "retreive": "retrieve", "retireve": "retrieve",
    "sysnthesis": "synthesis", "syntheis": "synthesis",
    "capabilties": "capabilities", "capabiliites": "capabilities",
    "capailities": "capabilities", "capabilites": "capabilities",
    "presentaion": "presentation", "presentaiton": "presentation",
    "presntation": "presentation", "presenation": "presentation",
    "docuemnt": "document", "documet": "document",
    "emaail": "email", "emial": "email",
    "solutoin": "solution", "soluton": "solution",
    "usecases": "use cases", "usecase": "use case",
    "helo": "hello", "heloo": "hello", "hlelo": "hello",
    "hii": "hi", "hiii": "hi",
    "thnaks": "thanks", "thnks": "thanks", "tahnks": "thanks",
    "thankyou": "thank you", "thnak": "thank",
    "gret": "great", "awsome": "awesome",
    "helpfull": "helpful", "uesful": "useful",
    "waht": "what", "wht": "what", "hwo": "how",
    "cna": "can", "yuo": "you", "taht": "that",
    "teh": "the", "nad": "and", "adn": "and",
    "jsut": "just", "dont": "don't", "doesnt": "doesn't",
    "cant": "can't", "wont": "won't",
}

_SYNONYM_MAP: Dict[str, str] = {
    "hey there": "hello", "heya": "hello",
    "many thanks": "thank you", "much appreciated": "thank you",
    "got it": "understood", "roger that": "understood",
    "sounds good": "okay", "cool cool": "okay",
    "that was very helpful": "thank you", "that was helpful": "thank you",
    "that was great": "thank you", "very helpful": "thank you",
    "well done": "great", "good job": "great", "great job": "great",
    "show me": "list", "tell me about": "explain",
    "gimme": "give me", "lemme see": "show me",
    "walk me through": "explain", "break it down": "explain",
    "what can you help with": "what can you do",
    "what can u do": "what can you do",
    "how can you help me": "what can you do",
    "and how can you help me": "what can you do",
    "banks": "banking", "financial sector": "financial services",
    "fin services": "financial services", "fin tech": "fintech",
    "health sector": "healthcare", "health industry": "healthcare",
    "medical industry": "healthcare",
    "tech industry": "information technology",
    "online shopping": "ecommerce", "online store": "ecommerce",
    "online stores": "ecommerce",
    "drug companies": "pharmaceutical", "drug company": "pharmaceutical",
    "factory floor": "manufacturing shop floor",
    "cloud infra": "cloud infrastructure",
    "gcp solution": "google cloud solution",
    "g suite": "google workspace", "gsuite": "google workspace",
    "ppt deck": "presentation", "slide deck": "presentation",
    "slide show": "presentation",
    "cold email": "outreach email", "intro email": "introduction email",
    "write up": "document", "write-up": "document",
    "one pager": "one-pager document", "1 pager": "one-pager document",
    "exec summary": "executive summary", "exec deck": "executive presentation",
}


def _normalize_text(raw: str) -> str:
    text = unicodedata.normalize("NFKC", raw.strip())
    words = text.split()
    corrected = []
    for word in words:
        clean_word = re.sub(r"[^\w/]", "", word.lower())
        if clean_word in _TYPO_CORRECTIONS:
            corrected.append(_TYPO_CORRECTIONS[clean_word])
        elif clean_word in _ACRONYM_MAP:
            corrected.append(_ACRONYM_MAP[clean_word])
        else:
            corrected.append(word.lower())
    text = " ".join(corrected)
    sorted_synonyms = sorted(_SYNONYM_MAP.keys(), key=len, reverse=True)
    for phrase in sorted_synonyms:
        if phrase in text:
            text = text.replace(phrase, _SYNONYM_MAP[phrase])
    return text.strip()


# Strong RAG signal keywords - if present, it is NOT a CHAT query
_RAG_SIGNAL_WORDS: List[str] = [
    "banking", "financial services", "insurance", "bfsi",
    "healthcare", "hospital", "clinical", "patient", "medical",
    "manufacturing", "factory", "factories", "plant", "shop floor", "industrial",
    "retail", "ecommerce", "merchandising", "omnichannel",
    "nbfc", "non-banking", "microfinance",
    "pharmaceutical", "pharma", "drug", "clinical trial",
    "cloud", "google cloud", "gcp", "kubernetes", "devops", "serverless",
    "google workspace", "gmail", "drive", "meet",
    "digital native", "saas", "startup", "tech startup",
    "it services", "information technology", "bpo", "system integrator",
    "fintech", "financial technology", "payments", "fraud", "kyc",
    "use case", "use cases", "pitch", "presentation", "email",
    "document", "one-pager", "one pager", "exec brief", "executive brief",
    "generate", "create", "build", "draft",
    "list", "fetch", "show all", "find all",
    "compare", "comparison", "versus", "difference",
    "capability", "capabilities", "solution", "solutions",
    "feature", "features", "integrate", "integration",
    "apply", "adapt", "synthesize", "synthesis", "leverage",
    "opportunity", "case study", "case studies",
    "fraud detection", "supply chain", "inventory", "loan", "credit",
    "erp", "crm", "vertex ai", "gemini", "machine learning",
    "recommendation", "workflow", "automation",
    "return on investment", "know your customer", "anti money laundering",
]


def _has_strong_rag_signal(text: str) -> bool:
    t = text.lower()
    return any(signal in t for signal in _RAG_SIGNAL_WORDS)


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
_REFERENTIAL_RE = re.compile(
    r"(?i:\b(this|that|these|those|they|them|their|above|previous|earlier|same|former|latter|"
    r"such|aforementioned)\b)|\bit\b|\bits\b"
)
_FOLLOWUP_OPENER_RE = re.compile(
    r"^\s*(and|also|then|but|so|ok|okay|what\s+about|how\s+about|why|more|another|else|next)\b", re.I
)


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
You are the Query Understanding Agent for Econz Intelligence - an enterprise AI sales assistant powered by Google Cloud and Gemini.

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
- BFSI: banking, financial services, finance, payments, fraud detection, neobank, KYC, AML, credit, lending
- Digital Native: SaaS, startups, tech startups, scale-up, platform business
- Healthcare: hospital, hospitals, clinical, patient, medical, EHR, ICU, nursing
- IT/ITES: IT services, ITES, BPO, system integrators, managed services
- Manufacturing: factory, factories, plant, plants, assembly line, shop floor, industrial
- NBFC: non-banking financial, microfinance, loan origination, credit appraisal
- Pharmaceuticals & Life Sciences: pharma, drug, drug discovery, clinical trials
- Retail & E-commerce: retail, ecommerce, store, merchandising, omnichannel, POS
- Cloud: Google Cloud, GCP, cloud migration, DevOps, Kubernetes, serverless
- Google Workspace: GWS, G Suite, Gmail, Drive, Meet, collaboration
- AI & GenAI: AI, ML, GenAI, LLM, machine learning, Vertex AI, Gemini
- Gemini Enterprise: Gemini Enterprise, Gemini Enterprise Adoption Guide, Model Armor, Feature Management
- Human Resource Management Hrm: HR, HRM, human resources, recruitment, hiring, talent acquisition
- Fintech: financial technology, insurtech, wealthtech, open banking, digital payments
- Cross Industry: horizontal, multi-industry, industry agnostic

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
  "rationale": "one sentence explaining classification"
}

## RULES
1. CHAT response: warm, 2-3 sentences, mention Econz can help with: use cases, presentations, emails, pitch scripts, documents. Be natural and friendly.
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


def _call_adk_agent(
    raw_query: str,
    normalized_query: str,
    conversation_history: List[Dict],
    prior_standalone: str,
    must_act: bool = False,
) -> QueryUnderstandingResult:
    import threading
    from google import genai
    from google.genai import types

    history_text = ""
    for turn in conversation_history[-3:]:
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

    prompt = (
        f"CONVERSATION HISTORY (last 3 turns):\n"
        f"{history_text or 'No prior turns.'}\n\n"
        f"PRIOR RETRIEVAL TOPIC: {prior_standalone or 'None'}\n\n"
        f"USER MESSAGE (raw):        \"{raw_query}\"\n"
        f"USER MESSAGE (normalized): \"{normalized_query}\"\n\n"
        f"Analyse both raw and normalized message. Return JSON:"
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

            from src.utils.gemini_client import thinking_kwargs
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=_AGENT_SYSTEM_PROMPT,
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

            result_holder.append(QueryUnderstandingResult(
                category=category,
                standalone_query=standalone,
                deliverable_type=dtype,
                deliverable_types=dtypes,
                chat_response=parsed.get("chat_response", ""),
                active_industries=parsed.get("active_industries", []),
                resolved_reference=parsed.get("resolved_reference", ""),
                confidence=float(parsed.get("confidence", 0.75)),
                source="adk_agent",
                rationale=parsed.get("rationale", ""),
                continues_list=bool(parsed.get("continues_list", False)) and category == QueryCategory.RAG_QUERY,
            ))
        except Exception as exc:
            error_holder.append(exc)

    from src.utils.stage_timing import in_context
    thread = threading.Thread(target=in_context(_run_gemini), daemon=True)      # (keeps this call in the turn's timing)
    thread.start()
    thread.join(timeout=12)  # 12-second hard timeout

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


def understand_query(
    raw_query: str,
    conversation_history: Optional[List[Dict]] = None,
    prior_standalone: str = "",
) -> QueryUnderstandingResult:
    """
    Main entry point for intelligent query understanding.

    Pipeline:
      1. Fuzzy NLP normalization (typos, acronyms, synonyms) - 0ms
      2. Fast deterministic path - handles ~70% of queries
      3. ADK/Gemini agent - handles complex/ambiguous queries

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
            chat_response="Hello! I am Econz Intelligence. How can I help you today?",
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
        return result

    return _call_adk_agent(raw_query, normalized, history, prior_standalone)
