"""
src/conversation/followup.py

Conversation-awareness helpers:

  * is_refinement_request  - "explain that briefly", "summarise it", "give me an example":
                             the user wants the PREVIOUS answer reworked, not a new search.
  * assistant_text_of      - what the assistant said on a turn (for context)
  * build_conversation_context - compact "conversation so far" block for the answer prompt

History is CONTEXT, never evidence: it helps the model understand what the user is after and avoid
repeating itself, but every fact in an answer must still come from retrieved documents.
"""
from __future__ import annotations

import re
from typing import Iterable, List, Optional

# A refinement asks to rework / re-present what was just said.
_REFINE_RE = re.compile(
    r"^\s*(?:(?:can|could|would|will)\s+you\s+|please\s+|now\s+|ok(?:ay)?[, ]+\s*|and\s+|so\s+)*"
    r"(?:"
    r"explain|elaborate|expand|summari[sz]e|simplify|shorten|rephrase|reword|clarify|describe|"
    r"break\s*(?:it\s+)?down|walk\s+me\s+through|go\s+(?:deeper|into)|tell\s+me\s+more|(?:give\s+(?:me\s+)?)?more\s+(?:detail|details|info|examples?|on)|in\s+more\s+detail|"
    r"give\s+(?:me\s+)?(?:an?\s+)?(?:example|examples|a\s+summary|the\s+gist)|"
    r"show\s+(?:me\s+)?(?:an?\s+)?(?:example|examples)|"
    r"(?:make|keep)\s+(?:it|that|this|them|the\s+\w+|the\s+above)\s+(?:(?:much|way|even|a\s+bit|bit|a\s+little|little|more|too|really)\s+)*(?:shorter|brief|short|simple|simpler|concise|longer|detailed|clearer|better)|"
    r"in\s+(?:brief|short|detail|depth|simple\s+terms|a\s+nutshell)|briefly|tl;?dr|"
    r"(?:what|how)\s+(?:do\s+you\s+mean|does\s+that\s+work|so)\b"
    r")",
    re.I,
)
# Asking for a NEW thing, even if phrased with the same verbs ("explain the use cases for retail").
_DELIVERABLE_WORDS = re.compile(
    r"\b(deck|ppt|pptx|presentation|slides?|email|mail|document|doc|report|one[- ]pager|pitch|proposal)\b", re.I
)
_MAX_WORDS = 16


def _content_words(text: str) -> set:
    return set(re.findall(r"[a-z][a-z0-9&/+-]{3,}", (text or "").lower()))


# Words that carry no subject on their own: a query made only of these (plus the refine verbs) is
# about whatever was just discussed.
_NO_SUBJECT = {
    "explain", "elaborate", "expand", "summarize", "summarise", "simplify", "shorten", "rephrase", "reword",
    "clarify", "describe", "break", "down", "walk", "through", "deeper", "into", "tell", "more", "detail",
    "details", "info", "give", "example", "examples", "summary", "gist", "show", "make", "keep", "that",
    "this", "them", "shorter", "brief", "briefly", "short", "simple", "simpler", "concise", "longer",
    "detailed", "depth", "terms", "nutshell", "please", "could", "would", "will", "what", "mean", "does",
    "work", "case", "cases", "use", "usecase", "usecases", "capabilities", "capability", "points", "above",
    "previous", "answer", "response", "again", "thanks", "thank", "like", "much", "about", "with", "from",
    "your", "their", "those", "these", "solution", "solutions", "topic", "topics", "content", "text", "point",
    "thing", "things", "stuff", "part", "parts", "section", "sections", "bit", "little", "way", "even", "really",
    "better", "clearer", "more", "also",
}


_VERBS = ("explain", "elaborate", "expand", "summarize", "summarise", "simplify", "shorten", "rephrase", "reword",
          "clarify", "describe", "lengthen", "detail")
_FILLER = {"please", "can", "could", "would", "will", "you", "now", "ok", "okay", "and", "so", "kindly", "just"}


def _verb_like(tok: str) -> bool:
    import difflib
    return bool(difflib.get_close_matches(tok, _VERBS, n=1, cutoff=0.7))


def _has_refine_verb(query: str) -> bool:
    """The message opens with a refinement verb, allowing for typos ("elobrate", "explan", "sumarise")."""
    import difflib
    for tok in re.findall(r"[a-z']+", (query or "").lower())[:4]:
        if tok in _FILLER:
            continue
        return bool(difflib.get_close_matches(tok, _VERBS, n=1, cutoff=0.7))
    return False


def is_refinement_request(query: str, prior_text: str = "") -> bool:
    """
    True when `query` asks to rework the previous answer rather than to look something up.

    Conservative on purpose: it must start like a refinement, be short, name no new deliverable, and
    introduce no NEW subject — any substantive word must already appear in the previous answer.
    "explain the use cases for retail" (new subject) is therefore NOT a refinement, while
    "explain the use cases in brief" and "summarise that" are.
    """
    q = (query or "").strip()
    if not q or len(q.split()) > _MAX_WORDS:
        return False
    if not (_REFINE_RE.search(q) or _has_refine_verb(q)) or _DELIVERABLE_WORDS.search(q):
        return False
    return not introduces_new_subject(q, prior_text)


def introduces_new_subject(query: str, prior_text: str) -> bool:
    """
    True when the message brings in a subject the previous answer does not mention ("what does the healthcare one pager cover" after an
    answer about sales deals). A message that does is a new question, whatever a reader called it: reworking the last answer cannot
    answer it. Used to check a model's "this is a follow-up" reading before it is trusted.
    """
    prior = _content_words(prior_text)
    return any(w not in _NO_SUBJECT and w not in prior and not _verb_like(w) for w in _content_words(query))


# "Which of those is quickest to start with?", "compare them", "rank these for a small plant": a question
# ABOUT the items in the previous answer. It is answered from that answer's own evidence, directly, with a pick
# and a reason; searching again would return the whole list once more.
_BACKREF_RE = re.compile(
    r"\b(those|these|them|the above|each of|which of|of the (?:use cases|options|ideas|examples|points|solutions|three|two|four|five)|"
    r"the (?:first|second|third|fourth|fifth|last) (?:two|three|few)|between the)\b", re.I)
_EVAL_CUE_RE = re.compile(
    r"\b(which|best|quickest|fastest|easiest|simplest|cheapest|biggest|largest|most|least|rank|compare|comparison|"
    r"prioriti[sz]e|pick|choose|recommend|start with|first|better|worth|suit|suits|fit|fits|lowest|highest)\b", re.I)
_ANALYSIS_WORDS = {
    "which", "best", "quickest", "fastest", "easiest", "simplest", "cheapest", "biggest", "largest", "most", "least", "rank",
    "compare", "comparison", "prioritize", "prioritise", "pick", "choose", "recommend", "start", "first", "better", "worth",
    "suit", "suits", "fits", "lowest", "highest", "those", "these", "them", "each", "between", "would", "should", "does",
    "lowest", "risk", "effort", "time", "cost", "value", "impact", "complexity", "pilot", "begin", "begins",
}
_ANALYSIS_MAX_WORDS = 24


def is_analysis_followup(query: str, prior_text: str = "") -> bool:
    """True for a choose / compare / rank question about the items of the previous answer."""
    q = (query or "").strip()
    if not q or len(q.split()) > _ANALYSIS_MAX_WORDS or _DELIVERABLE_WORDS.search(q):
        return False
    if not (_BACKREF_RE.search(q) and _EVAL_CUE_RE.search(q)):
        return False
    prior = _content_words(prior_text)
    # a NEW subject ("which of the banking use cases ...") is a new question, not a question about the last answer
    new_subject = [w for w in _content_words(q) if w not in _NO_SUBJECT and w not in _ANALYSIS_WORDS and w not in prior and not _verb_like(w)]
    return not new_subject


_ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4,
             "fifth": 5, "5th": 5, "sixth": 6, "6th": 6, "last": -1}
_ORDINAL_RE = re.compile(
    r"\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|last)\s+(one|use\s*case|point|item|option|idea|example)\b"
    r"|\b(?:number|no\.?|#)\s*(\d)\b",
    re.I,
)


_SHORTER_RE = re.compile(
    r"\b(shorter|short|brief|briefly|concise|tl;?dr|summari[sz]e|summary|nutshell|one[- ]line|condense|compact|trim|cut it down)\b", re.I)
_LONGER_RE = re.compile(r"\b(longer|more detail|detailed|in detail|in depth|elaborate|expand|deeper|go into|tell me more|walk me through)\b", re.I)
_SIMPLER_RE = re.compile(r"\b(simple|simpler|simplify|plain|layman|non[- ]technical|eli5|easy|easier)\b", re.I)


def refinement_kind(query: str) -> str:
    """What the user wants changed about the last answer: shorter | longer | simpler | analysis | other."""
    q = query or ""
    if is_analysis_followup(q):
        return "analysis"
    if re.search(r"\b(elab\w*|elob\w*|expan\w*|lengthen\w*|longer|detail\w*)\b", q, re.I) and not _SHORTER_RE.search(q):
        return "longer"
    if _SHORTER_RE.search(q):
        return "shorter"
    if _SIMPLER_RE.search(q):
        return "simpler"
    if _LONGER_RE.search(q):
        return "longer"
    return "other"


# Words that can sit in a request for a deliverable without naming what it is ABOUT: verbs, articles, politeness, the audience.
_OWN_SUBJECT_FILLER = frozenset("""
prepare prepared make create write draft generate build give get need want needs wanted i me my we us a an the some please can could
would you like to for of on about up put together ready now also and then just sales use case cases usecase usecases one new quick
short brief simple client clients customer customers prospect prospects team leadership executive executives cfo ceo cto cio cmo
""".split())


def is_subjectless_deliverable_request(text: str) -> bool:
    """
    True for a short request for a pitch / email / deck / document that names NO topic of its own ("Prepare a sales pitch",
    "write an email", "a sales pitch use cases"). Right after an answer it can only mean "about that", so searching the library
    for the literal words ("sales pitch use cases" finds the sales-research use case) answers the wrong question.
    A message that names a subject ("a pitch for a retail bank", "an email about fraud detection") is not subjectless.
    """
    from src.conversation import deliverable_vocabulary as vocabulary
    text = (text or "").strip()
    words = re.findall(r"[a-z0-9']+", text.lower())
    if not words or len(words) > 12 or not vocabulary.detect_types(text):
        return False
    deliverable_words = {w for kind in vocabulary._load()["kinds"] for phrase in kind["words"]
                         for w in re.findall(r"[a-z0-9']+", phrase.lower())}
    return not [w for w in words if w not in _OWN_SUBJECT_FILLER and w not in deliverable_words]


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def _natural_refinement_constraint(kind: str, previous_words: int, strict: bool = False) -> str:
    """The same requests without the fixed layout: what the person asked for (shorter, simpler, longer, a pick) and nothing else imposed."""
    if kind == "shorter":
        target = max(25, int(previous_words * (0.25 if strict else 0.4)))
        return (
            f"Constraint: make it clearly SHORTER. Use at most {target} words in total (the previous answer had about {previous_words}). Keep the "
            "most important points, with the names, figures and technical terms that matter, and drop examples, lists of tools and qualifiers."
        )
    if kind == "analysis":
        return (
            "Constraint: ANSWER THE QUESTION DIRECTLY, in prose (one section, style \"paragraph\"). Open with your pick in one sentence, then give the "
            "reasons for it and how the others compare, in as much detail as the evidence supports. Base every point on what the evidence says about each "
            "item (effort, data needed, complexity, results). Where the evidence does not say, say so rather than guess. Do not list every item again."
        )
    if kind == "simpler":
        return ("Constraint: explain it in plain everyday language for someone non-technical. Short sentences; keep the key terms but explain each "
                "in a few words, and leave out detail that is not needed to understand it.")
    if kind == "longer":
        return (
            "Constraint: ELABORATE properly: roughly 2 to 3 times the previous length. Use ALL of the evidence provided (it now includes additional related "
            "sources) and give every concrete detail it states: what it is, the problem it addresses, how it works (the components and services, in order), "
            "what it needs and what it delivers. Facts stated in the evidence are level FACT. Reasoned explanation that builds on the evidence (how the "
            "pieces fit, what to consider, an example) is level DERIVED and must cite the chunk it builds on. Never invent customers, figures or "
            "capabilities the evidence does not support."
        )
    return ""


def refinement_constraint(kind: str, previous_words: int, strict: bool = False) -> str:
    """A concrete instruction the model can follow and the pipeline can check."""
    from src.config import cfg
    if cfg.ANSWER_STYLE != "legacy":
        return _natural_refinement_constraint(kind, previous_words, strict)
    if kind == "shorter":
        target = max(25, int(previous_words * (0.25 if strict else 0.4)))
        per_bullet = 12 if strict else 15
        return (
            f"Constraint: make it clearly SHORTER. Use at most {target} words in total (the previous answer had about "
            f"{previous_words}). One bullet per label, each a single sentence of at most {per_bullet} words. Keep only the "
            "most important point under each label and drop examples, lists of tools and qualifiers."
        )
    if kind == "analysis":
        return (
            "Constraint: ANSWER THE QUESTION DIRECTLY as a short paragraph (style \"paragraph\", one section, at most 110 words). "
            "Open with your pick in one sentence, then give the reason for it and a line on how the others compare. Base every "
            "point on what the evidence says about each item (effort, data needed, complexity, results). Where the evidence "
            "does not say, say so rather than guess. Do NOT list every item again, do NOT use the Challenge / Solution / "
            "Outcome layout, and do NOT start sentences with labels such as \"Solution:\" or \"Outcome:\"."
        )
    if kind == "simpler":
        return ("Constraint: explain it in plain everyday language for someone non-technical. Short sentences, no jargon "
                "(or explain it in a few words), same labelled bullets.")
    if kind == "longer":
        return (
            "Constraint: ELABORATE properly: roughly 2 to 3 times the previous length. Keep the Challenge / Solution / Outcome "
            "bullets and use ALL of the evidence provided (it now includes additional related sources), giving every concrete "
            "detail it states, but write the Solution as what it does for the customer's people (never a list of tools or services). Then add SEPARATE claims (each its own bullet, never inside another claim) labelled "
            "\"How it works:\" (what happens for the customer's people, step by step, in everyday words: what they see, decide and get; never which tool does what), "
            "\"What it takes:\" (what the customer needs to have ready, such as their data, their people and approvals, in everyday words; no list of cloud services) and "
            "\"In practice:\" (a short illustrative scenario about the customer's own people). Facts stated in the evidence are "
            "level FACT. Reasoned explanation that builds on the evidence (how the pieces fit, what to consider, an example) is "
            "level DERIVED and must cite the chunk it builds on. Never invent customers, figures or capabilities the evidence "
            "does not support."
        )
    return ""


def ordinal_reference(query: str):
    """Which item of the previous answer the user points at ("the second one" -> 2, "the last one" -> -1)."""
    m = _ORDINAL_RE.search(query or "")
    if not m:
        return None
    return _ORDINALS[m.group(1).lower()] if m.group(1) else int(m.group(3))


def section_for_ordinal(turn, index: int):
    """The section of `turn`'s answer that the ordinal points at, or None if there is no such item."""
    sections = [s for s in (getattr(getattr(turn, "grounded_response", None), "sections", None) or []) if s.claims]
    if not sections:
        return None
    pos = index - 1 if index > 0 else len(sections) + index
    if len(sections) == 1:
        # "more on the first one" after an answer with a single item (one idea, one use case) means that item
        return sections[0] if index in (1, -1) else None
    return sections[pos] if 0 <= pos < len(sections) else None


_ASKS_FOR_MORE_RE = re.compile(
    r"\b(more|detail|details|detailed|elaborate|expand|explain|describe|brief me|tell me|walk me through|"
    r"deep dive|dig into|about)\b", re.I)


_SMALL_WORDS = {"a", "an", "the", "and", "or", "for", "of", "in", "on", "to", "with", "by", "at", "from", "as", "is", "are"}


def _norm_words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


def section_for_mention(turn, query: str, require_verb: bool = True):
    """
    The section of `turn`'s answer that the user names ("brief me more about 'AI Sales Research Assistant for Telecom
    Sales'"), or None. The whole title has to appear in the request (at least two words), so a new question that merely
    shares a word with an earlier answer is never taken for a follow-up. `require_verb=False` is for a request that is
    already known to be about the last answer (for example a deck on it), where no "tell me more" wording is needed.
    """
    if require_verb and not _ASKS_FOR_MORE_RE.search(query or ""):
        return None
    asked = set(_norm_words(query).split())
    best, best_size = None, 0
    for section in (getattr(getattr(turn, "grounded_response", None), "sections", None) or []):
        # Every meaningful word of the title must be in the request, in any order and with any small words:
        # "Readmission and Care-Gap Risk Prediction" names the item "Care-Gap and Readmission Risk Prediction".
        words = [w for w in _norm_words(getattr(section, "label", "")).split() if w not in _SMALL_WORDS]
        if section.claims and len(words) >= 2 and all(w in asked for w in words) and len(words) > best_size:
            best, best_size = section, len(words)
    return best


def assistant_text_of(turn, limit: int = 600) -> str:
    """What the assistant said on `turn`, flattened to plain text (for context, not evidence)."""
    g = getattr(turn, "grounded_response", None)
    if not g or not getattr(g, "sections", None):
        return ""
    parts: List[str] = []
    for section in g.sections:
        for claim in section.claims:
            text = (claim.text or "").strip()
            if text:
                parts.append(text)
    flat = " ".join(parts)
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def previous_answer_turn(state) -> Optional[object]:
    """The latest turn that produced a real, evidence-grounded answer (not chat, refusal or clarification)."""
    for turn in reversed(getattr(state, "turns", []) or []):
        g = getattr(turn, "grounded_response", None)
        if (
            g is not None
            and getattr(g, "sections", None)
            and not getattr(g, "out_of_scope", False)
            and getattr(g, "intent", "") != "CHAT"
            and getattr(g, "chunk_ids_used", None)
        ):
            return turn
    return None


def asked_line(turn) -> str:
    """The question the assistant ended `turn` with, as one context line ("" when there was none), so it is not asked again."""
    follow_up = (getattr(getattr(turn, "grounded_response", None), "follow_up", "") or "").strip()
    return f"Assistant asked: {follow_up}" if follow_up else ""


def build_conversation_context(state, max_turns: int = 2, answer_chars: int = 450) -> str:
    """
    "User said / Assistant said" for the last few turns, oldest first. Empty when there is no history.
    Chat pleasantries are skipped: they say nothing about what the user is trying to do.
    """
    from src.config import cfg
    if cfg.CONVERSATION_MEMORY:       # one shared memory (pinned facts, earlier one-liners, recent turns) within a size budget
        from src.conversation.memory import conversation_memory
        return conversation_memory(state, budget_chars=cfg.CONVERSATION_MEMORY_CHARS, recent_turns=max(3, max_turns), answer_chars=max(700, answer_chars))
    lines: List[str] = []
    turns = [t for t in (getattr(state, "turns", []) or []) if assistant_text_of(t, 1)]
    for turn in turns[-max_turns:]:
        g = turn.grounded_response
        if getattr(g, "intent", "") == "CHAT":
            continue
        lines.append(f"User: {turn.user_query.strip()}")
        lines.append(f"Assistant: {assistant_text_of(turn, answer_chars)}")
        if asked_line(turn):
            lines.append(asked_line(turn))
    return "\n".join(lines)
