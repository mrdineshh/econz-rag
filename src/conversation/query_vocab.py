"""
src/conversation/query_vocab.py

The vocabulary a question is checked against: the industries and the product / solution names that the library itself holds. It is
loaded from the library (not typed into the code), so a newly added industry or product is understood after the next publish.

Spelling help for names, with RapidFuzz:
  - a word is changed only when it is NOT a word the library already uses, it is close to exactly one known name, the match is long
    enough to be trustworthy and only one edit away (a swapped, missing, extra or wrong letter);
  - a less certain match is never applied. It is handed on as a possible meaning ("did they mean X?"), and the model that reads the
    whole sentence confirms or rejects it from context.

Every change is recorded (what was written, what it became, how sure) so nothing is corrected silently.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from rapidfuzz import process
    from rapidfuzz.distance import DamerauLevenshtein
    AVAILABLE = True
except ImportError:                       # never expected (it is in requirements.txt), but a missing package must not break answering
    process = DamerauLevenshtein = None
    AVAILABLE = False

# (the spelling limits are settings: SPELLING_AUTO_MIN_LENGTH, SPELLING_AUTO_MAX_EDITS, SPELLING_HINT_MIN_LENGTH, SPELLING_HINT_MAX_EDITS,
#  SPELLING_MAX_PHRASE_WORDS; the stop-words are in language_data.json)
from src.config import cfg
from src.utils import language_data

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9&+'-]*")
_STOP = language_data.words("stopwords_spelling")


@dataclass
class Correction:
    original: str
    suggestion: str
    score: float               # 0-100, similarity to the known name
    edits: int
    kind: str                  # "industry" | "product" | "solution"
    applied: bool = False      # True only when it was safe to change the wording


@dataclass
class Vocabulary:
    terms: Dict[str, Tuple[str, str]] = field(default_factory=dict)     # lower-case name -> (name as written, kind)
    known_words: frozenset = frozenset()                                # every word the library uses; never "corrected"

    def __bool__(self) -> bool:
        return bool(self.terms)


def _words(text: str) -> List[str]:
    return _WORD.findall(text or "")


def build_vocabulary(industries: Iterable[str], titles: Iterable[str] = (), headings: Iterable[str] = ()) -> Vocabulary:
    """The vocabulary for these library names. Pure, so it can be tested without a library."""
    terms: Dict[str, Tuple[str, str]] = {}
    known: set = set()

    def add(name: str, kind: str, words_only_if_distinctive: bool = False) -> None:
        name = " ".join((name or "").split())
        if not name or len(name) < 3:
            return
        known.update(w.lower() for w in _words(name))
        if len(_words(name)) > cfg.SPELLING_MAX_PHRASE_WORDS:
            return
        terms.setdefault(name.lower(), (name, kind))

    for industry in industries:
        add(industry, "industry")
        # "Retail & E-commerce" is also asked for as "retail" or "ecommerce"
        for part in re.split(r"\s*[&/,]\s*", industry or ""):
            if part.strip() and part.strip().lower() != (industry or "").lower():
                add(part.strip().replace("-", ""), "industry")
    for title in titles:
        known.update(w.lower() for w in _words(title))
        add(title, "product")
        for word in _words(title):                                    # "Musubi" out of "Musubi One Pager"
            if len(word) >= cfg.SPELLING_AUTO_MIN_LENGTH - 1 and word.lower() not in _STOP and word[0].isupper():
                terms.setdefault(word.lower(), (word, "product"))
    for heading in headings:
        known.update(w.lower() for w in _words(heading))
        add(heading, "solution")
    # a name that is also a plain word the library uses everywhere is no name
    return Vocabulary(terms=terms, known_words=frozenset(known))


def _closest(word: str, vocab: Vocabulary) -> Optional[Correction]:
    """The single known name that `word` is one or two edits from, or None when there is none or it is not unique."""
    low = word.lower()
    if low in vocab.terms or low in vocab.known_words or low in _STOP or len(low) < cfg.SPELLING_HINT_MIN_LENGTH:
        return None
    # one plain word only: a name with punctuation ("IT/ITES") is matched exactly or not at all, never by closeness
    single = [t for t in vocab.terms if t.isalnum() and abs(len(t) - len(low)) <= cfg.SPELLING_HINT_MAX_EDITS and t[0] == low[0]]
    if not single:
        return None
    found = process.extract(low, single, scorer=DamerauLevenshtein.distance, limit=2)       # lowest distance first
    best, distance = found[0][0], found[0][1]
    if distance > cfg.SPELLING_HINT_MAX_EDITS:
        return None
    if len(found) > 1 and found[1][1] <= distance:
        return None                                                    # two names equally close: no way to tell which was meant
    name, kind = vocab.terms[best]
    score = round(100.0 * DamerauLevenshtein.normalized_similarity(low, best), 1)
    applied = distance <= cfg.SPELLING_AUTO_MAX_EDITS and len(low) >= cfg.SPELLING_AUTO_MIN_LENGTH
    return Correction(original=word, suggestion=name, score=score, edits=int(distance), kind=kind, applied=applied)


def check(text: str, vocab: Optional[Vocabulary] = None) -> List[Correction]:
    """Every word of `text` that looks like a misspelt library name: those safe to change (`applied`) and those only worth asking about."""
    if not AVAILABLE:
        return []                         # no spelling help without the package: the words are left exactly as written
    vocab = vocab if vocab is not None else get_vocabulary()
    if not vocab:
        return []
    found, seen = [], set()
    for word in _words(text):
        if word.lower() in seen:
            continue
        seen.add(word.lower())
        match = _closest(word, vocab)
        if match is not None:
            found.append(match)
    return found


def apply(text: str, corrections: Iterable[Correction]) -> str:
    """`text` with the safe corrections made (whole words only); the others are left exactly as the person wrote them."""
    out = text or ""
    for c in corrections:
        if c.applied:
            out = re.sub(rf"(?<![A-Za-z0-9]){re.escape(c.original)}(?![A-Za-z0-9])", c.suggestion, out)
    return out


def correct(text: str, vocab: Optional[Vocabulary] = None) -> Tuple[str, List[Correction]]:
    corrections = check(text, vocab)
    return apply(text, corrections), corrections


def mentions_a_library_name(text: str, vocab: Optional[Vocabulary] = None) -> bool:
    """Whether `text` contains, as whole words, the name of an industry or product that the library holds."""
    vocab = vocab if vocab is not None else get_vocabulary()
    low = (text or "").lower()
    return any(len(key) >= 4 and re.search(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])", low) for key in (vocab.terms if vocab else ()))


def hints_for_prompt(corrections: Iterable[Correction]) -> str:
    """The doubtful matches, worded for the model that reads the whole sentence (it confirms or rejects each one)."""
    lines = [f'- "{c.original}" may be a misspelling of the {c.kind} name "{c.suggestion}" ({c.score:.0f}% alike). '
             f"Use it only if it fits the sentence." for c in corrections if not c.applied]
    return "\n".join(lines)


# ── the live vocabulary ──────────────────────────────────────────────────────

_cache: Optional[Vocabulary] = None
_lock = threading.Lock()


def reset_cache() -> None:
    global _cache
    with _lock:
        _cache = None


def _from_library() -> Vocabulary:
    from src.ingestion.qdrant_indexer import get_shared_qdrant_client
    from src.retrieval.industry_loader import _collection_name

    client, offset = get_shared_qdrant_client(), None
    industries, titles, headings = set(), set(), set()
    while True:
        rows, offset = client.scroll(collection_name=_collection_name(), limit=1000, offset=offset,
                                     with_payload=["industry", "document_title", "section_heading_original"], with_vectors=False)
        for point in rows:
            p = point.payload or {}
            if p.get("industry"):
                industries.add(str(p["industry"]).strip())
            if p.get("document_title"):
                titles.add(str(p["document_title"]).strip())
            if p.get("section_heading_original"):
                headings.add(str(p["section_heading_original"]).strip())
        if offset is None:
            break
    return build_vocabulary(sorted(industries), sorted(titles), sorted(headings))


def get_vocabulary() -> Vocabulary:
    """The library's vocabulary (cached; rebuilt after a publish). Falls back to the known industry names if the library cannot be read."""
    global _cache
    with _lock:
        if _cache is not None:
            return _cache
    try:
        built = _from_library()
        with _lock:
            _cache = built
        print(f"[query_vocab] {len(built.terms)} names and {len(built.known_words)} words loaded from the library")
        return built
    except Exception as exc:
        print(f"[query_vocab] library not readable ({type(exc).__name__}); using the industry list only")
        try:
            from src.retrieval.industry_loader import live_industries
            return build_vocabulary(live_industries())
        except Exception:
            return Vocabulary()
