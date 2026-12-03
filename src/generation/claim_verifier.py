"""
src/generation/claim_verifier.py

One verification of every claim of an answer against the library text it cites. The response validator, the library-support measure and the
copy-guard retry all use it, so they can no longer disagree.

Why it exists: the copy guard asks the writer to put the source in its own words, and the checks that followed counted the words a claim shared
with its source. A faithful paraphrase shares few words, so the better the writer obeyed, the lower the "support" (a real list was refused as
composed, a FACT was demoted to DERIVED). Support is judged here by what the claim MEANS, and the things that must match exactly are checked
exactly.

For each claim, against ALL the chunks it cites (so a claim that draws on two documents is backed by the two together):

  1. Hard facts (no model): every number, product or company name, technical identifier and acronym the claim uses must appear in the cited text
     (an acronym is also accepted when its expansion does). One that appears nowhere in the evidence is a fabrication: the claim is blocked.
     Ordinary technical wording is not a "hard fact": only figures and names are.
  2. Meaning: the claim (and, for a long claim, each part of it) is compared with the passages of the cited chunks by embedding similarity.
     Backed, partly backed (between the two thresholds) or about something else (blocked).
  3. Contradiction: a claim that says what a passage says with the opposite polarity is blocked; evidence that disagrees with itself marks the
     claim as not settled instead of letting it pass as fact.
  4. A small model reads each surviving claim with the passages that back it (one batched call per answer) and says whether they entail it.
     Meaning-similarity cannot do this: measured on real library chunks, a faithful paraphrase scores 0.71-0.90, a same-topic claim the source
     does not state 0.60-0.79 and a CONTRADICTION 0.74-0.97 (the highest). Similarity finds the passages and blocks what is off-topic; it does
     not decide that a claim is backed. If the judge is unavailable the thresholds decide, and a claim not clearly backed is only ever
     demoted (FACT to DERIVED), never passed as fact.

When meaning cannot be measured (the embedding service is down, or the switch is off) the wording overlap is used for the support figure,
the hard-fact and contradiction checks still run, and a claim is never blocked on wording alone. Thresholds are settings (src/config.py), the
risky-phrase and word lists are in claim_rules.json.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

SUPPORTED, PARTIAL, UNSUPPORTED, CONTRADICTED = "SUPPORTED", "PARTIAL", "UNSUPPORTED", "CONTRADICTED"

_RULES_PATH = Path(__file__).resolve().parent / "claim_rules.json"
_lock = threading.Lock()
_cache: Dict[str, Any] = {}


def rules() -> Dict[str, Any]:
    """claim_rules.json, read again when it changes. A broken file is an error: guessing what to block would be worse."""
    path = Path(os.environ.get("CLAIM_RULES_PATH") or _RULES_PATH)
    try:
        stamp = (str(path), path.stat().st_mtime_ns)
    except OSError as exc:
        raise RuntimeError(f"claim rules could not be read from {path}: {exc}") from exc
    with _lock:
        if _cache.get("stamp") != stamp:
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
            except ValueError as exc:
                raise RuntimeError(f"claim rules could not be read from {path}: {exc}") from exc
            labels = "|".join(re.escape(w) for w in data.get("claim_labels", []))
            skip = "|".join(re.escape(w) for w in data.get("not_a_statement_labels", []))
            _cache.update(
                stamp=stamp, data=data,
                label=re.compile(rf"^\s*({labels})\s*:\s*", re.I) if labels else None,
                skip=re.compile(rf"^\s*({skip})\s*:", re.I) if skip else None,
                forbidden=[re.compile(p, re.I) for p in data.get("forbidden_phrases", [])],
                entities=[re.compile(p, re.I) for p in data.get("unsupported_entity_patterns", [])],
                negation=frozenset(w.lower() for w in data.get("negation_words", [])),
                splitters=[s for s in data.get("fragment_splitters", [])],
            )
        return _cache


def strip_label(text: str) -> str:
    """The claim without its leading "Challenge:" / "Solution:" style label (a label is layout, not a statement)."""
    label = rules()["label"]
    return label.sub("", text or "", count=1) if label else (text or "")


def is_statement(text: str) -> bool:
    """False for a line that recommends or hedges ("Next step: ...") instead of stating what the library says."""
    skip = rules()["skip"]
    return not (skip and skip.match(text or ""))


def forbidden_phrases(text: str) -> List[str]:
    return [m.group(0) for p in rules()["forbidden"] for m in [p.search(text or "")] if m]


def entity_mentions(text: str) -> List[str]:
    return [m.group(0) for p in rules()["entities"] for m in [p.search(text or "")] if m]


# ── text helpers ──────────────────────────────────────────────────────────────────

def _norm(text: str) -> str:
    t = (text or "").lower().replace("’", "'")
    t = re.sub(r"\s*(?:per\s?cent|percent|pct)\b", "%", t)
    return t.replace("'", "")


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", _norm(text))


def _light_stem(word: str) -> str:
    for suffix in ("ations", "ation", "ingly", "ings", "ing", "ied", "ies", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[:-len(suffix)]
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def _content_words(text: str) -> set:
    stop = _stopwords()
    neg = rules()["negation"]
    return {_light_stem(w) for w in _tokens(text) if w not in stop and w not in neg and len(w) > 2}


def _stopwords() -> frozenset:
    return frozenset(w.lower() for w in rules()["data"].get("lexical_stopwords", []))


def is_negated(text: str) -> bool:
    """Whether the statement is negative: an odd number of negation words ("not", "without", "cannot", "doesn't"...)."""
    neg = rules()["negation"]
    return sum(1 for w in _tokens(text) if w in neg) % 2 == 1


def overlap(a: str, b: str) -> float:
    """Share of a's content words (stemmed, negations ignored) that b also has."""
    wa = _content_words(a)
    return len(wa & _content_words(b)) / len(wa) if wa else 0.0


# ── hard facts: numbers, names, identifiers, acronyms ─────────────────────────────

_NUMBER = re.compile(r"(?<![A-Za-z0-9])\$?(\d[\d,]*(?:\.\d+)?)\s?(%|x(?![a-z])|k(?![a-z])|m(?![a-z])|bn(?![a-z]))?")
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*")


def _numbers(text: str) -> List[Tuple[str, str]]:
    return [(m.group(1).replace(",", "").rstrip(".").lstrip("0") or "0", m.group(2) or "") for m in _NUMBER.finditer(_norm(text))]


@dataclass
class Specifics:
    numbers: List[Tuple[str, str]] = field(default_factory=list)
    names: List[str] = field(default_factory=list)          # product / company names and technical identifiers (must be in the cited text)
    acronyms: List[str] = field(default_factory=list)


def specifics(text: str) -> Specifics:
    """The figures and names a claim uses. Ordinary words (including technical ones written in lower case) are not specifics."""
    body = strip_label(text)
    out = Specifics(numbers=_numbers(body))
    ignore = {w.lower() for w in rules()["data"].get("ignore_capitalised", [])}
    for m in _WORD.finditer(body):
        word = m.group(0)
        prefix = body[:m.start()].rstrip(" \"'(*_-•")
        sentence_start = prefix == "" or prefix[-1] in ".!?:;\n"
        if word.isupper() and len(word) >= 2 and re.search(r"[A-Z]", word):
            (out.acronyms if not re.search(r"\d", word) else out.names).append(word)
        elif re.search(r"[a-z][A-Z]", word) or (re.search(r"[A-Za-z]", word) and re.search(r"\d", word)):
            out.names.append(word)                                                  # BigQuery, GenAI, k8s
        elif word[0].isupper() and len(word) >= 3 and not sentence_start and word.lower() not in ignore:
            out.names.append(word)
    out.names = list(dict.fromkeys(out.names))
    out.acronyms = list(dict.fromkeys(out.acronyms))
    return out


def _stem_token(token: str) -> str:
    return token[:-1] if len(token) > 3 and token.endswith("s") else token


def _expansion_in(acronym: str, tokens: List[str]) -> bool:
    """Whether the acronym is spelled out in the text: consecutive words whose initials make it ("artificial intelligence" -> AI)."""
    letters = acronym.lower()
    joiners = {w.lower() for w in rules()["data"].get("expansion_connectives", [])}
    for i in range(len(tokens)):
        j, got = i, ""
        while j < len(tokens) and len(got) < len(letters):
            if tokens[j] not in joiners or j == i:
                got += tokens[j][0]
            j += 1
        if got == letters and j - i >= len(letters):
            return True
    return False


def missing_specifics(claim: str, cited_text: str, package_text: str = "") -> Dict[str, List[str]]:
    """
    What the claim states that its cited text does not.
      hard: figures that are not in the cited text; names and acronyms that are not anywhere in the evidence (an acronym also counts as
            present when its expansion is);
      soft: names and acronyms that are in the evidence but not in the chunk cited (a citation to check, not a fabrication).
    """
    spec = specifics(claim)
    cited_tokens = _tokens(cited_text)
    cited_set = {_stem_token(t) for t in cited_tokens}
    package_tokens = _tokens(package_text) if package_text else cited_tokens
    package_set = {_stem_token(t) for t in package_tokens}
    have: Dict[str, set] = {}
    for core, suffix in _numbers(cited_text):
        have.setdefault(core, set()).add(suffix)
    hard: List[str] = []
    soft: List[str] = []
    for core, suffix in spec.numbers:
        if core not in have or (suffix and suffix not in have[core]):
            hard.append(f"{core}{suffix}")
    for name in spec.names:
        parts = _tokens(name)
        if all(_stem_token(p) in cited_set for p in parts):
            continue
        # A name found elsewhere in the evidence is a citation to check (the judge reads the claim against the cited passages), not a
        # fabrication: "Google Cloud" for a chunk that says "BigQuery". One found nowhere in the evidence was invented.
        (soft if all(_stem_token(p) in package_set for p in parts) else hard).append(name)
    for acr in spec.acronyms:
        key = _stem_token(acr.lower())
        if key in cited_set or _expansion_in(acr, cited_tokens):
            continue
        if key in package_set or _expansion_in(acr, package_tokens):
            soft.append(acr)
        else:
            hard.append(acr)
    return {"hard": list(dict.fromkeys(hard)), "soft": list(dict.fromkeys(soft))}


# ── passages and parts ────────────────────────────────────────────────────────────

def passages(text: str, max_chars: int, limit: int) -> List[str]:
    """The sentences of a chunk and each pair of neighbouring sentences: what a claim is compared with."""
    pieces = [p.strip(" -•*\t") for p in re.split(r"(?<=[.!?])\s+|\n+", text or "")]
    sentences = [p for p in pieces if len(p.split()) >= 3]
    out = list(sentences)
    out += [f"{a} {b}" for a, b in zip(sentences, sentences[1:])]
    if not out and (text or "").strip():
        out = [text.strip()]
    return [p[:max_chars] for p in out[:limit]]


def parts_of(claim: str, min_words: int) -> List[str]:
    """A long claim cut into its parts ("X and Y", ", while Z"), so each can be backed by a different chunk. Short parts are not cut off."""
    claim = " ".join(strip_label(claim).split())
    if len(claim.split()) < min_words:
        return [claim]
    pieces = [claim]
    for splitter in rules()["splitters"]:
        nxt: List[str] = []
        for piece in pieces:
            nxt.extend(re.split(re.escape(splitter), piece, flags=re.I))
        pieces = nxt
    pieces = [p.strip(" ,;.") for p in pieces]
    merged: List[str] = []
    for p in pieces:                              # a part with fewer than 3 content words is joined to its neighbour
        if merged and len(_content_words(p)) < 3:
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    if len(merged) > 1 and len(_content_words(merged[0])) < 3:
        merged = [f"{merged[0]} {merged[1]}"] + merged[2:]
    return [m for m in merged if m] or [claim]


# ── embeddings ────────────────────────────────────────────────────────────────────

Embedder = Callable[[List[str]], List[List[float]]]
_down_until = 0.0


def default_embedder(texts: List[str]) -> List[List[float]]:
    """The embedding model the library was indexed with (cached per text). Raises when the service fails: the verifier then falls back."""
    from src.config import cfg
    from src.retrieval.query_embedder import embed_query_texts
    out: List[List[float]] = []
    for i in range(0, len(texts), max(1, cfg.CLAIM_EMBED_BATCH)):
        out.extend(embed_query_texts(texts[i:i + cfg.CLAIM_EMBED_BATCH]))
    return out


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _embed(texts: List[str], embedder: Optional[Embedder]) -> Optional[Dict[str, List[float]]]:
    """text -> vector, or None when meaning cannot be measured (switched off, or the service failed lately)."""
    global _down_until
    from src.config import cfg
    if embedder is None:
        if not cfg.CLAIM_VERIFY_SEMANTIC or time.time() < _down_until:
            return None
        embedder = default_embedder
    unique = list(dict.fromkeys(t for t in texts if t))
    if not unique:
        return {}
    try:
        vectors = embedder(unique)
        if len(vectors) != len(unique):
            raise ValueError("wrong number of vectors")
        return dict(zip(unique, vectors))
    except Exception as exc:  # noqa: BLE001 — a failed measurement must never stop an answer
        print(f"[claim_verifier] meaning could not be measured ({type(exc).__name__}: {str(exc)[:120]}); wording is used for now")
        if embedder is default_embedder:
            _down_until = time.time() + cfg.CLAIM_DOWN_SECONDS
        return None


# ── the verdict ───────────────────────────────────────────────────────────────────

@dataclass
class Verdict:
    status: str = PARTIAL
    support: float = 0.0                      # 0 to 1: how well the cited text backs the claim (0 when blocked)
    similarity: Optional[float] = None        # best meaning-similarity (None when measured by wording)
    method: str = "lexical"                   # "semantic" | "lexical" | "judge" | "none"
    reasons: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)          # figures / names not in the cited text
    conflicts: List[str] = field(default_factory=list)        # chunks whose passages disagree about this claim
    backing: List[str] = field(default_factory=list)          # cited chunks that actually back a part of the claim

    @property
    def blocked(self) -> bool:
        return self.status in (UNSUPPORTED, CONTRADICTED)

    @property
    def note(self) -> str:
        return "; ".join(self.reasons)


@dataclass
class _Prepared:
    index: int
    body: str
    cited: List[Any]
    verdict: Verdict
    kind: str = "stated"                                 # "stated" (a FACT) or "inference" (DERIVED: may go beyond its source, not against it)
    parts: List[str] = field(default_factory=list)
    best: Optional[Tuple[float, str, str]] = None       # (similarity, chunk id, passage) of the whole claim
    evidence: List[str] = field(default_factory=list)   # the passages shown to the judge: the closest one for each part of the claim
    suspect: bool = False


def _item_text(item: Any) -> str:
    """What a chunk says, including the title and industry the reader is shown with it."""
    return " ".join(str(getattr(item, a, "") or "") for a in ("content", "document_title", "industry", "section"))


def verify_claims(claims: Sequence[Tuple[Any, ...]], items: Iterable[Any], *, embedder: Optional[Embedder] = None,
                  judge: Optional[Callable[[List[Dict[str, Any]]], List[str]]] = None, use_judge: bool = True) -> List[Verdict]:
    """A Verdict for each (claim text, cited chunk ids[, kind]) in order; kind is "inference" for a DERIVED claim. Never raises.
    `use_judge=False` measures by the numbers only (exact facts and closeness in meaning): for a comparison of two drafts, where a model call per draft is not worth it."""
    from src.config import cfg
    items = list(items or [])
    by_id = {getattr(i, "chunk_id", None): i for i in items}
    package_text = " ".join(_item_text(i) for i in items)
    prepared: List[_Prepared] = []
    for index, entry in enumerate(claims):
        text, ids = entry[0], entry[1]
        body = " ".join(strip_label(text).split())
        cited = [by_id[c] for c in (ids or []) if c in by_id]
        verdict = Verdict()
        pre = _Prepared(index=index, body=body, cited=cited, verdict=verdict, kind=(entry[2] if len(entry) > 2 else "stated"))
        prepared.append(pre)
        if not body or not cited:
            verdict.status, verdict.method = UNSUPPORTED, "none"
            verdict.reasons.append("cites no chunk of the evidence")
            continue
        found = missing_specifics(body, " ".join(_item_text(c) for c in cited), package_text)
        if found["hard"]:
            verdict.status, verdict.method, verdict.missing = UNSUPPORTED, "none", found["hard"]
            verdict.reasons.append("not in the cited text: " + ", ".join(found["hard"]))
        elif found["soft"]:
            verdict.reasons.append("named in the evidence but not in the chunk cited: " + ", ".join(found["soft"]))

    open_ones = [p for p in prepared if p.verdict.status == PARTIAL and p.cited and p.body]
    window_cache: Dict[str, List[str]] = {}

    def windows_of(item: Any) -> List[str]:
        key = str(getattr(item, "chunk_id", id(item)))
        if key not in window_cache:
            window_cache[key] = passages(getattr(item, "content", "") or "", cfg.CLAIM_WINDOW_MAX_CHARS, cfg.CLAIM_WINDOW_MAX_PER_CHUNK)
        return window_cache[key]

    texts: List[str] = []
    for p in open_ones:
        p.parts = parts_of(p.body, cfg.CLAIM_FRAGMENT_MIN_WORDS)
        texts += [p.body] + (p.parts if len(p.parts) > 1 else [])
        for c in p.cited:
            texts += windows_of(c)
    vectors = _embed(texts, embedder) if open_ones else None

    for p in open_ones:
        if vectors is None:
            _lexical(p, windows_of)
        else:
            _semantic(p, vectors, windows_of)

    # a small model settles what the numbers could not
    # (CLAIM_JUDGE_SCOPE=uncertain: a claim the numbers already settled as backed - exact facts present, close in meaning to its source - is not sent to the
    # judge: it could not block it anyway (two signals must agree) and every answer paid for a judge call per batch. "all" restores the earlier scope.)
    uncertain = [p for p in prepared if p.cited and p.body and not p.verdict.blocked and not p.verdict.conflicts
                 and (cfg.CLAIM_JUDGE_SCOPE == "all" or p.verdict.status != SUPPORTED)]
    use_judge = use_judge and (judge is not None or (vectors is not None and cfg.CLAIM_VERIFY_JUDGE))
    if uncertain and use_judge:
        size = max(1, cfg.CLAIM_JUDGE_MAX_CLAIMS)
        for start in range(0, min(len(uncertain), size * cfg.CLAIM_JUDGE_MAX_CALLS), size):      # batches, so a long answer is judged whole
            _settle(uncertain[start:start + size], judge or default_judge, windows_of)
    for p in prepared:
        if p.suspect and not p.verdict.blocked:          # suspected of contradicting its source and nothing settled it: not passed as backed
            p.verdict.status = PARTIAL
            p.verdict.support = min(p.verdict.support, 0.5)
            p.verdict.reasons.append("may contradict its source; not settled")
    return [p.verdict for p in prepared]


def summarize(verdicts: Sequence[Verdict]) -> Tuple[int, float, bool]:
    """
    (how many claims are blocked, mean support, whether support was measured by meaning) of a set of verdicts: what two versions of an
    answer are compared by. Support by wording rates a faithful rewording below a copy, so it must not be compared between versions.
    """
    if not verdicts:
        return 0, 0.0, True
    by_meaning = all(v.method in ("semantic", "judge", "none") for v in verdicts)
    return sum(1 for v in verdicts if v.blocked), sum(v.support for v in verdicts) / len(verdicts), by_meaning


def _lex_sim(a: str, b: str) -> float:
    return overlap(a, b)


def _passage_polarity_checks(p: _Prepared, windows_of: Callable[[Any], List[str]], sim: Callable[[str, str], float]) -> None:
    """Contradiction with the closest passage, and disagreement between the cited chunks themselves."""
    from src.config import cfg
    v = p.verdict
    per_chunk: List[Tuple[str, str, float]] = []
    for c in p.cited:
        best = max(((sim(p.body, w), w) for w in windows_of(c)), default=(0.0, ""), key=lambda t: t[0])
        per_chunk.append((str(c.chunk_id), best[1], best[0]))
    if not per_chunk:
        return
    chunk_id, passage, score = max(per_chunk, key=lambda t: t[2])
    related = cfg.CLAIM_SIM_RELATED if v.method == "semantic" else cfg.CLAIM_LEXICAL_SUPPORTED
    claim_neg = is_negated(p.body)
    if score >= related and passage and is_negated(passage) != claim_neg:
        if overlap(p.body, passage) >= cfg.CLAIM_CONTRADICTION_OVERLAP:
            v.status, v.support = CONTRADICTED, 0.0
            v.reasons.append(f"says the opposite of {chunk_id}: \"{passage[:120]}\"")
            return
        p.suspect = True
    agreeing = [(cid, pas) for cid, pas, s in per_chunk if s >= related and pas]
    if len(agreeing) >= 2:
        polarities = {is_negated(pas) for _, pas in agreeing}
        if len(polarities) == 2:
            v.conflicts = [cid for cid, _ in agreeing]
            v.status = PARTIAL
            v.support = min(v.support, 0.5)
            v.reasons.append("the cited sources disagree: " + ", ".join(v.conflicts))


def _semantic(p: _Prepared, vec: Dict[str, List[float]], windows_of: Callable[[Any], List[str]]) -> None:
    from src.config import cfg
    v = p.verdict
    v.method = "semantic"

    def best_for(text: str) -> Tuple[float, str, str]:
        out = (0.0, "", "")
        for c in p.cited:
            for w in windows_of(c):
                s = _cosine(vec[text], vec[w]) if text in vec and w in vec else 0.0
                if s > out[0]:
                    out = (s, str(c.chunk_id), w)
        return out

    whole = best_for(p.body)
    p.best = whole
    backing = {whole[1]} if whole[1] else set()
    sim = whole[0]
    p.evidence = [whole[2]] if whole[2] else []
    high, low = cfg.CLAIM_SIM_SUPPORTED, cfg.CLAIM_SIM_RELATED
    if len(p.parts) > 1:
        # each part must be backed, by whichever of the cited chunks says it (a claim drawing on two documents). The whole claim only has to
        # be about its sources; a part that is not backed leaves it partly backed.
        bests = [best_for(part) for part in p.parts]
        p.evidence = list(dict.fromkeys([b[2] for b in bests if b[2]] + p.evidence))
        backing = {b[1] for b in bests if b[1]} | backing
        if whole[0] >= low:
            # (the whole claim scores lower against any ONE passage when it draws on two chunks, so it is the parts that decide)
            sim = max(low, min(b[0] for b in bests))                    # a part that is not backed leaves the claim partly backed, not off-topic
    v.similarity, v.backing = round(sim, 4), sorted(backing)
    if sim >= high:
        v.status, v.support = SUPPORTED, 1.0
    elif sim >= low:
        v.status, v.support = PARTIAL, round(max(0.0, (sim - low) / (high - low)), 3)
        v.reasons.append(f"only partly backed by its source (similarity {sim:.2f})")
    else:
        v.status, v.support = UNSUPPORTED, 0.0
        v.reasons.append(f"not backed by what it cites (similarity {sim:.2f}); it is about something else")
    if v.status != UNSUPPORTED:
        _passage_polarity_checks(p, windows_of, lambda a, b: _cosine(vec[a], vec[b]) if a in vec and b in vec else 0.0)


def _lexical(p: _Prepared, windows_of: Callable[[Any], List[str]]) -> None:
    """Meaning could not be measured: support by wording. Never blocks on wording alone (a faithful paraphrase shares few words)."""
    from src.config import cfg
    from src.generation.library_support import claim_support
    v = p.verdict
    v.method = "lexical"
    cited_text = " ".join(getattr(c, "content", "") or "" for c in p.cited)
    v.support = round(claim_support(p.body, cited_text), 3)
    v.similarity = None
    v.status = SUPPORTED if v.support >= cfg.CLAIM_LEXICAL_SUPPORTED else PARTIAL
    v.backing = [str(c.chunk_id) for c in p.cited]
    p.parts = p.parts or [p.body]
    p.evidence = [max((w for c in p.cited for w in windows_of(c)), key=lambda w: overlap(part, w), default="") for part in p.parts]
    p.evidence = [e for e in dict.fromkeys(p.evidence) if e]
    _passage_polarity_checks(p, windows_of, _lex_sim)


# ── the judge ─────────────────────────────────────────────────────────────────────

_JUDGE_PROMPT = (
    "You check claims against evidence for a sales assistant that must state only what its library says. For each item, say whether the "
    "SOURCES it lists back the CLAIM:\n"
    "- entailed: everything the claim says is in the sources, in the same or different words. Summarising, combining passages, changing the "
    "order or the voice, and using a stronger or weaker everyday word for the same thing (\"cut\" for \"reduction\") are all fine;\n"
    "- partial: the main point is in the sources, but a detail the claim adds is not;\n"
    "- unsupported: the main point itself is not in the sources, or the claim names a capability, action, figure, name, effect or benefit that "
    "the sources never mention (it may be about the same topic, and still be unsupported);\n"
    "- contradicted: the sources say the opposite, or a different figure or fact.\n"
    "An item of KIND stated must be said by the sources. An item of KIND inference may restate what the sources mean for a user, but every "
    "action, capability, effect, benefit or saving it mentions must itself be in the sources, or be their plain meaning; \"likely\", \"can\" "
    "or \"will help\" do not make an unstated effect acceptable. Example: sources \"Alerts are sent when a machine overheats.\" support "
    "\"Operators are warned about overheating machines\" (entailed) but not \"Operators avoid costly breakdowns\" or \"Plants lower their "
    "labour costs\" (unsupported: breakdowns, costs and labour are not in the sources). "
    "A passage that describes a problem (\"requests get missed\") does not contradict a claim about the outcome of the solution that fixes it "
    "(\"requests are no longer missed\"): read the whole source. "
    "Technical terms are fine when the sources cover the idea. Never use knowledge outside the sources. "
    "Output ONLY JSON: {\"verdicts\": [\"entailed|partial|unsupported|contradicted\", ...]} with one entry per item, in order."
)


def default_judge(requests: List[Dict[str, Any]]) -> List[str]:
    """One small-model call for all the uncertain claims of an answer. Raises on failure (the caller keeps the claims as not settled)."""
    from src.config import cfg
    from src.utils.gemini_client import get_vertex_client
    labels: Dict[str, str] = {}
    for r in requests:                                           # each source text is sent once and referred to by label
        for e in r["evidence"]:
            labels.setdefault(e, f"S{len(labels) + 1}")
    sources = "\n\n".join(f"[{label}]\n{text}" for text, label in labels.items())
    body = (f"SOURCES:\n{sources}\n\nITEMS:\n" + "\n\n".join(
        f"ITEM {i + 1} (KIND {r.get('kind', 'stated')}, evidence: {', '.join(labels[e] for e in r['evidence'])})\nCLAIM: {r['claim']}"
        for i, r in enumerate(requests)))
    response = get_vertex_client().models.generate_content(
        model=cfg.CLAIM_JUDGE_MODEL, contents=body,
        config={"system_instruction": _JUDGE_PROMPT, "response_mime_type": "application/json", "temperature": 0,
                "http_options": {"timeout": cfg.CLAIM_JUDGE_TIMEOUT_MS}})
    data = json.loads(response.text or "{}")
    return [str(v).strip().lower() for v in data.get("verdicts", [])]


def _settle(items: List[_Prepared], judge: Callable[[List[Dict[str, Any]]], List[str]], windows_of: Callable[[Any], List[str]]) -> None:
    from src.config import cfg
    requests = []
    for p in items:
        # The judge reads the WHOLE cited chunks, not only the closest passages: the closest passage can be the problem a solution answers
        # ("requests get missed") when the claim states the outcome ("requests are no longer missed"), and it would call that a contradiction.
        shown = [(getattr(c, "content", "") or "")[:cfg.CLAIM_JUDGE_CHUNK_CHARS] for c in p.cited if (getattr(c, "content", "") or "").strip()]
        requests.append({"claim": p.body, "kind": p.kind, "evidence": shown or list(p.evidence)})
    try:
        answers = judge(requests)
        if len(answers) != len(items):
            raise ValueError("wrong number of verdicts")
    except Exception as exc:  # noqa: BLE001 — unsettled claims stay as they are (partly backed), never silently supported
        print(f"[claim_verifier] judge unavailable ({type(exc).__name__}: {str(exc)[:120]}); uncertain claims stay unsettled")
        return
    for p, answer in zip(items, answers):
        v = p.verdict
        if v.conflicts:
            continue
        if answer != "entailed":
            print(f"[claim_verifier] judge: {answer} | {p.kind} | {p.body[:110]!r} | sources {[str(c.chunk_id) for c in p.cited]}")
        v.method = "judge"
        p.suspect = False
        if answer == "entailed":
            v.status, v.support = SUPPORTED, 1.0
            v.reasons = [r for r in v.reasons if "partly backed" not in r and "contradict" not in r]
        elif answer == "contradicted":
            v.status, v.support = CONTRADICTED, 0.0
            v.reasons.append("the evidence says otherwise")
        elif answer == "unsupported":
            if (v.similarity or 0.0) >= cfg.CLAIM_SIM_SUPPORTED:
                # Two independent signals must agree to block: the judge doubts it, but it is as close in meaning to its source as a faithful
                # paraphrase (measured: same-topic claims the sources do not state reach 0.79 at most). It stays, as reasoning, not as fact.
                v.status, v.support = PARTIAL, 0.4
                v.reasons.append("the judge doubts the wording, but it is close in meaning to its source")
            else:
                v.status, v.support = UNSUPPORTED, 0.0
                v.reasons.append("the evidence does not say this")
        else:
            v.status, v.support = PARTIAL, min(max(v.support, 0.3), 0.6)
