"""
src/retrieval/relevance.py

Which retrieved chunks reach the answer.

The old rule was "take the top N". With nothing relevant in the library, the top N are simply the least bad, and every later step had to
find that out. Here each candidate chunk is scored against what the person ASKED (their own words) and what it MEANS (the understood
need), by a model built to judge relevance (a cross-encoder: Google's semantic ranker, or a local one), and is kept or dropped by thresholds
that come from settings (src/config.py, RELEVANCE_*) and are measured, not guessed (scripts/calibrate_relevance.py).

Protections, so useful evidence is not lost for wording alone:
  - a chunk that names an entity the question names (a product, an industry) is kept;
  - a chunk the first-stage search (vector + keyword) ranked among its best, and that reaches a lower "supporting" score, is kept;
  - a chunk from the same document as a relevant chunk gets a small context bonus;
  - for a question with several parts, the best chunk for each part is kept when it is relevant enough, and a part with none is reported;
  - with diversity on (RELEVANCE_DIVERSITY above 0): the best relevant chunk for each named entity is placed first, and the rest are ordered so
    that a chunk repeating what an already chosen one says (the same section, the same document) yields to evidence from another document. It
    never changes how many chunks are chosen: only which, and in what order (the order is the priority the context step packs by). Similar text in
    DIFFERENT documents is corroboration, not redundancy, and is not penalised.

Nothing here is fixed in the code: scorer, thresholds, weights and limits are all settings. If the scorer cannot run, a keyword-overlap scorer
takes over, the absolute thresholds (calibrated for the first scorer) are not applied, and the change is recorded. Every chunk keeps its source
metadata; its scores and the reason it was kept or dropped are written to `score_detail`, and a summary is returned for the trace.
"""
from __future__ import annotations

import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence


def _setting(name: str):
    """A field whose default is the configured value (read when the Settings are made), so no number is repeated here."""
    def _read():
        from src.config import cfg
        return getattr(cfg, name)
    return field(default_factory=_read)


@dataclass(frozen=True)
class Settings:
    """Every limit used below. The defaults are the configured values (src/config.py, RELEVANCE_*); tests and calibration pass their own."""
    min_score: float = _setting("RELEVANCE_MIN_SCORE")
    relative_floor: float = _setting("RELEVANCE_RELATIVE_FLOOR")
    min_keep: int = _setting("RELEVANCE_MIN_KEEP")
    max_keep: int = _setting("RELEVANCE_MAX_KEEP")
    candidates: int = _setting("RELEVANCE_CANDIDATES")
    w_question: float = _setting("RELEVANCE_WEIGHT_QUESTION")
    w_intent: float = _setting("RELEVANCE_WEIGHT_INTENT")
    entity_bonus: float = _setting("RELEVANCE_ENTITY_BONUS")
    context_bonus: float = _setting("RELEVANCE_CONTEXT_BONUS")
    support_rank: int = _setting("RELEVANCE_SUPPORT_RANK")
    support_min: float = _setting("RELEVANCE_SUPPORT_MIN_SCORE")
    part_min: float = _setting("RELEVANCE_PART_MIN_SCORE")
    max_parts: int = _setting("RELEVANCE_MAX_PARTS")
    diversity: float = _setting("RELEVANCE_DIVERSITY")
    diversity_same_document: float = _setting("RELEVANCE_DIVERSITY_SAME_DOCUMENT")

    @classmethod
    def from_config(cls, config: Any = None) -> "Settings":
        if config is None:
            from src.config import cfg as config
        return cls(
            min_score=config.RELEVANCE_MIN_SCORE, relative_floor=config.RELEVANCE_RELATIVE_FLOOR, min_keep=config.RELEVANCE_MIN_KEEP,
            max_keep=config.RELEVANCE_MAX_KEEP, candidates=config.RELEVANCE_CANDIDATES, w_question=config.RELEVANCE_WEIGHT_QUESTION,
            w_intent=config.RELEVANCE_WEIGHT_INTENT, entity_bonus=config.RELEVANCE_ENTITY_BONUS, context_bonus=config.RELEVANCE_CONTEXT_BONUS,
            support_rank=config.RELEVANCE_SUPPORT_RANK, support_min=config.RELEVANCE_SUPPORT_MIN_SCORE, part_min=config.RELEVANCE_PART_MIN_SCORE,
            max_parts=config.RELEVANCE_MAX_PARTS, diversity=config.RELEVANCE_DIVERSITY,
            diversity_same_document=config.RELEVANCE_DIVERSITY_SAME_DOCUMENT)

    def as_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


# ── scorers: a relevance score from 0 to 1 for one reference text against each chunk ─────────────────────────────────────────────

_WORD = re.compile(r"[a-z0-9]+")


def _chunk_text(item: Dict[str, Any]) -> str:
    return " ".join(str(p) for p in (item.get("document_title"), item.get("section"), item.get("content")) if p)


class LexicalScorer:
    """Share of the reference's meaningful words that the chunk contains. Crude, needs nothing, used when the model scorer cannot run."""
    name = "lexical"

    def score(self, reference: str, items: List[Dict[str, Any]]) -> List[float]:
        from src.retrieval.lexical import tokenize
        wanted = set(tokenize(reference))
        if not wanted:
            return [0.0] * len(items)
        return [len(wanted & set(tokenize(_chunk_text(item)))) / len(wanted) for item in items]


class VertexScorer:
    """Google's semantic ranker (Discovery Engine Ranking API): a cross-encoder built only to say how relevant a passage is to a query."""
    name = "vertex"

    def __init__(self, reranker: Any):
        self._reranker = reranker

    def score(self, reference: str, items: List[Dict[str, Any]]) -> List[float]:
        client = self._reranker._get_client()
        if client is None:
            raise RuntimeError("the Ranking API client is not available")
        by_index = self._reranker._scores(client, reference, items)         # raw 0-1 scores, keyed by position
        if len(by_index) != len(items):
            raise ValueError(f"the API scored {len(by_index)} of {len(items)} passages")
        return [float(by_index[str(n)]) for n in range(len(items))]


class CrossEncoderScorer:
    """A local cross-encoder (sentence-transformers). Its raw output is squashed to 0-1."""
    name = "cross"

    def __init__(self, reranker: Any):
        self._reranker = reranker

    def score(self, reference: str, items: List[Dict[str, Any]]) -> List[float]:
        model = self._reranker._get_model()
        if model is None:
            raise RuntimeError("the cross-encoder model is not available")
        raw = model.predict([(reference, _chunk_text(item)) for item in items], show_progress_bar=False)
        return [1.0 / (1.0 + math.exp(-float(r))) for r in raw]


def make_scorer(config: Any = None) -> Any:
    """The scorer the settings ask for. "auto" follows the reranker the service runs with."""
    if config is None:
        from src.config import cfg as config
    from src.retrieval import reranker as rr
    wanted = config.RELEVANCE_SCORER
    if wanted == "auto":
        wanted = {"vertex": "vertex", "cross": "cross", "cross_encoder": "cross"}.get(config.RERANKER, "lexical")
    if wanted == "vertex":
        return VertexScorer(rr._shared_vertex(rr.HybridReranker(), config))
    if wanted == "cross":
        return CrossEncoderScorer(rr.CrossEncoderReranker(model_name=config.CROSS_ENCODER_MODEL))
    return LexicalScorer()


# ── selection ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

@dataclass
class Selection:
    items: List[Dict[str, Any]]                                     # the chosen chunks, most relevant first
    dropped: List[Dict[str, Any]] = field(default_factory=list)     # {chunk_id, document_id, relevance, reason}
    summary: Dict[str, Any] = field(default_factory=dict)


def _mentions(text: str, entities: Sequence[str]) -> bool:
    low = text.lower()
    return any(e and re.search(rf"(?<![a-z0-9]){re.escape(e.lower())}(?![a-z0-9])", low) for e in entities)


def _section_key(item: Dict[str, Any]) -> str:
    return " ".join(str(item.get("section_heading_original") or item.get("section") or "").lower().split())


def diverse_order(chosen: List[int], final: List[float], candidates: List[Dict[str, Any]], first: Sequence[int], settings: "Settings",
                  limit: int) -> List[int]:
    """
    The chosen chunks in priority order, at most `limit` of them: those in `first` (covering a part or an entity), then repeatedly the chunk with
    the highest relevance minus `diversity` times how much it repeats what is already picked. A chunk repeats another when it is the same section
    (1.0) or the same document (diversity_same_document); a chunk of another document repeats nothing.
    """
    picked = [n for n in dict.fromkeys(first) if n in set(chosen)][:limit]
    pool = [n for n in chosen if n not in picked]
    while pool and len(picked) < limit:
        def gain(n: int) -> float:
            redundancy = 0.0
            for p in picked:
                if candidates[n].get("document_id") == candidates[p].get("document_id"):
                    redundancy = max(redundancy, 1.0 if _section_key(candidates[n]) == _section_key(candidates[p]) else settings.diversity_same_document)
            return final[n] - settings.diversity * redundancy
        best = max(pool, key=lambda n: (gain(n), final[n], -n))
        picked.append(best)
        pool.remove(best)
    return picked


def _score_all(scorer: Any, references: List[str], items: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    """Every reference against every candidate, the references in parallel (each is one call to the scorer)."""
    unique = list(dict.fromkeys(references))
    if len(unique) == 1:
        return {unique[0]: scorer.score(unique[0], items)}
    with ThreadPoolExecutor(max_workers=len(unique)) as pool:
        return dict(zip(unique, pool.map(lambda ref: scorer.score(ref, items), unique)))


def select_evidence(
    items: List[Dict[str, Any]],
    references: Dict[str, Any],
    settings: Optional[Settings] = None,
    scorer: Any = None,
    entities: Iterable[str] = (),
    max_keep: int = 0,
) -> Selection:
    """
    Choose the chunks to answer from. `items` are the candidates best first by the first-stage ranking; `references` holds
    {"question": the person's words, "intent": the understood need, "parts": [the separate things asked, if several]}.
    """
    settings = settings or Settings.from_config()
    scorer = scorer or make_scorer()
    entities = [e for e in dict.fromkeys(str(x).strip() for x in entities) if e]
    limit = max_keep or settings.max_keep or len(items)

    candidates, unscored = list(items[: settings.candidates]), list(items[settings.candidates:])
    if not candidates:
        return Selection(items=[], summary={"scorer": getattr(scorer, "name", "?"), "status": "no candidates", "candidates": 0,
                                            "selected": 0, "insufficient": True, "thresholds": settings.as_dict()})

    question = " ".join(str(references.get("question") or "").split())
    intent = " ".join(str(references.get("intent") or "").split())
    parts = [p for p in dict.fromkeys(" ".join(str(x).split()) for x in (references.get("parts") or [])) if p][: settings.max_parts]
    asked = [r for r in [question, intent if intent != question else ""] + parts if r]

    # ── score, with a controlled fallback ──
    used, status = scorer, "ok"
    try:
        scores = _score_all(scorer, asked, candidates)
    except Exception as exc:
        used, status = LexicalScorer(), f"fallback: {getattr(scorer, 'name', 'scorer')} failed ({type(exc).__name__}: {str(exc)[:100]})"
        print(f"[relevance] {status}; keyword overlap is used and absolute thresholds are not applied")
        scores = _score_all(used, asked, candidates)
    absolute = status == "ok"                      # the thresholds were calibrated for the configured scorer, not for the fallback

    sq = scores.get(question) or [0.0] * len(candidates)
    si = scores.get(intent) if intent and intent != question else None
    weight_i = settings.w_intent if si is not None else 0.0
    base = [((settings.w_question * sq[n]) + (weight_i * (si[n] if si is not None else 0.0))) / (settings.w_question + weight_i or 1.0)
            for n in range(len(candidates))]

    hits = [_mentions(_chunk_text(item), entities) for item in candidates]
    good_docs = {candidates[n].get("document_id") for n in range(len(candidates)) if base[n] >= settings.min_score}
    sibling = [candidates[n].get("document_id") in good_docs and sq[n] >= settings.support_min for n in range(len(candidates))]
    final = [base[n] + (settings.entity_bonus if hits[n] else 0.0) + (settings.context_bonus if sibling[n] else 0.0)
             for n in range(len(candidates))]
    best = max(final)
    floor = settings.relative_floor * best

    # ── keep or drop, each with its reason ──
    reason: Dict[int, str] = {}
    for n in range(len(candidates)):
        if final[n] >= max(floor, settings.min_score if absolute else 0.0):
            reason[n] = "relevant to the question"
        elif hits[n]:
            reason[n] = "names an entity the question names"
        elif absolute and n < settings.support_rank and sq[n] >= settings.support_min:
            reason[n] = "supporting: ranked high by the search"

    part_report: List[Dict[str, Any]] = []
    protected: List[int] = []
    for part in parts:
        values = scores[part]
        at = max(range(len(candidates)), key=lambda n: values[n])
        enough = values[at] >= (settings.part_min if absolute else 1e-9)
        part_report.append({"part": part, "chunk_id": candidates[at].get("chunk_id"), "score": round(values[at], 4), "covered": bool(enough)})
        if enough:
            protected.append(at)
            reason.setdefault(at, f"covers a part of the question: {part}")

    chosen = sorted(reason, key=lambda n: (-final[n], n))
    covering = list(dict.fromkeys(protected))
    if settings.diversity > 0:
        # each named entity is covered by its best chunk (when that chunk was kept) before any entity has a second one
        for entity in entities:
            holders = [n for n in range(len(candidates)) if n in reason and _mentions(_chunk_text(candidates[n]), [entity])]
            if holders:
                covering.append(max(holders, key=lambda n: (final[n], -n)))
        covering = list(dict.fromkeys(covering))
        # who is in: the chunks that cover a part or an entity are guaranteed a place, the rest fill by relevance less redundancy;
        # in what order: by that same relevance-less-redundancy alone (covering a part earns a place, not first place: the order is the priority
        # the context step and the writer follow, and putting these first made the first relevant chunk appear later)
        members = diverse_order(chosen, final, candidates, covering, settings, limit)
        chosen = diverse_order(members, final, candidates, [], settings, len(members))
    elif len(chosen) > limit:                                         # protected ones first, then by relevance
        head = covering[:limit]
        chosen = head + [n for n in chosen if n not in head][: limit - len(head)]
        chosen.sort(key=lambda n: (-final[n], n))

    insufficient = not any(reason.get(n) == "relevant to the question" for n in chosen) or (absolute and best < settings.min_score)
    # The minimum is for the case where NOTHING reached the threshold: the next step then has something to judge. When there is a
    # relevant chunk it is never padded with irrelevant ones to reach a count.
    if insufficient and len(chosen) < settings.min_keep:
        for n in sorted(range(len(candidates)), key=lambda n: (-final[n], n)):
            if len(chosen) >= min(settings.min_keep, limit):
                break
            if n not in reason:
                reason[n] = "kept so the next step can judge it: too little else was relevant"
                chosen.append(n)
        if settings.diversity <= 0:
            chosen.sort(key=lambda n: (-final[n], n))

    selected_set = set(chosen)
    out: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    for n, item in enumerate(candidates):
        detail = {
            "scorer": getattr(used, "name", "?"), "vector": item.get("qdrant_score"), "fusion": item.get("fusion_score"),
            "first_stage_rank": n + 1, "question": round(sq[n], 4), "intent": round(si[n], 4) if si is not None else None,
            "entity_hit": hits[n], "context": bool(sibling[n]), "relevance": round(final[n], 4),
            "selected": n in selected_set, "reason": reason.get(n, "below the relevance threshold"),
        }
        item["score_detail"] = detail
        if n in selected_set:
            item["relevance_selected"] = True
            out.append(item)
        else:
            dropped.append({"chunk_id": item.get("chunk_id"), "document_id": item.get("document_id"), "section": item.get("section_heading_original") or item.get("section"),
                            "first_stage_rank": n + 1, "relevance": detail["relevance"], "reason": detail["reason"]})
    if settings.diversity > 0:                                       # the diverse order IS the priority
        position = {n: i for i, n in enumerate(chosen)}
        out.sort(key=lambda it: position.get(it["score_detail"]["first_stage_rank"] - 1, len(position)))
    else:
        out.sort(key=lambda it: (-it["score_detail"]["relevance"], it["score_detail"]["first_stage_rank"]))
    for item in unscored:
        dropped.append({"chunk_id": item.get("chunk_id"), "document_id": item.get("document_id"), "section": item.get("section_heading_original") or item.get("section"),
                        "first_stage_rank": None, "relevance": None, "reason": "beyond the candidates scored"})

    summary = {
        "scorer": getattr(used, "name", "?"), "status": status, "candidates": len(candidates), "selected": len(out), "dropped": len(dropped),
        "best_relevance": round(best, 4), "insufficient": bool(insufficient), "parts": part_report,
        "uncovered_parts": [p["part"] for p in part_report if not p["covered"]], "thresholds": settings.as_dict(),
    }
    return Selection(items=out, dropped=dropped, summary=summary)


def empty_summary(settings: Optional[Settings] = None, scorer: Any = None) -> Dict[str, Any]:
    """The summary for a search that found no candidate at all: nothing to answer from."""
    settings = settings or Settings.from_config()
    return {"scorer": getattr(scorer, "name", "none"), "status": "no candidates", "candidates": 0, "selected": 0, "dropped": 0,
            "insufficient": True, "parts": [], "uncovered_parts": [], "thresholds": settings.as_dict()}
