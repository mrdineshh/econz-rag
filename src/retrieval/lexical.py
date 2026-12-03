"""
src/retrieval/lexical.py

Keyword (BM25) search over the same chunks the vector index holds, and Reciprocal Rank Fusion to
combine it with the vector results.

Why: vector search finds chunks that MEAN the same thing, but a short overview chunk often outranks a
long, specific one, and exact terms (an acronym, a product name, "HubSpot", "PLC") can be missed.
A keyword pass catches those, and fusing the two rankings puts the chunk that is good on both counts
first. Nothing here is specific to any document or industry: the index is built from whatever is in
the database, and rebuilt automatically when documents are added or removed.
"""
from __future__ import annotations

import math
import re
import threading
import time
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

_TOKEN = re.compile(r"[a-z0-9][a-z0-9&+/#.-]*[a-z0-9]|[a-z0-9]")
_STOP = frozenset(
    "a an and are as at be by for from has have how i in is it its of on or our that the their this to "
    "was we what when which who will with you your can do does into than then them these those about "
    "any all more most some such via per vs not no yes also use used using help helps helping get gets".split()
)

# (the weight of each field - a match in the section name or title says more than one in the body - BM25's k1 and b, and the Reciprocal Rank
#  Fusion constant are settings measured on the library: src/config.py, BM25_* and RRF_K)
_REFRESH_SECONDS = 60


def _params() -> Tuple[float, float, int, int, int]:
    from src.config import cfg
    return (cfg.BM25_K1, cfg.BM25_B, cfg.BM25_WEIGHT_SECTION, cfg.BM25_WEIGHT_TITLE, cfg.BM25_WEIGHT_TAGS)


def _stem(tok: str) -> str:
    """Very light stemming so "inspections"/"inspection" and "scheduling"/"schedule" meet."""
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ied", "ers", "er", "es", "ed", "s"):
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 4:
            return tok[: -len(suffix)] + ("y" if suffix in ("ies", "ied") else "")
    return tok


def tokenize(text: str) -> List[str]:
    return [_stem(t) for t in _TOKEN.findall((text or "").lower()) if t not in _STOP]


class _Index:
    def __init__(self, rows: List[Dict[str, Any]], params: Optional[Tuple[float, float, int, int, int]] = None):
        self.rows = rows
        self.params = params or _params()
        self.k1, self.b, w_section, w_title, w_tags = self.params
        self.docs: List[Counter] = []
        self.lengths: List[int] = []
        df: Counter = Counter()
        for r in rows:
            toks: List[str] = []
            toks += tokenize(r.get("section", "")) * w_section
            toks += tokenize(r.get("document_title", "")) * w_title
            toks += tokenize(" ".join(r["tags"]) if isinstance(r.get("tags"), list) else str(r.get("tags") or "")) * w_tags
            toks += tokenize(r.get("content", ""))
            c = Counter(toks)
            self.docs.append(c)
            self.lengths.append(len(toks))
            df.update(c.keys())
        n = max(len(rows), 1)
        self.avg_len = (sum(self.lengths) / n) if rows else 1.0
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, top_k: int, keep) -> List[Tuple[str, float]]:
        q = [t for t in dict.fromkeys(tokenize(query)) if t in self.idf]
        if not q:
            return []
        scored: List[Tuple[str, float]] = []
        for i, c in enumerate(self.docs):
            row = self.rows[i]
            if keep is not None and not keep(row):
                continue
            score, norm = 0.0, self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
            for t in q:
                f = c.get(t)
                if f:
                    score += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            if score > 0:
                scored.append((row["chunk_id"], score))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]


_lock = threading.Lock()
_cache: Dict[str, Any] = {"index": None, "stamp": None, "checked": 0.0}


def _load_rows(conn: Any) -> Tuple[List[Dict[str, Any]], Tuple[int, int]]:
    cur = conn.cursor()
    rows: List[Dict[str, Any]] = []
    cur.execute("SELECT chunk_id, document_id, industry, doc_type, chunk_type, document_title, section, tags, content FROM chunks WHERE chunk_index >= 0")
    for r in cur.fetchall():
        d = dict(r) if hasattr(r, "keys") else dict(zip(
            ("chunk_id", "document_id", "industry", "doc_type", "chunk_type", "document_title", "section", "tags", "content"), r))
        rows.append(d)
    n_main = len(rows)
    try:
        cur.execute("SELECT chunk_id, doc_id, industry, doc_type, chunk_type, filename, section_header, content FROM document_chunks")
        for r in cur.fetchall():
            d = dict(r) if hasattr(r, "keys") else dict(zip(
                ("chunk_id", "doc_id", "industry", "doc_type", "chunk_type", "filename", "section_header", "content"), r))
            rows.append({
                "chunk_id": d["chunk_id"], "document_id": d.get("doc_id", ""), "industry": d.get("industry", ""),
                "doc_type": d.get("doc_type", ""), "chunk_type": d.get("chunk_type", ""),
                "document_title": d.get("filename") or d.get("doc_id", ""), "section": d.get("section_header") or "",
                "tags": [], "content": d.get("content", ""),
            })
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
    return rows, (n_main, len(rows) - n_main)


def _current(index: Optional[_Index]) -> Optional[_Index]:
    """The index, rebuilt from the rows it already holds when a BM25 setting has changed since it was made (no database read)."""
    if index is None or index.params == _params():
        return index
    fresh = _Index(index.rows)
    with _lock:
        _cache["index"] = fresh
    return fresh


def _index_for(conn: Any, force: bool = False) -> Optional[_Index]:
    now = time.monotonic()
    with _lock:
        if _cache["index"] is not None and not force and now - _cache["checked"] < _REFRESH_SECONDS:
            return _current(_cache["index"])
        _cache["checked"] = now
    try:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM chunks WHERE chunk_index >= 0")
        first = cur.fetchone()
        n_main = first[0]                                    # PostgreSQL and SQLite rows both index by position
        # a cheap change signal: row counts (documents are added or removed as whole chunk sets)
        try:
            cur.execute("SELECT COUNT(*) FROM document_chunks")
            second = cur.fetchone()
            n_leg = second[0]
        except Exception:
            conn.rollback()
            n_leg = 0
        stamp = (int(n_main), int(n_leg))
        with _lock:
            if _cache["index"] is not None and _cache["stamp"] == stamp and not force:
                return _current(_cache["index"])
        rows, _ = _load_rows(conn)
        index = _Index(rows)
        with _lock:
            _cache.update(index=index, stamp=stamp)
        return index
    except Exception as exc:
        print(f"[lexical] index unavailable ({type(exc).__name__}: {exc}); using vector search only")
        return _cache["index"]


def lexical_search(
    conn: Any,
    query: str,
    top_k: int = 30,
    industry_synonyms: Optional[Iterable[str]] = None,
    doc_type: Optional[str] = None,
) -> List[Tuple[str, float]]:
    """(chunk_id, bm25 score) best first. Honours the same industry / doc_type filters as the vector search."""
    index = _index_for(conn)
    if index is None:
        return []
    syn = {s.lower() for s in industry_synonyms} if industry_synonyms else None

    def keep(row: Dict[str, Any]) -> bool:
        if syn is not None and str(row.get("industry", "")).lower() not in syn:
            return False
        if doc_type and str(row.get("doc_type", "")) != doc_type:
            return False
        return True

    return index.search(query, top_k, keep if (syn or doc_type) else None)


def reciprocal_rank_fusion(rankings: List[List[str]], k: Optional[int] = None, weights: Optional[List[float]] = None) -> Dict[str, float]:
    """Combine several best-first id lists into one score per id (higher is better), optionally weighted. `k` defaults to the RRF_K setting."""
    if k is None:
        from src.config import cfg
        k = cfg.RRF_K
    fused: Dict[str, float] = {}
    for n, ranking in enumerate(rankings):
        w = weights[n] if weights else 1.0
        for pos, cid in enumerate(ranking, start=1):
            fused[cid] = fused.get(cid, 0.0) + w / (k + pos)
    return fused


def reset_cache() -> None:
    with _lock:
        _cache.update(index=None, stamp=None, checked=0.0)
