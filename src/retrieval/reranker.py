"""
src/retrieval/reranker.py

Phase 5: Model-Agnostic Reranker Layer

Provides a clean interface for reranking candidate chunks.
Preserves the original Qdrant similarity score separately from the reranker score.
Operates directly on the authoritative PostgreSQL chunk content.
"""

from abc import ABC, abstractmethod
import threading
from typing import Any, Dict, List, Optional


class BaseReranker(ABC):
    """
    Abstract interface for chunk rerankers.
    """

    @abstractmethod
    def rerank(
        self,
        query: str,
        items: List[Dict[str, Any]],
        top_n: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Reranks a list of candidate items based on query relevance and authoritative content.

        Args:
            query: User search query.
            items: Candidate dictionaries with 'content', 'qdrant_score', 'chunk_id'.
            top_n: Optional limit of results to return.

        Returns:
            List of items sorted by reranker score with deterministic tie-breaking.
        """
        pass

    def rerank_many(
        self,
        queries: List[str],
        items: List[Dict[str, Any]],
        top_n: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Rerank for a search that ran SEVERAL queries (the user's question plus rewrites). The default judges by the first
        query; rerankers that can read all of them override this, so a chunk found by the second query is not scored
        against the first one only.
        """
        return self.rerank(queries[0] if queries else "", items, top_n)


def rerank_for_queries(reranker: Any, queries: List[str], items: List[Dict[str, Any]], top_n: Optional[int] = None) -> List[Dict[str, Any]]:
    """rerank_many when the reranker has it (every BaseReranker does), otherwise its plain rerank on the first query."""
    many = getattr(reranker, "rerank_many", None)
    if callable(many):
        return many(queries, items, top_n)
    return reranker.rerank(queries[0] if queries else "", items, top_n=top_n)


class PassThroughReranker(BaseReranker):
    """
    Default passthrough reranker that preserves the original Qdrant scores and ranking.
    Does not invent arbitrary scores.
    """

    def rerank(
        self,
        query: str,
        items: List[Dict[str, Any]],
        top_n: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        if not items:
            return []

        # Ensure rerank_score is None to indicate no secondary model score
        for item in items:
            if "rerank_score" not in item:
                item["rerank_score"] = None

        # Deterministic sort: secondary qdrant_score desc, tertiary chunk_id asc
        sorted_items = sorted(
            items,
            key=lambda x: (-float(x.get("qdrant_score", 0.0)), str(x.get("chunk_id", ""))),
        )

        return sorted_items[:top_n] if top_n is not None else sorted_items


class CrossEncoderReranker(BaseReranker):
    """
    Local cross-encoder reranker using sentence-transformers (e.g. ms-marco-MiniLM-L6-v2).
    Operates on (query, item['content']) pairs.
    Falls back gracefully to Qdrant score ordering if dependencies are missing.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2", inner: Optional[BaseReranker] = None,
                 candidates: int = 0):
        self.model_name = model_name
        self.inner = inner                  # the order used when the model is unavailable (hybrid fusion, not a bare vector order)
        self.candidates = candidates        # score only the best N (0 = all): the cost grows with every pair
        self._model = None
        self._lock = threading.Lock()
        self._init_attempted = False

    def _fallback(self, query: str, items: List[Dict[str, Any]], top_n: Optional[int]) -> List[Dict[str, Any]]:
        return (self.inner or PassThroughReranker()).rerank(query, items, top_n)

    def rerank_many(self, queries: List[str], items: List[Dict[str, Any]], top_n: Optional[int] = None) -> List[Dict[str, Any]]:
        """Each chunk keeps its BEST score over all the queries."""
        queries = [q for q in dict.fromkeys(queries or []) if q]
        if len(queries) <= 1:
            return self.rerank(queries[0] if queries else "", items, top_n)
        return self._score(queries, items, top_n)

    def _get_model(self) -> Any:
        if not self._init_attempted:
            with self._lock:
                if not self._init_attempted:
                    self._init_attempted = True
                    try:
                        from sentence_transformers import CrossEncoder
                        try:
                            self._model = CrossEncoder(self.model_name, max_length=512, local_files_only=True)
                        except Exception:
                            self._model = CrossEncoder(self.model_name, max_length=512)
                    except Exception:
                        self._model = None
        return self._model

    def rerank(
        self,
        query: str,
        items: List[Dict[str, Any]],
        top_n: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        return self._score([query], items, top_n)

    def _score(self, queries: List[str], items: List[Dict[str, Any]], top_n: Optional[int]) -> List[Dict[str, Any]]:
        if not items:
            return []

        model = self._get_model()

        if model is None:
            return self._fallback(queries[0], items, top_n)       # model unavailable: keep the incoming (fusion) order

        try:
            # The incoming order is the fusion order. Only the best `candidates` are scored; the rest keep their place after them.
            ordered = (self.inner or PassThroughReranker()).rerank(queries[0], items, top_n=None)
            head = ordered[: self.candidates] if self.candidates else ordered
            tail = ordered[len(head):]
            pairs = [(q, item.get("content", "")) for item in head for q in queries]

            try:
                import torch
                with torch.inference_mode():
                    flat = model.predict(pairs, show_progress_bar=False, batch_size=len(pairs))
            except Exception:
                flat = model.predict(pairs, show_progress_bar=False)

            width = len(queries)
            for n, item in enumerate(head):
                item["rerank_score"] = max(float(s) for s in flat[n * width:(n + 1) * width])

            # Deterministic sorting rule:
            # 1. rerank_score (descending)
            # 2. qdrant_score (descending)
            # 3. chunk_id (ascending)
            sorted_head = sorted(
                head,
                key=lambda x: (
                    -float(x["rerank_score"]),
                    -float(x.get("qdrant_score", 0.0)),
                    str(x.get("chunk_id", "")),
                ),
            )
            # A tail item keeps no model score; it must sort after every scored one downstream.
            floor = min((float(i["rerank_score"]) for i in sorted_head), default=0.0) - 1.0
            for k, item in enumerate(tail):
                item["rerank_score"] = floor - k * 1e-6
            result = sorted_head + tail
            return result[:top_n] if top_n is not None else result

        except Exception:
            return self._fallback(queries[0], items, top_n)


class HybridReranker(BaseReranker):
    """
    Orders candidates by their fused (vector + keyword) rank. Scores are kept in 0.5-1.0, in step with
    the similarity scores downstream thresholds were tuned for, so a fused rank never reads as "weak".
    """

    def rerank(self, query: str, items: List[Dict[str, Any]], top_n: Optional[int] = None) -> List[Dict[str, Any]]:
        if not items:
            return []
        fused = [float(i.get("fusion_score") or 0.0) for i in items]
        top = max(fused) or 1.0
        for item, f in zip(items, fused):
            item["rerank_score"] = 0.5 + 0.5 * (f / top)
        ordered = sorted(items, key=lambda x: (-x["rerank_score"], -float(x.get("qdrant_score", 0.0)), str(x.get("chunk_id", ""))))
        return ordered[:top_n] if top_n is not None else ordered


class LLMReranker(BaseReranker):
    """
    Lets a model re-order the best few candidates. It sees only each candidate's title, section and the
    start of its text and answers with an ordering, so the added cost is one short call. Any failure
    (timeout, bad output) keeps the incoming order: a rerank problem must never become a search failure.
    """

    def __init__(self, inner: Optional[BaseReranker] = None, candidates: int = 12, timeout_ms: int = 12000,   # Gemini rejects deadlines under 10 s
                 snippet_chars: int = 600, blend_k: int = 0, skip_ratio: float = 0.0):
        self.inner = inner or HybridReranker()
        self.candidates = candidates
        self.timeout_ms = timeout_ms
        self.snippet_chars = max(80, int(snippet_chars))     # how much of each candidate the model reads
        self.blend_k = max(0, int(blend_k))                  # 0: the model's order is final. >0: blended with the fusion order (see below)
        self.skip_ratio = max(0.0, float(skip_ratio))        # >0: no model call when the best candidate's fusion score is this many times the next

    def rerank(self, query: str, items: List[Dict[str, Any]], top_n: Optional[int] = None) -> List[Dict[str, Any]]:
        return self.rerank_many([query], items, top_n)

    def rerank_many(self, queries: List[str], items: List[Dict[str, Any]], top_n: Optional[int] = None) -> List[Dict[str, Any]]:
        queries = [q for q in dict.fromkeys(queries or []) if q] or [""]
        query = queries[0]
        ordered = self.inner.rerank(query, items, top_n=None)
        head, tail = ordered[: self.candidates], ordered[self.candidates:]
        if len(head) < 3:
            return ordered[:top_n] if top_n is not None else ordered
        if self.skip_ratio:
            first, second = (float(h.get("fusion_score") or 0.0) for h in head[:2])
            if second > 0 and first / second >= self.skip_ratio:
                print(f"[reranker] LLM rerank skipped: the best candidate leads by {first / second:.2f}x")
                return ordered[:top_n] if top_n is not None else ordered
        try:
            import json
            import re
            from src.config import cfg
            from src.utils.gemini_client import get_gemini_client, thinking_kwargs

            lines = []
            for n, it in enumerate(head, start=1):
                snippet = " ".join((it.get("content") or "").split())[: self.snippet_chars]
                lines.append(f"[{n}] {it.get('document_title', '')} / {it.get('section', '')} :: {snippet}")
            asked = (f"Query: {query}" if len(queries) == 1 else
                     "The user's question and the related searches made for it:\n" + "\n".join(f"- {q}" for q in queries[:4]))
            prompt = (
                f"{asked}\n\nCandidates:\n" + "\n".join(lines) +
                '\n\nOrder the candidates from MOST to LEAST useful for answering the query. A candidate that '
                'directly addresses the query beats a general overview. Output ONLY JSON: {"order": [numbers]}'
            )
            resp = get_gemini_client().models.generate_content(
                model=cfg.GENERATION_MODEL, contents=prompt,
                config={"response_mime_type": "application/json", "temperature": 0.0,
                        "http_options": {"timeout": self.timeout_ms}, **thinking_kwargs()},
            )
            order = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", (resp.text or "").strip())).get("order", [])
            seen, picked = set(), []
            for n in order:
                if isinstance(n, int) and 1 <= n <= len(head) and n not in seen:
                    seen.add(n)
                    picked.append(head[n - 1])
            picked += [h for i, h in enumerate(head, start=1) if i not in seen]
            if self.blend_k:
                # The model's order is one opinion; the fusion order (keywords + meaning) is another. Reciprocal-rank blend:
                # a chunk both rank high wins, and a single strong fusion hit cannot be buried by one model answer.
                fusion_pos = {id(h): n for n, h in enumerate(head, start=1)}
                picked = sorted(
                    picked, key=lambda h: (-(1.0 / (self.blend_k + fusion_pos[id(h)]) + 1.0 / (self.blend_k + picked.index(h) + 1)),
                                           fusion_pos[id(h)]))
            for pos, it in enumerate(picked):
                it["rerank_score"] = max(0.5, 1.0 - 0.03 * pos)
            result = picked + tail
        except Exception as exc:
            print(f"[reranker] LLM rerank skipped ({type(exc).__name__}); keeping fusion order")
            result = ordered
        return result[:top_n] if top_n is not None else result


class VertexReranker(BaseReranker):
    """
    Google's Ranking API (Discovery Engine `rank`): a model built only to score how relevant each chunk is to a query. It is
    much faster than asking Gemini to order the chunks (measured here: about 160 ms with 12 records on the fast model against
    about 1.3 s for the Gemini reranker), and it returns a score per chunk.

    The best `candidates` chunks (in fusion order) are scored; the rest keep their place after them. Scores are mapped into
    0.55-1.0 for the scored chunks and 0.5-0.54 for the rest, like the other rerankers, because downstream code reads this score
    as the evidence strength and a raw 0.02 would make a good chunk look weak. Any failure (API disabled, no permission, timeout,
    package missing) keeps the incoming order: a rerank problem must never become a search failure.
    """

    def __init__(self, inner: Optional[BaseReranker] = None, model: str = "semantic-ranker-fast@latest", project: str = "",
                 candidates: int = 8, snippet_chars: int = 1500, timeout_s: float = 5.0, client: Any = None):
        import os
        self.inner = inner or HybridReranker()
        self.model = model
        self.project = project or os.environ.get("GOOGLE_CLOUD_PROJECT", "testing-vaishnavi")
        self.candidates = max(2, min(int(candidates), 200))          # the API takes at most 200 records
        self.snippet_chars = max(80, int(snippet_chars))
        self.timeout_s = timeout_s
        self._client = client
        self._lock = threading.Lock()
        self._init_failed = False

    def _get_client(self) -> Any:
        if self._client is None and not self._init_failed:
            with self._lock:
                if self._client is None and not self._init_failed:
                    try:
                        from google.cloud import discoveryengine_v1 as de
                        self._client = de.RankServiceClient()
                    except Exception as exc:
                        self._init_failed = True
                        print(f"[reranker] Ranking API client unavailable ({type(exc).__name__}); keeping fusion order")
        return self._client

    def _scores(self, client: Any, query: str, head: List[Dict[str, Any]]) -> Dict[str, float]:
        from google.cloud import discoveryengine_v1 as de
        config = client.ranking_config_path(project=self.project, location="global", ranking_config="default_ranking_config")
        records = [
            de.RankingRecord(
                id=str(n),
                title=" / ".join(p for p in (str(it.get("document_title") or ""), str(it.get("section") or "")) if p)[:300],
                content=" ".join((it.get("content") or "").split())[: self.snippet_chars] or " ",
            )
            for n, it in enumerate(head)
        ]
        response = client.rank(
            request=de.RankRequest(ranking_config=config, model=self.model, query=query, records=records, top_n=len(records),
                                   ignore_record_details_in_response=True),
            timeout=self.timeout_s,
        )
        return {r.id: float(r.score) for r in response.records}

    def rerank(self, query: str, items: List[Dict[str, Any]], top_n: Optional[int] = None) -> List[Dict[str, Any]]:
        return self.rerank_many([query], items, top_n)

    def rerank_many(self, queries: List[str], items: List[Dict[str, Any]], top_n: Optional[int] = None) -> List[Dict[str, Any]]:
        queries = [q for q in dict.fromkeys(queries or []) if q][:3] or [""]
        ordered = self.inner.rerank(queries[0], items, top_n=None)
        head, tail = ordered[: self.candidates], ordered[self.candidates:]
        if len(head) < 2:
            return ordered[:top_n] if top_n is not None else ordered
        client = self._get_client()
        if client is None:
            return ordered[:top_n] if top_n is not None else ordered
        try:
            if len(queries) == 1:
                per_query = [self._scores(client, queries[0], head)]
            else:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=len(queries)) as pool:
                    per_query = list(pool.map(lambda q: self._scores(client, q, head), queries))
            best = {k: max(s.get(k, 0.0) for s in per_query) for k in per_query[0]}
            if len(best) != len(head):
                raise ValueError(f"the API scored {len(best)} of {len(head)} records")
            for n, it in enumerate(head):
                it["rerank_score"] = 0.55 + 0.45 * max(0.0, min(1.0, best[str(n)]))
            scored = sorted(head, key=lambda x: (-x["rerank_score"], -float(x.get("qdrant_score", 0.0)), str(x.get("chunk_id", ""))))
            for k, it in enumerate(tail):
                it["rerank_score"] = max(0.5, 0.54 - k * 0.0005)
            result = scored + tail
        except Exception as exc:
            print(f"[reranker] Ranking API skipped ({type(exc).__name__}: {str(exc)[:120]}); keeping fusion order")
            result = ordered
        return result[:top_n] if top_n is not None else result


_vertex_shared: Dict[Any, "VertexReranker"] = {}


def _shared_vertex(base: BaseReranker, cfg: Any) -> "VertexReranker":
    """One client per setting combination: opening the connection is the slow part of the first call."""
    key = (cfg.RERANK_VERTEX_MODEL, cfg.RERANK_VERTEX_CANDIDATES, cfg.RERANK_VERTEX_CHARS, cfg.RERANK_VERTEX_TIMEOUT_S, type(base).__name__)
    if key not in _vertex_shared:
        _vertex_shared[key] = VertexReranker(inner=base, model=cfg.RERANK_VERTEX_MODEL, candidates=cfg.RERANK_VERTEX_CANDIDATES,
                                             snippet_chars=cfg.RERANK_VERTEX_CHARS, timeout_s=cfg.RERANK_VERTEX_TIMEOUT_S)
    return _vertex_shared[key]


def default_reranker() -> BaseReranker:
    """The reranker used when a caller does not pass one, chosen by settings."""
    from src.config import cfg
    base = HybridReranker() if cfg.HYBRID_SEARCH else PassThroughReranker()
    if cfg.RERANKER == "llm":
        return LLMReranker(candidates=cfg.RERANK_CANDIDATES, snippet_chars=cfg.RERANK_SNIPPET_CHARS, blend_k=cfg.RERANK_BLEND_K,
                           skip_ratio=cfg.RERANK_SKIP_RATIO)
    if cfg.RERANKER == "vertex":
        return _shared_vertex(base, cfg)
    if cfg.RERANKER in ("cross", "cross_encoder"):
        return CrossEncoderReranker(model_name=cfg.CROSS_ENCODER_MODEL, inner=base, candidates=cfg.RERANK_CANDIDATES)
    return base


def get_reranker(reranker_type: str = "passthrough", model_name: Optional[str] = None) -> BaseReranker:
    """
    Factory function to instantiate the requested reranker.
    """
    t = (reranker_type or "passthrough").lower()
    if t in ("cross_encoder", "crossencoder", "ms-marco"):
        return CrossEncoderReranker(model_name=model_name or "cross-encoder/ms-marco-MiniLM-L6-v2")
    return PassThroughReranker()


def rerank(query: str, items: List[Dict[str, Any]], top_n: Optional[int] = None, model_name: Optional[str] = None) -> List[Dict[str, Any]]:
    """Legacy compatibility helper."""
    return get_reranker("passthrough").rerank(query, items, top_n=top_n)


def _get_model(model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2"):
    """Legacy pre-warm compatibility helper."""
    return CrossEncoderReranker(model_name=model_name)._get_model()
