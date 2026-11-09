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

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()
        self._init_attempted = False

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
        if not items:
            return []

        model = self._get_model()

        if model is None:
            # Fallback: preserve original Qdrant scores
            return PassThroughReranker().rerank(query, items, top_n)

        try:
            pairs = [(query, item.get("content", "")) for item in items]

            try:
                import torch
                with torch.inference_mode():
                    scores = model.predict(pairs, show_progress_bar=False, batch_size=len(pairs))
            except Exception:
                scores = model.predict(pairs, show_progress_bar=False)

            for item, score in zip(items, scores):
                item["rerank_score"] = float(score)

            # Deterministic sorting rule:
            # 1. rerank_score (descending)
            # 2. qdrant_score (descending)
            # 3. chunk_id (ascending)
            sorted_items = sorted(
                items,
                key=lambda x: (
                    -float(x["rerank_score"]),
                    -float(x.get("qdrant_score", 0.0)),
                    str(x.get("chunk_id", "")),
                ),
            )
            return sorted_items[:top_n] if top_n is not None else sorted_items

        except Exception:
            return PassThroughReranker().rerank(query, items, top_n)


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

    def __init__(self, inner: Optional[BaseReranker] = None, candidates: int = 12, timeout_ms: int = 12000):   # Gemini rejects deadlines under 10 s
        self.inner = inner or HybridReranker()
        self.candidates = candidates
        self.timeout_ms = timeout_ms

    def rerank(self, query: str, items: List[Dict[str, Any]], top_n: Optional[int] = None) -> List[Dict[str, Any]]:
        ordered = self.inner.rerank(query, items, top_n=None)
        head, tail = ordered[: self.candidates], ordered[self.candidates:]
        if len(head) < 3:
            return ordered[:top_n] if top_n is not None else ordered
        try:
            import json
            import re
            from src.config import cfg
            from src.utils.gemini_client import get_gemini_client, thinking_kwargs

            lines = []
            for n, it in enumerate(head, start=1):
                snippet = " ".join((it.get("content") or "").split())[:260]
                lines.append(f"[{n}] {it.get('document_title', '')} / {it.get('section', '')} :: {snippet}")
            prompt = (
                f"Query: {query}\n\nCandidates:\n" + "\n".join(lines) +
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
            for pos, it in enumerate(picked):
                it["rerank_score"] = max(0.5, 1.0 - 0.03 * pos)
            result = picked + tail
        except Exception as exc:
            print(f"[reranker] LLM rerank skipped ({type(exc).__name__}); keeping fusion order")
            result = ordered
        return result[:top_n] if top_n is not None else result


def default_reranker() -> BaseReranker:
    """The reranker used when a caller does not pass one, chosen by settings."""
    from src.config import cfg
    if cfg.RERANKER == "llm":
        return LLMReranker(candidates=cfg.RERANK_CANDIDATES)
    return HybridReranker() if cfg.HYBRID_SEARCH else PassThroughReranker()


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
