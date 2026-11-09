"""
src/retrieval/query_embedder.py

Phase 5: Query Embedder

Embeds user search queries using the configured Google embedding model
matching Phase 4 ingestion (task_type="RETRIEVAL_QUERY").
"""

import os
import threading
import time
from collections import OrderedDict
from typing import Any, List, Optional

from src.ingestion.qdrant_indexer import get_embedding_config, get_genai_client, validate_vector


def embed_query_texts(
    queries: List[str],
    model: Optional[str] = None,
    dimension: Optional[int] = None,
    client: Optional[Any] = None,
    max_retries: int = 3,
    retry_delay_s: float = 2.0,
) -> List[List[float]]:
    """
    Embed several queries in ONE request (order preserved). Multi-query retrieval used to call the
    embedding API once per sub-query, one after the other.
    """
    queries = [q.strip() for q in queries if q and q.strip()]
    if not queries:
        return []
    if len(queries) == 1:
        return [embed_query_text(queries[0], model, dimension, client, max_retries, retry_delay_s)]

    if client is None:
        # Default client (production): use the same cache as single queries and send only the texts not seen recently.
        # A vector for a given model, size and text never changes and carries no user data, so sharing it is safe.
        config = get_embedding_config()
        keys = [(model or config["model"], dimension or config["dimension"], q) for q in queries]
        found: dict = {}
        with _CACHE_LOCK:
            for key in keys:
                if key in _CACHE:
                    _CACHE.move_to_end(key)
                    found[key] = list(_CACHE[key])
        missing = list(dict.fromkeys(q for q, key in zip(queries, keys) if key not in found))
        if missing:
            fresh = _embed_batch(missing, model, dimension, None, max_retries, retry_delay_s)
            with _CACHE_LOCK:
                for q, vec in zip(missing, fresh):
                    key = (model or config["model"], dimension or config["dimension"], q)
                    found[key] = list(vec)
                    _CACHE[key] = list(vec)
                while len(_CACHE) > _CACHE_MAX:
                    _CACHE.popitem(last=False)
        return [list(found[key]) for key in keys]
    return _embed_batch(queries, model, dimension, client, max_retries, retry_delay_s)


def _embed_batch(
    queries: List[str],
    model: Optional[str],
    dimension: Optional[int],
    client: Optional[Any],
    max_retries: int,
    retry_delay_s: float,
) -> List[List[float]]:
    """One embedding request for several texts (no cache)."""
    if len(queries) == 1:
        return [_embed_one(queries[0], model, dimension, client, max_retries, retry_delay_s)]
    config = get_embedding_config()
    active_model = model or config["model"]
    active_dim = dimension or config["dimension"]
    if client is None:
        client = get_genai_client()

    from google.genai import types

    for attempt in range(1, max_retries + 1):
        try:
            result = client.models.embed_content(
                model=active_model,
                contents=queries,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                    output_dimensionality=active_dim,
                ),
            )
            vectors = [list(e.values) for e in result.embeddings]
            if len(vectors) != len(queries):
                raise ValueError(f"Expected {len(queries)} embeddings, got {len(vectors)}")
            for vec in vectors:
                valid, err = validate_vector(vec, active_dim)
                if not valid:
                    raise ValueError(f"Invalid query vector returned: {err}")
            return vectors
        except Exception as e:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Batched query embedding failed after {max_retries} attempts for model '{active_model}': {e}"
                ) from e
            time.sleep(retry_delay_s * attempt)

    raise RuntimeError("Batched query embedding failed unexpectedly.")


# The same question is embedded again and again (suggestion chips, retries, the same wording from
# different people). A vector for a given model and text never changes, so keep the recent ones.
_CACHE: "OrderedDict[tuple, List[float]]" = OrderedDict()
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 512


def embed_query_text(
    query: str,
    model: Optional[str] = None,
    dimension: Optional[int] = None,
    client: Optional[Any] = None,
    max_retries: int = 3,
    retry_delay_s: float = 2.0,
) -> List[float]:
    """Cached wrapper: only calls that use the default client (production) are cached."""
    if client is not None or not query or not query.strip():
        return _embed_one(query, model, dimension, client, max_retries, retry_delay_s)
    config = get_embedding_config()
    key = (model or config["model"], dimension or config["dimension"], query.strip())
    with _CACHE_LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return list(_CACHE[key])
    vector = _embed_one(query, model, dimension, client, max_retries, retry_delay_s)
    with _CACHE_LOCK:
        _CACHE[key] = list(vector)
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return vector


def _embed_one(
    query: str,
    model: Optional[str] = None,
    dimension: Optional[int] = None,
    client: Optional[Any] = None,
    max_retries: int = 3,
    retry_delay_s: float = 2.0,
) -> List[float]:
    """
    Embeds a single query string into a dense vector using the configured model.

    Args:
        query: Natural language query string.
        model: Embedding model name (defaults to configured EMBEDDING_MODEL).
        dimension: Output dimensionality (defaults to configured EMBEDDING_DIMENSION).
        client: Authenticated genai.Client instance (optional).
        max_retries: Maximum number of retries on transient errors.
        retry_delay_s: Initial delay between retries.

    Returns:
        List[float] embedding vector matching the requested dimensionality.
    """
    if not query or not query.strip():
        raise ValueError("Query string cannot be empty.")

    config = get_embedding_config()
    active_model = model or config["model"]
    active_dim = dimension or config["dimension"]

    if client is None:
        client = get_genai_client()

    from google.genai import types

    for attempt in range(1, max_retries + 1):
        try:
            result = client.models.embed_content(
                model=active_model,
                contents=[query.strip()],
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                    output_dimensionality=active_dim,
                ),
            )
            raw_vector = list(result.embeddings[0].values)
            valid, err = validate_vector(raw_vector, active_dim)
            if not valid:
                raise ValueError(f"Invalid query vector returned: {err}")
            return raw_vector

        except Exception as e:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Query embedding failed after {max_retries} attempts for model '{active_model}': {e}"
                ) from e
            time.sleep(retry_delay_s * attempt)

    raise RuntimeError("Query embedding failed unexpectedly.")
