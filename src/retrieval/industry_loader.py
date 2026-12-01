"""
src/retrieval/industry_loader.py

Reads the distinct `industry` payload values stored in the live Qdrant
collection and caches them in-process.

Cache lifecycle
--------------
* Populated on first call to `live_industries()`.
* Invalidated by `reset_cache()` — called automatically from
  `library_catalog.reset_cache()`, which is itself called by
  `live_index._install()` on every admin Publish.
* Thread-safe (module-level lock).

Usage
-----
    from src.retrieval.industry_loader import live_industries
    industries = live_industries()   # ['AI & GenAI', 'BFSI', 'Gemini Enterprise', ...]
"""
from __future__ import annotations

import os
import re
import threading
from typing import List, Optional

_cache: Optional[List[str]] = None
_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Fallback list used when Qdrant is unavailable at startup
# (e.g. collection not yet created, cold-start race).
# Keep this in sync with what has historically been indexed so the bot
# remains useful even when Qdrant is temporarily unreachable.
# ---------------------------------------------------------------------------
_FALLBACK_INDUSTRIES: List[str] = [
    "BFSI",
    "Digital Native",
    "Healthcare",
    "IT/ITES",
    "Manufacturing",
    "NBFC",
    "Pharmaceuticals & Life Sciences",
    "Retail & E-commerce",
    "Cloud",
    "Google Workspace",
    "AI & GenAI",
    "Gemini Enterprise",
    "Human Resource Management Hrm",
    "Fintech",
    "Cross Industry",
]


def reset_cache() -> None:
    """Invalidate the cached industry list so the next call re-reads Qdrant."""
    global _cache
    with _lock:
        _cache = None
    print("[industry_loader] cache cleared — will reload on next call")


def live_industries() -> List[str]:
    """
    Return the sorted list of distinct industry names currently in Qdrant.

    Returns the in-process cache when warm; reads Qdrant on cache miss.
    Falls back to _FALLBACK_INDUSTRIES if Qdrant is unreachable.
    """
    global _cache
    with _lock:
        if _cache is not None:
            return _cache
        try:
            _cache = _load_from_qdrant()
            print(f"[industry_loader] loaded {len(_cache)} industries: {_cache}")
            return _cache
        except Exception as exc:
            print(
                f"[industry_loader] could not load from Qdrant "
                f"({type(exc).__name__}: {exc}); using fallback list"
            )
            # Do NOT set _cache — allow a future call to retry Qdrant
            return list(_FALLBACK_INDUSTRIES)


def _load_from_qdrant() -> List[str]:
    """Scroll the entire collection and collect unique industry values."""
    from src.ingestion.qdrant_indexer import get_shared_qdrant_client  # local import to avoid circular refs

    client = get_shared_qdrant_client()
    collection = _collection_name()

    seen: set = set()
    offset = None

    while True:
        results, next_offset = client.scroll(
            collection_name=collection,
            limit=1000,
            offset=offset,
            with_payload=["industry"],
            with_vectors=False,
        )
        for point in results:
            industry = (point.payload or {}).get("industry", "")
            if industry:
                seen.add(str(industry).strip())
        if next_offset is None:
            break
        offset = next_offset

    return sorted(seen)


def _collection_name() -> str:
    return os.environ.get("QDRANT_COLLECTION_NAME", "econz_chunks")


def auto_alias(industry: str) -> List[str]:
    """
    Generate basic slug aliases for an industry name that is NOT already
    covered by the static _INDUSTRY_ALIASES dict in query_director.py.

    Example:
        "EdTech"  →  ["EdTech", "edtech", "ed tech"]
        "Telecom" →  ["Telecom", "telecom"]
    """
    slug_space = re.sub(r"[^a-z0-9]+", " ", industry.lower()).strip()
    slug_under = slug_space.replace(" ", "_")
    slug_dash = slug_space.replace(" ", "-")
    aliases = list(dict.fromkeys([industry, slug_space, slug_under, slug_dash]))
    return [a for a in aliases if a]
