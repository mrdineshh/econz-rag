"""
tests/test_industry_loader.py

Unit tests for src/retrieval/industry_loader.py

Covers:
- live_industries() calls Qdrant and caches the result
- reset_cache() clears the cache so the next call re-reads
- Fallback to _FALLBACK_INDUSTRIES when Qdrant is unavailable
- auto_alias() generates sensible slugs for unknown industries
- Dynamic industries are picked up by normalize_industry_name()
  without being added to the static _INDUSTRY_ALIASES dict
- extract_all_target_industries() finds dynamically-loaded industries
- library_catalog.reset_cache() propagates to industry_loader
"""
from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, patch, call

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_scroll_point(industry: str):
    p = MagicMock()
    p.payload = {"industry": industry}
    return p


def _make_qdrant_client(industries: list[str]):
    """Return a mock QdrantClient whose scroll() yields one page then stops."""
    client = MagicMock()
    points = [_make_scroll_point(i) for i in industries]
    client.scroll.return_value = (points, None)  # (results, next_offset=None → done)
    return client


# ---------------------------------------------------------------------------
# industry_loader.live_industries()
# ---------------------------------------------------------------------------

class TestLiveIndustries:

    def setup_method(self):
        """Reset cache before every test."""
        import src.retrieval.industry_loader as il
        il._cache = None

    def test_reads_qdrant_on_cache_miss(self):
        import src.retrieval.industry_loader as il
        fake_client = _make_qdrant_client(["BFSI", "EdTech", "Healthcare"])
        with patch("src.retrieval.industry_loader._load_from_qdrant",
                   return_value=["BFSI", "EdTech", "Healthcare"]):
            result = il.live_industries()
        assert result == ["BFSI", "EdTech", "Healthcare"]

    def test_caches_result_on_second_call(self):
        import src.retrieval.industry_loader as il
        with patch("src.retrieval.industry_loader._load_from_qdrant",
                   return_value=["BFSI"]) as mock_load:
            il.live_industries()
            il.live_industries()  # second call should NOT hit Qdrant
            assert mock_load.call_count == 1

    def test_reset_cache_allows_reload(self):
        import src.retrieval.industry_loader as il
        with patch("src.retrieval.industry_loader._load_from_qdrant",
                   side_effect=[["BFSI"], ["BFSI", "EdTech"]]) as mock_load:
            first = il.live_industries()
            il.reset_cache()
            second = il.live_industries()
        assert first == ["BFSI"]
        assert second == ["BFSI", "EdTech"]
        assert mock_load.call_count == 2

    def test_fallback_on_qdrant_error(self):
        import src.retrieval.industry_loader as il
        with patch("src.retrieval.industry_loader._load_from_qdrant",
                   side_effect=Exception("Qdrant unavailable")):
            result = il.live_industries()
        # Must fall back — does NOT raise
        assert isinstance(result, list)
        assert len(result) > 0
        assert "BFSI" in result
        # Cache must NOT be set so next call retries
        assert il._cache is None

    def test_sorted_output(self):
        import src.retrieval.industry_loader as il
        unsorted = ["Retail & E-commerce", "BFSI", "AI & GenAI"]
        with patch("src.retrieval.industry_loader._load_from_qdrant",
                   return_value=sorted(unsorted)):
            result = il.live_industries()
        assert result == sorted(unsorted)


# ---------------------------------------------------------------------------
# industry_loader.auto_alias()
# ---------------------------------------------------------------------------

class TestAutoAlias:

    def test_simple_word(self):
        from src.retrieval.industry_loader import auto_alias
        aliases = auto_alias("EdTech")
        assert "EdTech" in aliases
        assert "edtech" in aliases

    def test_multi_word(self):
        from src.retrieval.industry_loader import auto_alias
        aliases = auto_alias("Logistics & Supply Chain")
        assert "Logistics & Supply Chain" in aliases
        # slug variants must be present
        assert any("logistics" in a for a in aliases)

    def test_no_empty_strings(self):
        from src.retrieval.industry_loader import auto_alias
        for alias in auto_alias("Aviation"):
            assert alias  # no empty strings


# ---------------------------------------------------------------------------
# query_director — dynamic industry recognition
# ---------------------------------------------------------------------------

class TestQueryDirectorDynamic:

    def setup_method(self):
        import src.retrieval.industry_loader as il
        il._cache = None

    def test_normalize_known_static_industry(self):
        """Existing static industries still resolve correctly."""
        from src.retrieval.query_director import normalize_industry_name
        with patch("src.retrieval.industry_loader._load_from_qdrant",
                   return_value=["BFSI", "Manufacturing"]):
            assert normalize_industry_name("banking") == "BFSI"

    def test_normalize_new_dynamic_industry_exact(self):
        """An industry present in Qdrant but absent from static aliases resolves by exact name."""
        import src.retrieval.industry_loader as il
        il._cache = None
        with patch("src.retrieval.industry_loader._load_from_qdrant",
                   return_value=["BFSI", "EdTech"]):
            from src.retrieval.query_director import normalize_industry_name
            result = normalize_industry_name("EdTech")
        assert result == "EdTech"

    def test_normalize_new_dynamic_industry_slug(self):
        """An industry present in Qdrant resolves via auto-generated slug."""
        import src.retrieval.industry_loader as il
        il._cache = None
        with patch("src.retrieval.industry_loader._load_from_qdrant",
                   return_value=["BFSI", "Aviation"]):
            from src.retrieval.query_director import normalize_industry_name
            result = normalize_industry_name("aviation use cases")
        assert result == "Aviation"

    def test_extract_finds_new_dynamic_industry(self):
        """extract_all_target_industries finds a Qdrant-only industry in query text."""
        import src.retrieval.industry_loader as il
        il._cache = None
        with patch("src.retrieval.industry_loader._load_from_qdrant",
                   return_value=["BFSI", "Telecom"]):
            from src.retrieval.query_director import extract_all_target_industries
            found = extract_all_target_industries("show me telecom use cases")
        assert "Telecom" in found

    def test_canonical_kb_industries_contains_live(self):
        """CANONICAL_KB_INDUSTRIES (shim) reflects live Qdrant data via __contains__."""
        import src.retrieval.industry_loader as il
        il._cache = None
        with patch("src.retrieval.industry_loader._load_from_qdrant",
                   return_value=["BFSI", "Logistics"]):
            from src.retrieval.query_director import CANONICAL_KB_INDUSTRIES
            assert "Logistics" in CANONICAL_KB_INDUSTRIES
            assert "NonExistent" not in CANONICAL_KB_INDUSTRIES


# ---------------------------------------------------------------------------
# library_catalog.reset_cache() propagates to industry_loader
# ---------------------------------------------------------------------------

class TestLibraryCatalogPropagation:

    def setup_method(self):
        import src.retrieval.industry_loader as il
        il._cache = ["BFSI"]  # pre-warm so we can verify it was cleared

    def test_library_catalog_reset_clears_industry_cache(self):
        import src.retrieval.industry_loader as il
        from src.retrieval import library_catalog
        assert il._cache is not None  # pre-warmed
        library_catalog.reset_cache()
        assert il._cache is None  # must be cleared


# ---------------------------------------------------------------------------
# qdrant_retriever — unknown industry falls back to auto_alias
# ---------------------------------------------------------------------------

class TestQdrantRetrieverDynamic:

    def test_unknown_industry_uses_auto_alias(self):
        """build_qdrant_filter uses auto_alias for an industry not in INDUSTRY_SYNONYMS."""
        from src.retrieval.qdrant_retriever import build_qdrant_filter
        f = build_qdrant_filter({"industry": "Logistics"})
        # Must produce a Filter (not None) even though "Logistics" is not static
        assert f is not None

    def test_known_industry_uses_synonym_table(self):
        """build_qdrant_filter still uses the static synonym table for known industries."""
        from src.retrieval.qdrant_retriever import build_qdrant_filter, INDUSTRY_SYNONYMS
        assert "BFSI" in INDUSTRY_SYNONYMS
        f = build_qdrant_filter({"industry": "BFSI"})
        assert f is not None
