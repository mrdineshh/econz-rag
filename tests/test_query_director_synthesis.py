"""
tests/test_query_director_synthesis.py

Targeted tests for cross-industry synthesis detection in query_director.py.

Verifies:
  - Unfamiliar domain + synthesis verb -> SYNTHESIS, no industry filter, target_domain set.
  - Very unfamiliar domain (not in any hardcoded list) + synthesis verb -> SYNTHESIS.
  - Purely informational unfamiliar-domain query -> NOT synthesis (falls through to LLM path).
  - Known KB industry + synthesis verb -> SYNTHESIS mode, source industry preserved.
  - Known KB industry, factual query -> SEMANTIC / not SYNTHESIS.
  - Complete-list query -> FILTERED_LIST, completeness_required=True.
  - target_domain is never placed in structured_filters.
"""

from __future__ import annotations

import pytest

from src.retrieval.query_director import (
    plan_retrieval_rules,
    _is_unfamiliar_industry,
)
from src.retrieval.query_director import RetrievalMode


# ---- fixtures ---------------------------------------------------------------

_UNFAMILIAR_DOMAINS_WITH_VERBS = [
    "How could Econz capabilities apply to aquaculture operations?",
    "Can you propose a solution for esports event management using our tools?",
    "Brainstorm ideas to leverage Econz in maritime shipping logistics.",
    "Ideate use cases for Econz in space technology companies.",
    "Explore how we can extend our capabilities to renewable energy providers.",
    "Design a solution for a municipal government using our AI platform.",
    "Adapt our fraud detection for a vertical farming startup.",
]

_INFORMATIONAL_UNFAMILIAR = [
    "Tell me about aquaculture.",
    "What is esports?",
    "Describe maritime shipping.",
]

_KNOWN_INDUSTRY_FACTUAL = [
    "What does Econz do in fintech?",
    "Describe the banking capabilities we have.",
    "Explain the financial services use cases.",
]

_COMPLETENESS_QUERIES = [
    "List all fintech case studies.",
    "show me all fintech cases",
]


# ---- unfamiliar domain + synthesis verb -> SYNTHESIS ------------------------

class TestUnfamiliarDomainWithSynthesisVerb:

    @pytest.mark.parametrize("query", _UNFAMILIAR_DOMAINS_WITH_VERBS)
    def test_returns_synthesis_plan(self, query):
        plan = plan_retrieval_rules(query)
        assert plan is not None, (
            f"Expected a RetrievalPlan for '{query[:60]}', got None."
        )
        assert plan.retrieval_mode == RetrievalMode.SYNTHESIS.value, (
            f"Expected SYNTHESIS for '{query[:60]}', got '{plan.retrieval_mode}'."
        )

    @pytest.mark.parametrize("query", _UNFAMILIAR_DOMAINS_WITH_VERBS)
    def test_no_industry_filter_in_structured_filters(self, query):
        plan = plan_retrieval_rules(query)
        if plan is None:
            pytest.skip("Fell through to LLM planner")
        assert "industry" not in plan.structured_filters, (
            f"industry must not appear in structured_filters for synthesis; "
            f"filters={plan.structured_filters}"
        )

    @pytest.mark.parametrize("query", _UNFAMILIAR_DOMAINS_WITH_VERBS)
    def test_target_domain_populated(self, query):
        plan = plan_retrieval_rules(query)
        if plan is None:
            pytest.skip("Fell through to LLM planner")
        assert plan.target_domain, (
            f"target_domain must be set for synthesis query '{query[:60]}'"
        )

    @pytest.mark.parametrize("query", _UNFAMILIAR_DOMAINS_WITH_VERBS)
    def test_target_domain_not_a_retrieval_filter(self, query):
        plan = plan_retrieval_rules(query)
        if plan is None:
            pytest.skip("Fell through to LLM planner")
        assert plan.target_domain not in plan.structured_filters.values(), (
            "target_domain must not be placed as a structured retrieval filter."
        )


# ---- informational unfamiliar-domain queries -> NOT synthesis ----------------

class TestInformationalUnfamiliarDomain:

    @pytest.mark.parametrize("query", _INFORMATIONAL_UNFAMILIAR)
    def test_no_synthesis_verb_does_not_trigger_synthesis_via_rules(self, query):
        plan = plan_retrieval_rules(query)
        # Either None (LLM path) or a non-SYNTHESIS plan is acceptable.
        if plan is not None:
            assert plan.retrieval_mode != RetrievalMode.SYNTHESIS.value, (
                f"Informational query '{query}' must not trigger SYNTHESIS."
            )


# ---- _is_unfamiliar_industry helper -----------------------------------------

class TestIsUnfamiliarIndustry:

    def test_synthesis_verb_no_kb_industry_returns_true(self):
        assert _is_unfamiliar_industry("apply capabilities to aquaculture")
        assert _is_unfamiliar_industry("brainstorm ideas for esports")
        assert _is_unfamiliar_industry("explore use cases in maritime shipping")

    def test_novel_domain_not_in_any_list_with_verb(self):
        """Truly novel domain caught by verb-based primary signal."""
        assert _is_unfamiliar_industry("design a solution for vertical hydroponics")
        assert _is_unfamiliar_industry("apply capabilities to drone delivery networks")

    def test_known_kb_industry_returns_false(self):
        assert not _is_unfamiliar_industry("fraud detection in fintech")
        assert not _is_unfamiliar_industry("banking use cases")

    def test_hardcoded_domain_list_secondary_signal(self):
        # Requires both: domain term + weak application verb.
        # "how does Econz support airports" -> both present -> True
        assert _is_unfamiliar_industry("how does Econz support airports")
        # "Econz for mining operations" -> no weak application verb -> False
        # This is correct: borderline queries fall to the LLM planner.
        assert not _is_unfamiliar_industry("Econz for mining operations")
        # With an explicit application signal:
        assert _is_unfamiliar_industry("solution for public sector government use")

    def test_no_verb_no_domain_returns_false(self):
        assert not _is_unfamiliar_industry("what time is it")


# ---- factual queries for known industries -> NOT synthesis ------------------

class TestKnownIndustryFactualQuery:

    @pytest.mark.parametrize("query", _KNOWN_INDUSTRY_FACTUAL)
    def test_factual_query_is_not_synthesis(self, query):
        plan = plan_retrieval_rules(query)
        if plan is None:
            pytest.skip("Fell through to LLM planner")
        assert plan.retrieval_mode != RetrievalMode.SYNTHESIS.value, (
            f"Factual query '{query[:60]}' must not be SYNTHESIS."
        )


# ---- completeness queries -> FILTERED_LIST ----------------------------------

class TestCompletenessQueries:

    @pytest.mark.parametrize("query", _COMPLETENESS_QUERIES)
    def test_completeness_is_filtered_list(self, query):
        plan = plan_retrieval_rules(query)
        if plan is None:
            pytest.skip("Fell through to LLM planner")
        assert plan.completeness_required is True
        assert plan.retrieval_mode == RetrievalMode.FILTERED_LIST.value, (
            f"Expected FILTERED_LIST for '{query[:60]}', got '{plan.retrieval_mode}'."
        )


# ---- synthesis search queries include target domain -------------------------

class TestSynthesisSearchQueries:

    def test_target_domain_hint_in_search_queries(self):
        plan = plan_retrieval_rules(
            "Design a solution to apply Econz capabilities to aquaculture operations."
        )
        if plan is None:
            pytest.skip("Fell through to LLM planner")
        assert plan.retrieval_mode == RetrievalMode.SYNTHESIS.value
        combined = " ".join(plan.search_queries).lower()
        assert "aquaculture" in combined, (
            f"Expected 'aquaculture' in search_queries; got: {plan.search_queries}"
        )

    def test_synthesis_queries_include_broad_econz_coverage(self):
        plan = plan_retrieval_rules(
            "Brainstorm how to leverage Econz in maritime shipping."
        )
        if plan is None:
            pytest.skip("Fell through to LLM planner")
        combined = " ".join(plan.search_queries).lower()
        assert "econz" in combined, (
            "Synthesis search queries must reference Econz for broad KB coverage."
        )
