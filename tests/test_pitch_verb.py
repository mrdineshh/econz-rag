"""'pitch' as a verb ("where I can pitch it") is not a request for a sales pitch."""
import pytest

from src.conversation.query_understanding_agent import (
    QueryCategory, _fast_path, _normalize_text, _pitch_verb_to_plain, understand_query,
)
from src.generation.content_agent.deliverable_classifier import _rule_pass


VERB_USES = [
    "give me the use case where i can pitch it a hospitality,food and beverage company. where there should be realted to ai",
    "what can I pitch to a retail bank",
    "I want to pitch AI to a manufacturer, what use cases fit",
    "which use cases could we pitch to airlines",
    "I plan to pitch to a hospital group, what fits best",
]

PITCH_REQUESTS = [
    "generate a sales pitch for hospitality",
    "can u generate a pitch",
    "give me a pitch for a hospitality company",
    "write the pitch deck for banking",
    "I want a call script for retail",
]


@pytest.mark.parametrize("query", VERB_USES)
def test_verb_use_is_rewritten_without_the_keyword(query):
    plain = _pitch_verb_to_plain(query)
    assert "pitch" not in plain.lower()
    assert "sell" in plain.lower() or "selling" in plain.lower()


@pytest.mark.parametrize("query", PITCH_REQUESTS)
def test_real_pitch_requests_are_left_alone(query):
    assert _pitch_verb_to_plain(query) == query


@pytest.mark.parametrize("query", VERB_USES)
def test_a_verb_use_is_not_routed_as_a_deliverable(query):
    result = _fast_path(_pitch_verb_to_plain(query), _normalize_text(_pitch_verb_to_plain(query)), "")
    # either a plain question handled here, or None (handed to the language-model agent)
    assert result is None or result.category not in (QueryCategory.DELIVERABLE, QueryCategory.DELIVERABLE_FOLLOWUP)
    assert result is None or not result.deliverable_types


@pytest.mark.parametrize("query", VERB_USES)
def test_the_deliverable_classifier_finds_no_pitch_in_a_verb_use(query):
    matched, _excluded, _conf = _rule_pass(query)
    assert not matched


@pytest.mark.parametrize("query", PITCH_REQUESTS)
def test_real_pitch_requests_still_produce_a_pitch(query):
    result = understand_query(query)
    assert result.category in (QueryCategory.DELIVERABLE, QueryCategory.DELIVERABLE_FOLLOWUP)
    assert "PITCH" in [str(t).split(".")[-1] for t in result.deliverable_types]
