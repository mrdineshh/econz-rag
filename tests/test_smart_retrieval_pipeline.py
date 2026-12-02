"""The smart retrieval switch inside the real turn: what reaches the search."""
import pytest

from src.conversation import conversational_pipeline as cp
from src.conversation import need_reader

QUESTION = ("i have a client who works in some large scale business and wants to store all his customer and deal "
            "information properly, do we have anything on that")


class _Searched(Exception):
    """Stops the turn once the search has been asked for."""


def _search_of(monkeypatch, question: str) -> dict:
    seen: dict = {}

    def _capture(*args, **kwargs):
        seen.update(kwargs)
        raise _Searched()

    monkeypatch.setattr(cp, "retrieve_evidence", _capture)
    monkeypatch.setattr(cp, "retrieve_evidence_multi_query", _capture)
    try:
        cp.process_conversation_turn(question, conversation_id=f"smart-{abs(hash((question, str(seen))))}")
    except _Searched:
        pass
    assert seen, "the turn never searched"
    return seen


@pytest.fixture
def need(monkeypatch):
    found = need_reader.Need(need="a CRM to keep customer and deal records", capabilities=["track deals"],
                             search_queries=["customer relationship management"], needs_extra_searches=True)
    monkeypatch.setattr(need_reader, "read_need", lambda *a, **k: found)
    return found


def test_switched_on_the_search_has_no_guessed_industry(monkeypatch, need):
    monkeypatch.setenv("SMART_RETRIEVAL", "true")
    seen = _search_of(monkeypatch, QUESTION)
    assert not seen.get("filters")
    assert not seen["plan"].structured_filters and not seen["plan"].target_industries
    assert "customer relationship management" in seen["queries"]


def test_switched_on_an_industry_the_person_set_filters(monkeypatch, need):
    monkeypatch.setenv("SMART_RETRIEVAL", "true")
    need.industry_only = "Healthcare"
    assert _search_of(monkeypatch, "show only healthcare use cases")["filters"] == {"industry": "Healthcare"}


def test_switched_off_nothing_is_read(monkeypatch):
    def _fail(*a, **k):
        raise AssertionError("read_need called while smart retrieval is off")
    monkeypatch.setattr(need_reader, "read_need", _fail)
    _search_of(monkeypatch, QUESTION)
