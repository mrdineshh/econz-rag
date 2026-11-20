"""
tests/test_deliverable_quota.py

A user gets a daily allowance of NEW presentations (5) and documents (3), counted by calendar day in India time. A new one takes a slot
before any model call; asking the same request again, editing the deliverable just made, and revising it are free (revisions of one item
are capped); a build that fails gives its slot back; the count survives in the database, not in memory.
"""
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.storage import deliverable_quota as dq
from src.storage.deliverable_quota import DeliverableQuotaExceeded


@pytest.fixture(autouse=True)
def _db(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'quota.db'}")
    for name in ("DELIVERABLE_PPT_PER_DAY", "DELIVERABLE_DOC_PER_DAY", "DELIVERABLE_REVISIONS_PER_ITEM"):
        monkeypatch.delenv(name, raising=False)
    from src.storage.chat_store import init_chat_tables
    init_chat_tables()


def _use(user, kind, n, session="s"):
    for i in range(n):
        dq.claim(user, kind, dq.item_key(session, f"request number {i}"))


# ── the allowance ─────────────────────────────────────────────────────────────

def test_five_presentations_and_three_documents_a_day():
    _use("u1", "presentation", 5)
    with pytest.raises(DeliverableQuotaExceeded) as e:
        dq.claim("u1", "presentation", dq.item_key("s", "a sixth one"))
    assert "5 presentations" in e.value.message and "midnight" in e.value.message and e.value.kind == "presentation"
    _use("u1", "document", 3)                                      # documents have their own allowance
    with pytest.raises(DeliverableQuotaExceeded) as e:
        dq.claim("u1", "document", dq.item_key("s", "a fourth one"))
    assert "3 documents" in e.value.message


def test_each_user_has_their_own_allowance():
    _use("u1", "presentation", 5)
    assert dq.claim("u2", "presentation", dq.item_key("s", "mine")) == (True, True)


def test_the_same_request_again_is_free_whatever_the_case_spacing_or_punctuation():
    first = dq.claim("u1", "presentation", dq.item_key("s", "Make a deck on fraud detection!"))
    again = dq.claim("u1", "presentation", dq.item_key("s", "  make a deck  on FRAUD detection "))
    assert first == (True, True) and again == (True, False)
    assert dq.usage("u1")["presentation"]["used"] == 1
    assert dq.claim("u1", "presentation", dq.item_key("other-session", "make a deck on fraud detection")) == (True, True)   # another conversation


def test_a_request_that_already_holds_a_slot_still_works_when_the_allowance_is_used_up():
    _use("u1", "presentation", 5)
    assert dq.claim("u1", "presentation", dq.item_key("s", "request number 2")) == (True, False)       # regenerate: free


def test_the_count_resets_on_the_next_day(monkeypatch):
    _use("u1", "presentation", 5)
    monkeypatch.setattr(dq, "today", lambda: "2099-01-02")
    assert dq.claim("u1", "presentation", dq.item_key("s", "tomorrow")) == (True, True)
    assert dq.usage("u1")["presentation"]["used"] == 1


def test_the_day_is_the_calendar_day_in_india(monkeypatch):
    from datetime import datetime, timezone

    class _Clock:
        @staticmethod
        def now(tz=None):                                           # 20:00 UTC on the 19th is 01:30 on the 20th in India
            return datetime(2026, 11, 19, 20, 0, tzinfo=timezone.utc).astimezone(tz)
    monkeypatch.setattr(dq, "datetime", _Clock)
    assert dq.today() == "2026-11-20"


def test_a_failed_build_gives_its_slot_back():
    quota = dq.UserQuota("u1", "s")
    _use("u1", "presentation", 4)
    taken = quota.claim("PRESENTATION", "the fifth")
    assert taken and dq.usage("u1")["presentation"]["left"] == 0
    quota.release(taken)
    assert dq.usage("u1")["presentation"]["left"] == 1


def test_only_presentations_and_documents_are_limited():
    assert [dq.kind_of(t) for t in ("PRESENTATION", "document", "ONE_PAGER", "ONE_SLIDE")] == ["presentation", "document", "document", "document"]
    assert dq.kind_of("EMAIL") is None and dq.kind_of("PITCH") is None and dq.kind_of("") is None
    quota = dq.UserQuota("u1", "s")
    assert quota.claim("EMAIL", "write an email") is None and dq.usage("u1")["presentation"]["used"] == 0


def test_the_limits_can_be_changed_or_switched_off(monkeypatch):
    monkeypatch.setenv("DELIVERABLE_PPT_PER_DAY", "2")
    _use("u1", "presentation", 2)
    with pytest.raises(DeliverableQuotaExceeded):
        dq.claim("u1", "presentation", dq.item_key("s", "third"))
    monkeypatch.setenv("DELIVERABLE_PPT_PER_DAY", "0")             # 0 = no limit
    _use("u1", "presentation", 20, session="t")
    assert dq.usage("u1")["presentation"]["limit"] == 0 and dq.usage("u1")["presentation"]["left"] is None


def test_a_storage_problem_never_blocks_the_user(monkeypatch):
    def boom():
        raise RuntimeError("database down")
    monkeypatch.setattr(dq, "get_db_connection", boom)
    assert dq.claim("u1", "presentation", "k") == (True, False)
    dq.release("u1", "presentation", "k")                           # does not raise
    assert dq.usage("u1")["presentation"]["used"] == 0


# ── revisions ─────────────────────────────────────────────────────────────────

def test_revising_an_item_is_free_but_capped_per_item(monkeypatch):
    monkeypatch.setenv("DELIVERABLE_REVISIONS_PER_ITEM", "3")
    key = dq.item_key("s", "make a deck on fraud")
    dq.claim("u1", "presentation", key)
    for _ in range(3):
        dq.use_revision("u1", "presentation", key)
    with pytest.raises(DeliverableQuotaExceeded) as e:
        dq.use_revision("u1", "presentation", key)
    assert "revised 3 times" in e.value.message
    assert dq.usage("u1")["presentation"]["used"] == 1             # none of that used another slot
    other = dq.item_key("s", "a different deck")
    dq.claim("u1", "presentation", other)
    dq.use_revision("u1", "presentation", other)                    # another item has its own count


def test_revising_something_made_on_an_earlier_day_takes_a_slot_like_a_new_request(monkeypatch):
    key = dq.item_key("s", "yesterday's deck")
    dq.claim("u1", "presentation", key)
    monkeypatch.setattr(dq, "today", lambda: "2099-01-02")
    dq.use_revision("u1", "presentation", key)
    assert dq.usage("u1")["presentation"]["used"] == 1
    _use("u2", "presentation", 5)
    with pytest.raises(DeliverableQuotaExceeded):                   # and it is refused when there is no slot left
        dq.use_revision("u2", "presentation", dq.item_key("s", "an old deck"))


# ── in the pipeline: before any model call ────────────────────────────────────

class _Quota:
    def __init__(self, error=None):
        self.error, self.claims, self.released = error, [], []

    def claim(self, dtype, request):
        self.claims.append((dtype, request))
        if self.error:
            raise self.error
        return ("presentation", "k")

    def release(self, taken):
        self.released.append(taken)


DECK_REQUEST = "make a presentation on manufacturing quality inspection"


def _new_deck(quota, agent_override=None):
    from src.conversation import query_understanding_agent as qua
    from src.conversation.conversation_models import ConversationState
    from tests.test_routing_and_context import _turn
    return _turn(DECK_REQUEST, ConversationState(conversation_id="t"), understanding_category=qua.QueryCategory.DELIVERABLE,
                 quota=quota, agent_override=agent_override)


def test_a_new_deck_takes_a_slot_before_the_content_agent_runs():
    quota = _Quota()
    response, made, _, _ = _new_deck(quota)
    assert [c[0] for c in quota.claims] == ["PRESENTATION"] and quota.claims[0][1] == DECK_REQUEST
    assert made["type"].value == "PRESENTATION" and quota.released == []


def test_when_the_allowance_is_used_up_no_model_call_is_spent_on_the_deck():
    quota = _Quota(DeliverableQuotaExceeded("You've used today's 5 presentations."))
    agent_calls = []
    with pytest.raises(DeliverableQuotaExceeded):
        _new_deck(quota, agent_override=lambda **kw: agent_calls.append(kw))
    assert len(quota.claims) == 1 and agent_calls == []              # refused before the content agent (the model calls) ran


def test_editing_the_deck_just_made_is_free():
    from src.generation.content_agent.models import DeliverableContent
    from tests.test_capability_and_slide_edit import CONTEXT, DECK, _stub
    from tests.test_routing_and_context import _reading, _state, _turn
    quota = _Quota()
    state = _state(("make a deck on manufacturing quality inspection", _stub()), context=CONTEXT)
    with patch("src.generation.content_agent.agent.ContentAgent.revise_deliverable",
               side_effect=lambda **kw: DeliverableContent(type=kw["deliverable_type"], format="json", validation_status="PASS", content=DECK)):
        _turn("change slide 2 to talk about cost of rework", state, reading=_reading("rework"), quota=quota)
    assert quota.claims == []                                           # a revision never takes a slot


def test_a_build_that_fails_validation_gives_its_slot_back():
    from src.generation.content_agent.models import DeliverableContent
    quota = _Quota()

    def failing(**kw):
        return DeliverableContent(type=kw["deliverable_type"], format="json", validation_status="FAIL", content={}, validation_issues=["bad"])

    _new_deck(quota, agent_override=failing)
    assert len(quota.claims) == 1 and quota.released == [("presentation", "k")]


# ── over HTTP ─────────────────────────────────────────────────────────────────

@pytest.fixture()
def server_module(monkeypatch):
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-key")
    monkeypatch.delenv("ADMIN_EMAILS", raising=False)
    from src.utils import rate_limit
    monkeypatch.setattr(rate_limit, "_LIMITER", rate_limit.RateLimiter())
    monkeypatch.setenv("RATE_LIMIT_CHAT_PER_MIN", "0")
    monkeypatch.setenv("RATE_LIMIT_REVISE_PER_MIN", "0")
    monkeypatch.setattr("src.retrieval.reranker._get_model", lambda: None)
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: None)
    import api.server as server
    from fastapi import Request

    async def who(request: Request) -> str:
        return request.headers.get("X-User", "user-1")

    server.app.dependency_overrides[server.get_current_uid] = who
    server._USER_CONTACTS.clear()
    yield server
    server.app.dependency_overrides.clear()
    server._USER_CONTACTS.clear()


def test_the_chat_route_answers_429_with_the_message_when_the_allowance_is_used_up(server_module, monkeypatch):
    def over(**kw):
        assert kw["quota"].user_id == "user-1"                         # the user's own allowance is passed in
        raise DeliverableQuotaExceeded("You've used today's 5 presentations. The allowance resets at midnight (India time).")
    monkeypatch.setattr(server_module, "process_conversation_turn", over)
    res = TestClient(server_module.app, headers={"X-User": "user-1"}).post(
        "/api/generate", json={"query": DECK_REQUEST, "session_id": "s1"})
    assert res.status_code == 429 and "5 presentations" in res.json()["detail"]


def test_the_stream_reports_it_as_an_error_event_the_user_can_read(server_module, monkeypatch):
    def over(**kw):
        raise DeliverableQuotaExceeded("You've used today's 5 presentations.")
    monkeypatch.setattr(server_module, "process_conversation_turn", over)
    res = TestClient(server_module.app, headers={"X-User": "user-1"}).post(
        "/api/generate/stream", json={"query": DECK_REQUEST, "session_id": "s2"})
    body = res.text
    assert "event: error" in body and "5 presentations" in body and '"status": 429' in body


def test_revising_a_deck_is_refused_after_the_per_item_cap(server_module, monkeypatch):
    monkeypatch.setenv("DELIVERABLE_REVISIONS_PER_ITEM", "2")
    monkeypatch.setattr(server_module, "get_turn_chunk_ids", lambda *a, **k: set())
    monkeypatch.setattr(server_module, "create_or_get_conversation", lambda *a, **k: None)
    monkeypatch.setattr(server_module, "execute_revision", lambda **kw: {
        "type": "PRESENTATION", "format": "json", "content": {"slides": []}, "validation": {"status": "PASS"}})
    monkeypatch.setattr(server_module, "_build_deliverable_files", lambda *a, **k: {"drive": {"connected": False}})
    client = TestClient(server_module.app, headers={"X-User": "user-1"})
    payload = {"session_id": "s3", "action": "regenerate", "deliverable_type": "PRESENTATION", "original_query": DECK_REQUEST}
    outcomes = [client.post("/api/deliverable/revise", json=payload).text for _ in range(3)]
    assert all("event: result" in o for o in outcomes[:2])
    assert "event: error" in outcomes[2] and "revised 2 times" in outcomes[2]


def test_the_usage_route_says_what_is_left(server_module):
    _use("user-1", "presentation", 2)
    data = TestClient(server_module.app, headers={"X-User": "user-1"}).get("/api/deliverable/usage").json()
    assert data["presentation"] == {"used": 2, "limit": 5, "left": 3}
    assert data["document"] == {"used": 0, "limit": 3, "left": 3} and "midnight" in data["resets"]
