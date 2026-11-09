"""Feedback and answer-event storage, and the /api/feedback endpoint."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.storage import chat_store, feedback_store
from tests.test_answer_consistency import server_module  # noqa: F401  (fixture: app on a temporary SQLite database)


def test_rating_is_stored_once_per_answer_and_can_change(server_module):
    chat_store.init_chat_tables()
    feedback_store.record_feedback("u1", "s1", 1, "up", "", "q")
    feedback_store.record_feedback("u1", "s1", 1, "down", "wrong industry", "q")
    s = feedback_store.summary(days=1)
    assert s["thumbs_up"] == 0 and s["thumbs_down"] == 1
    assert s["disliked_questions"][0]["reason"] == "wrong industry"
    with pytest.raises(ValueError):
        feedback_store.record_feedback("u1", "s1", 1, "meh")


def test_events_feed_the_unanswered_and_slow_lists(server_module):
    chat_store.init_chat_tables()
    feedback_store.record_event("u1", "s1", "what is xyzzy", "OUT_OF_SCOPE", "out_of_domain", 0, 0, True, 900)
    feedback_store.record_event("u1", "s1", "use cases for retail", "USE_CASE_DISCOVERY", "case_study", 12, 4, False, 31000)
    s = feedback_store.summary(days=1)
    assert s["answers"] == 2 and s["no_answer"] == 1
    assert s["unanswered_questions"][0]["query"] == "what is xyzzy"
    assert s["slowest_questions"][0]["latency_ms"] == 31000


def test_recording_an_event_never_raises(monkeypatch):
    monkeypatch.setattr(feedback_store, "get_db_connection", lambda: (_ for _ in ()).throw(RuntimeError("db down")))
    feedback_store.record_event("u", "s", "q", "i", "o", 1, 1, False, 1)      # must simply return


def test_feedback_endpoint_requires_a_real_turn_the_user_owns(server_module):
    client = TestClient(server_module.app)
    server_module.app.dependency_overrides[server_module.get_current_uid] = lambda: "u1"
    try:
        # no such conversation
        r = client.post("/api/feedback", json={"session_id": "nope", "turn_number": 1, "rating": "up"})
        assert r.status_code == 403
        # bad rating is rejected before anything is stored
        r = client.post("/api/feedback", json={"session_id": "s1", "turn_number": 1, "rating": "maybe"})
        assert r.status_code == 422
        chat_store.create_or_get_conversation("s1", "u1", "t")
        chat_store.save_message_turn(session_id="s1", user_id="u1", user_query="hello?", output_type="chat",
                                     response={}, sources=[], related_files=[], include_email=False, include_deck=False,
                                     source_quality_note="x", company_context=None)
        ok = client.post("/api/feedback", json={"session_id": "s1", "turn_number": 1, "rating": "down", "reason": "too long"})
        assert ok.status_code == 200
        assert client.post("/api/feedback", json={"session_id": "s1", "turn_number": 5, "rating": "up"}).status_code == 404
        # another user cannot rate it
        server_module.app.dependency_overrides[server_module.get_current_uid] = lambda: "u2"
        assert client.post("/api/feedback", json={"session_id": "s1", "turn_number": 1, "rating": "up"}).status_code == 403
    finally:
        server_module.app.dependency_overrides.clear()
