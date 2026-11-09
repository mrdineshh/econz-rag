"""
tests/test_scope_gate_gaps.py

A request the scope gate refuses is recorded as an unanswered question, so the administrator can see which
topics the library is missing (scripts/answer_report.py) and decide what to write next.
"""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.conversation.conversation_models import ConversationResponse, ResolvedQuery, TurnIntent
from src.generation.scope_gate import ScopeVerdict, out_of_scope_response
from src.storage.chat_store import init_chat_tables
from src.storage.feedback_store import summary

DCGC = "Create a use case for Digital Campus on Google Cloud 4.0 for students and faculty"


@pytest.fixture()
def server_module(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'gaps.db'}")
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-key")
    monkeypatch.setattr("src.retrieval.reranker._get_model", lambda: None)
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: None)
    init_chat_tables()
    import api.server as server

    server.app.dependency_overrides[server.get_current_uid] = lambda: "u1"
    yield server
    server.app.dependency_overrides.clear()


def _refused_turn():
    resolved = ResolvedQuery(original_user_query=DCGC, standalone_query=DCGC, turn_intent=TurnIntent.NEW_QUERY)
    return ConversationResponse(
        conversation_id="c", turn_id=1, user_query=DCGC, resolved_query=resolved,
        grounded_response=out_of_scope_response(DCGC, ScopeVerdict("NONE", reasoning="not covered")),
        evidence_package=None,
    )


def test_a_refused_request_is_shown_as_out_of_scope_and_logged_as_a_gap(server_module, monkeypatch):
    monkeypatch.setattr(server_module, "process_conversation_turn", lambda **kw: _refused_turn())
    client = TestClient(server_module.app)
    for session in ("s1", "s2"):                                     # two people ask for the same missing topic
        res = client.post("/api/generate", json={"query": DCGC, "session_id": session})
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["output_type"] == "out_of_domain" and body["status_badge"] == "Out of Scope"
        text = body["response"]["user_facing"]["formatted_markdown"]
        assert "administrator" in text
        assert "Here's what I can help with" not in text             # the refusal is not padded with generic help

    gaps = summary(days=1)["unanswered_questions"]
    assert gaps and gaps[0]["query"] == DCGC and gaps[0]["n"] == 2   # grouped and ranked by how often it was asked
