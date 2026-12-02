"""
tests/test_streaming_endpoints.py

POST /api/generate/stream and POST /api/deliverable/revise (Server-Sent Events).

Streaming behaviour (incremental delivery, disconnect -> cancel) is verified against a real
uvicorn server on a loopback port, because Starlette's in-process TestClient buffers whole
responses and cannot prove that bytes arrive before the handler finishes.
No live LLM / vector-store calls: the pipeline entry points are replaced with fakes.
"""
from __future__ import annotations

import json
import socket
import threading
import time
from contextlib import contextmanager

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from src.conversation.conversation_models import (
    ConversationResponse,
    ResolvedQuery,
    TurnIntent,
)
from src.generation.content_agent.models import DeliverableContent, DeliverableType
from src.generation.grounded_generation_pipeline import GenerationCancelled
from src.generation.intent_classifier import IntentType
from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedResponse, GroundedSection
from src.storage.chat_store import get_conversation_history, init_chat_tables

UID = "stream_test_user"


@pytest.fixture(autouse=True)
def _isolated_db(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'stream.db'}")
    init_chat_tables()


@pytest.fixture()
def server_module(monkeypatch):
    import api.server as server

    # The app's startup hook pre-warms a local reranker model and the Gemini client;
    # neither is needed (or wanted) here.
    monkeypatch.setattr("src.retrieval.reranker._get_model", lambda: None)
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: None)
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-drive-encryption-key")   # required at startup

    server.app.dependency_overrides[server.get_current_uid] = lambda: UID
    yield server
    server.app.dependency_overrides.clear()


def _chat_conv_response(text: str, query: str = "hi") -> ConversationResponse:
    section = GroundedSection(
        label="Response",
        claims=[CitedClaim(text=text, level=EvidenceLevel.UNSUPPORTED, chunk_ids=[], validation_note="CHAT")],
    )
    grounded = GroundedResponse(
        query=query, intent=IntentType.CHAT.value, sections=[section], flagged_claims=[],
        is_grounded=False, out_of_scope=False, chunk_ids_used=[],
        evidence_summary={"FACT": 0, "DERIVED": 0, "UNSUPPORTED": 0, "total": 0},
        generation_model="fake", generation_latency_ms=1.0,
    )
    resolved = ResolvedQuery(original_user_query=query, standalone_query=query, turn_intent=TurnIntent.CHAT)
    return ConversationResponse(
        conversation_id="c", turn_id=1, user_query=query, resolved_query=resolved,
        grounded_response=grounded, evidence_package=None,
    )


def _parse_sse(raw: str):
    events = []
    for block in raw.split("\n\n"):
        name, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if name:
            events.append((name, data))
    return events


# ── Real-socket server for incremental-delivery tests ─────────────────────────

@contextmanager
def _live_server(app):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started, "uvicorn did not start"
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def _iter_events(response: httpx.Response):
    name = None
    for line in response.iter_lines():
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: ") and name:
            yield name, json.loads(line[6:])
            name = None


# ── 1/2/3: first content arrives before generation finishes, chunks ordered ───

def test_first_delta_arrives_before_generation_finishes(server_module, monkeypatch):
    release = threading.Event()
    finished = threading.Event()

    def fake_turn(**kw):
        kw["progress"]("understanding", "Understanding your request")
        kw["on_delta"]("Hello ")
        assert release.wait(10), "test never released the generator"
        kw["on_delta"]("there, ")
        kw["on_delta"]("friend.")
        finished.set()
        return _chat_conv_response("Hello there, friend.")

    monkeypatch.setattr(server_module, "process_conversation_turn", fake_turn)

    with _live_server(server_module.app) as base:
        with httpx.stream("POST", f"{base}/api/generate/stream", json={"query": "hi", "session_id": "s_live"}, timeout=15) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            seen, deltas = [], []
            for name, data in _iter_events(resp):
                seen.append(name)
                if name == "delta":
                    deltas.append(data["text"])
                    if len(deltas) == 1:
                        # First usable content is on the wire while generation is still blocked.
                        assert not finished.is_set()
                        release.set()
                if name == "result":
                    result = data

    assert seen[0] == "meta"
    assert seen.index("status") < seen.index("delta") < seen.index("result")
    assert deltas == ["Hello ", "there, ", "friend."]            # ordered, none duplicated or lost
    assert "".join(deltas) == result["response"]["chat_response"]  # streamed text == final text
    assert result["session_id"] == "s_live"


# ── 5: error mid-stream -> error event, nothing persisted, never a success ────

def test_error_mid_stream_is_reported_and_not_persisted(server_module, monkeypatch):
    def fake_turn(**kw):
        kw["on_delta"]("Partial ")
        raise RuntimeError("model connection reset")

    monkeypatch.setattr(server_module, "process_conversation_turn", fake_turn)
    client = TestClient(server_module.app)
    res = client.post("/api/generate/stream", json={"query": "hi", "session_id": "s_err"})
    events = _parse_sse(res.text)
    names = [n for n, _ in events]
    assert "error" in names and "result" not in names
    # the client gets a generic message; the internal detail ("model connection reset") stays in the log
    assert dict(events)["error"]["message"] == "Something went wrong while answering. Please try again."
    assert dict(events)["error"]["request_id"]
    assert "model connection reset" not in json.dumps(events)
    assert get_conversation_history("s_err", UID) == []


# ── 5: client disconnect cancels the worker and nothing is saved ──────────────

def test_disconnect_cancels_generation_and_skips_persistence(server_module, monkeypatch):
    observed = {"cancelled": False}
    started = threading.Event()

    def fake_turn(**kw):
        kw["on_delta"]("one ")
        started.set()
        deadline = time.time() + 10
        while time.time() < deadline:
            if kw["cancel_event"].is_set():
                observed["cancelled"] = True
                raise GenerationCancelled()
            time.sleep(0.02)
        return _chat_conv_response("one two")

    monkeypatch.setattr(server_module, "process_conversation_turn", fake_turn)

    with _live_server(server_module.app) as base:
        with httpx.stream("POST", f"{base}/api/generate/stream", json={"query": "hi", "session_id": "s_cancel"}, timeout=15) as resp:
            for name, _ in _iter_events(resp):
                if name == "delta":
                    break          # leaving the block closes the connection mid-stream
        deadline = time.time() + 10
        while not observed["cancelled"] and time.time() < deadline:
            time.sleep(0.05)

    assert observed["cancelled"], "worker was never told the client went away"
    assert get_conversation_history("s_cancel", UID) == []


# ── 8: failed-validation deliverable is never presented as a validated one ────

def test_failed_deliverable_is_not_exposed_as_validated(server_module, monkeypatch):
    conv = _chat_conv_response("Done.")
    failed = DeliverableContent(
        type=DeliverableType.PITCH, format="error",
        content={"error": "failed"}, validation_status="FAIL",
        validation_issues=["Unsupported figure(s) not found in the provided evidence: ['45%']"],
    )
    monkeypatch.setattr(server_module, "process_conversation_turn", lambda **kw: conv.model_copy(update={"deliverables": [failed]}))
    client = TestClient(server_module.app)
    events = _parse_sse(client.post("/api/generate/stream", json={"query": "pitch", "session_id": "s_fail"}).text)
    result = dict(events)["result"]
    assert result["deliverable"] is None                      # not handed to the PitchCard
    assert result["validation"]["status"] == "FAIL"
    assert result["validation"]["issues"]


# ── 7: citations / grounding metadata stay attached to their own response ─────

def test_stream_result_matches_blocking_endpoint_contract(server_module, monkeypatch):
    monkeypatch.setattr(server_module, "process_conversation_turn", lambda **kw: _chat_conv_response("Same text."))
    client = TestClient(server_module.app)
    blocking = client.post("/api/generate", json={"query": "hi", "session_id": "s_a"}).json()
    streamed = dict(_parse_sse(client.post("/api/generate/stream", json={"query": "hi", "session_id": "s_b"}).text))["result"]
    assert set(blocking) == set(streamed)
    assert blocking["response"]["provenance"].keys() == streamed["response"]["provenance"].keys()
    assert streamed["response"]["chat_response"] == "Same text."
    # each stream persisted exactly one turn into its own session
    assert len(get_conversation_history("s_a", UID)) == 1
    assert len(get_conversation_history("s_b", UID)) == 1


def test_stream_rejects_empty_query_and_foreign_session(server_module):
    client = TestClient(server_module.app)
    assert client.post("/api/generate/stream", json={"query": "   "}).status_code == 400

    from src.storage.chat_store import create_or_get_conversation
    create_or_get_conversation("s_owned_by_other", "someone_else")
    assert client.post("/api/generate/stream", json={"query": "hi", "session_id": "s_owned_by_other"}).status_code == 403


# ── Revision endpoint ─────────────────────────────────────────────────────────

PITCH = {
    "opening": "Defects slip through manual checks.",
    "positioning": "Vision-assisted inspection.",
    "discovery_questions": ["How do you inspect today?"],
    "value_proposition": "Fewer escapes.",
    "objection_handling": [],
    "differentiation": "",
    "close": "Can we meet next week?",
}


def test_revise_endpoint_streams_validated_result(server_module, monkeypatch):
    seen = {}

    def fake_execute(**kw):
        seen.update(kw)
        kw["progress"]("drafting", "Revising and validating the pitch")
        return {"type": "PITCH", "format": "json", "content": {**PITCH, "close": "Shall we book 20 minutes?"},
                "validation": {"status": "PASS", "issues": []}}

    monkeypatch.setattr(server_module, "execute_revision", fake_execute)
    monkeypatch.setattr(server_module, "get_turn_chunk_ids", lambda session_id, uid: {"c1", "c2"})
    client = TestClient(server_module.app)
    body = {
        "session_id": "s_rev", "action": "revise", "original_query": "pitch for plant managers",
        "chunk_ids": ["c1", "c2"], "instruction": "make the close more compelling", "current_content": PITCH,
    }
    events = _parse_sse(client.post("/api/deliverable/revise", json=body).text)
    names = [n for n, _ in events]
    assert names[0] == "meta" and names[-1] == "result"
    result = dict(events)["result"]
    assert result["deliverable"]["content"]["close"] == "Shall we book 20 minutes?"
    assert result["validation"]["status"] == "PASS"
    # the request's current draft + instruction + evidence ids reached the revision layer
    assert seen["current_content"] == PITCH and seen["instruction"] == body["instruction"]
    assert seen["chunk_ids"] == ["c1", "c2"] and seen["action"] == "revise"


def test_failed_revision_streams_error_and_no_result(server_module, monkeypatch):
    from src.generation.content_agent.revision import RevisionError

    def fake_execute(**kw):
        raise RevisionError("The new version did not pass validation, so your current draft was kept.", issues=["x"])

    monkeypatch.setattr(server_module, "execute_revision", fake_execute)
    client = TestClient(server_module.app)
    events = _parse_sse(client.post("/api/deliverable/revise", json={
        "session_id": "s_rev2", "original_query": "q", "instruction": "shorter", "current_content": PITCH,
    }).text)
    names = [n for n, _ in events]
    assert "error" in names and "result" not in names
    assert "current draft was kept" in dict(events)["error"]["message"]
    assert dict(events)["error"]["issues"] == ["x"]


def test_revise_endpoint_enforces_session_ownership(server_module):
    from src.storage.chat_store import create_or_get_conversation
    create_or_get_conversation("s_other_rev", "someone_else")
    client = TestClient(server_module.app)
    res = client.post("/api/deliverable/revise", json={
        "session_id": "s_other_rev", "original_query": "q", "instruction": "x", "current_content": PITCH,
    })
    assert res.status_code == 403

def test_revise_rejects_evidence_from_another_conversation(server_module, monkeypatch):
    monkeypatch.setattr(server_module, "get_turn_chunk_ids", lambda session_id, uid: {"c1"})
    called = []
    monkeypatch.setattr(server_module, "execute_revision", lambda **kw: called.append(kw))
    client = TestClient(server_module.app)
    res = client.post("/api/deliverable/revise", json={
        "session_id": "s_ev", "original_query": "q", "instruction": "shorter",
        "current_content": PITCH, "chunk_ids": ["c1", "someone-elses-chunk"],
    })
    assert res.status_code == 403
    assert not called          # nothing reached the model


def test_revise_enforces_input_limits(server_module):
    client = TestClient(server_module.app)
    base = {"session_id": "s_lim", "original_query": "q", "instruction": "x", "current_content": PITCH}
    assert client.post("/api/deliverable/revise", json={**base, "instruction": "x" * 2001}).status_code == 422
    assert client.post("/api/deliverable/revise", json={**base, "chunk_ids": [f"c{i}" for i in range(51)]}).status_code == 422
    assert client.post("/api/deliverable/revise", json={**base, "current_content": {"a": "y" * 70_000}}).status_code == 422
    assert client.post("/api/generate/stream", json={"query": "q" * 8001}).status_code == 422


def test_per_user_concurrent_stream_cap(server_module, monkeypatch):
    monkeypatch.setattr(server_module, "MAX_STREAMS_PER_USER", 1)
    server_module._acquire_stream_slot("capped-user")
    try:
        with pytest.raises(Exception) as exc:
            server_module._acquire_stream_slot("capped-user")
        assert getattr(exc.value, "status_code", None) == 429
        server_module._acquire_stream_slot("another-user")       # other users are unaffected
        server_module._release_stream_slot("another-user")
    finally:
        server_module._release_stream_slot("capped-user")
    server_module._acquire_stream_slot("capped-user")            # slot is free again after release
    server_module._release_stream_slot("capped-user")