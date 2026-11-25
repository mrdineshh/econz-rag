"""
tests/test_use_case_requests.py

When a user asks for a use case the library does not have and is told to contact the administrator (or is given
ideas instead), the administrator is told someone is waiting: who asked, what for, and whether it is handled.
"""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import cfg
from src.conversation.conversation_models import ConversationResponse, ResolvedQuery, TurnIntent
from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedResponse, GroundedSection
from src.generation.scope_gate import ScopeVerdict, out_of_scope_response
from src.storage import request_store
from src.storage.chat_store import init_chat_tables

ADMIN_EMAIL = "vaishnavi.n@econz.net"
ASK = "Create a use case to cut emergency department waiting times at a hospital"


@pytest.fixture()
def server_module(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'requests.db'}")
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-key")
    monkeypatch.delenv("ADMIN_EMAILS", raising=False)
    from src.utils import rate_limit
    monkeypatch.setattr(rate_limit, "_LIMITER", rate_limit.RateLimiter())
    monkeypatch.setenv("RATE_LIMIT_CHAT_PER_MIN", "0")
    monkeypatch.setattr("src.retrieval.reranker._get_model", lambda: None)
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: None)
    init_chat_tables()
    import api.server as server
    from fastapi import Request

    async def who(request: Request) -> str:
        return request.headers.get("X-User", "user-1")

    server.app.dependency_overrides[server.get_current_uid] = who
    server._USER_CONTACTS.clear()
    server._VERIFIED_EMAILS.clear()
    for uid, name, email in (("admin-1", "Vaishnavi", ADMIN_EMAIL), ("user-1", "Asha", "asha@econz.net"),
                             ("user-2", "Ravi", "ravi@econz.net")):
        server._USER_CONTACTS[uid] = {"name": name, "email": email}
        server._VERIFIED_EMAILS[uid] = email
    yield server
    server.app.dependency_overrides.clear()
    server._USER_CONTACTS.clear()
    server._VERIFIED_EMAILS.clear()


def _client(server, who):
    return TestClient(server.app, headers={"X-User": who})


def _conv(grounded, query=ASK):
    resolved = ResolvedQuery(original_user_query=query, standalone_query=query, turn_intent=TurnIntent.NEW_QUERY)
    return ConversationResponse(conversation_id="c", turn_id=1, user_query=query, resolved_query=resolved,
                                grounded_response=grounded, evidence_package=None)


def _declined(query=ASK):
    return out_of_scope_response(query, ScopeVerdict("NONE", reasoning="not covered"))


def _needs_goal(query=ASK):
    return out_of_scope_response(query, ScopeVerdict("NONE"), message=cfg.NEED_UNCLEAR_MESSAGE)


def _ideas(query=ASK):
    claim = CitedClaim(text="Idea: forecast patient arrivals.", level=EvidenceLevel.DERIVED, chunk_ids=["RET-1"])
    return GroundedResponse(
        query=query, intent="CAPABILITY_IDEAS", sections=[GroundedSection(label="Forecast arrivals", claims=[claim])],
        is_grounded=True, out_of_scope=False, chunk_ids_used=["RET-1"],
        evidence_summary={"FACT": 0, "DERIVED": 1, "UNSUPPORTED": 0, "total": 1}, generation_model="fake", generation_latency_ms=1.0,
    )


def _normal(query=ASK):
    claim = CitedClaim(text="Challenge: x.", level=EvidenceLevel.FACT, chunk_ids=["c1"])
    return GroundedResponse(
        query=query, intent="USE_CASE_DISCOVERY", sections=[GroundedSection(label="Cloud", claims=[claim])],
        is_grounded=True, out_of_scope=False, chunk_ids_used=["c1"],
        evidence_summary={"FACT": 1, "DERIVED": 0, "UNSUPPORTED": 0, "total": 1}, generation_model="fake", generation_latency_ms=1.0,
    )


def _ask(server, monkeypatch, who, grounded, query=ASK):
    monkeypatch.setattr(server, "process_conversation_turn", lambda **kw: _conv(grounded, query))
    res = _client(server, who).post("/api/generate", json={"query": query, "session_id": f"s-{who}"})
    assert res.status_code == 200, res.text
    return res


def _inbox(server, status="open"):
    return _client(server, "admin-1").get(f"/api/admin/requests?status={status}").json()


# ── When the administrator is told ────────────────────────────────────────────

def test_a_declined_request_reaches_the_admin_with_who_and_what(server_module, monkeypatch):
    _ask(server_module, monkeypatch, "user-1", _declined())
    inbox = _inbox(server_module)
    [req] = inbox["requests"]
    assert inbox["counts"] == {"open": 1, "handled": 0}
    assert req["request"] == ASK and req["outcome"] == "declined" and req["status"] == "open"
    assert req["user_email"] == "asha@econz.net" and req["user_name"] == "Asha"
    assert req["asked_count"] == 1 and req["also_asked_by"] == 0 and req["created_at"]


def test_a_request_answered_with_ideas_is_also_passed_on(server_module, monkeypatch):
    _ask(server_module, monkeypatch, "user-1", _ideas())
    [req] = _inbox(server_module)["requests"]
    assert req["outcome"] == "ideas"                                   # the library still has no use case for it


def _no_match(query=ASK, error=""):
    """Out of scope for another reason: nothing in the library matched (empty error), or only a limitation notice."""
    claim = CitedClaim(text="No relevant documents found in knowledge base.", level=EvidenceLevel.UNSUPPORTED, chunk_ids=[])
    return GroundedResponse(
        query=query, intent="OUT_OF_SCOPE", sections=[GroundedSection(label="Response", claims=[claim])],
        is_grounded=False, out_of_scope=True, error=error, chunk_ids_used=[],
        evidence_summary={"FACT": 0, "DERIVED": 0, "UNSUPPORTED": 1, "total": 1}, generation_model="fake", generation_latency_ms=1.0,
    )


@pytest.mark.parametrize("error", ["", "LIMITATION: insufficient evidence for cross-domain synthesis."])
def test_every_kind_of_out_of_scope_answer_is_passed_on(server_module, monkeypatch, error):
    _ask(server_module, monkeypatch, "user-1", _no_match(error=error))
    [req] = _inbox(server_module)["requests"]
    assert req["outcome"] == "no_match" and req["request"] == ASK and req["user_email"] == "asha@econz.net"


def test_the_outcome_of_each_kind_of_answer():
    from api.server import _request_outcome
    assert _request_outcome(_declined()) == "declined"
    assert _request_outcome(_no_match()) == "no_match"
    assert _request_outcome(_needs_goal()) == "needs_goal"
    assert _request_outcome(_ideas()) == "ideas"
    assert _request_outcome(_normal()) is None
    for route in ("rework", "detail", "analysis"):                    # a rework of an earlier answer is not a new request
        assert _request_outcome(_declined(), route) is None and _request_outcome(_no_match(), route) is None


def test_a_topic_with_no_stated_goal_is_not_passed_on_until_the_user_answers(server_module, monkeypatch):
    # "What do you want to achieve?" is a question back to the user, not yet a request for anything. Their answer is (see
    # tests/test_request_filtering.py); recording the question as well filled the administrator's list with things nobody asked for.
    _ask(server_module, monkeypatch, "user-1", _needs_goal())
    assert _inbox(server_module, "all")["requests"] == []


def test_ordinary_answers_are_not_passed_on(server_module, monkeypatch):
    _ask(server_module, monkeypatch, "user-1", _normal(), query="Show me the cloud use cases")
    assert _inbox(server_module, "all")["requests"] == []


def test_the_same_person_asking_again_is_one_request_that_counts_up(server_module, monkeypatch):
    _ask(server_module, monkeypatch, "user-1", _declined())
    _ask(server_module, monkeypatch, "user-1", _declined(ASK.upper() + "?"), query=ASK.upper() + "?")   # case and punctuation differ
    [req] = _inbox(server_module)["requests"]
    assert req["asked_count"] == 2


def test_several_people_wanting_the_same_thing_is_visible(server_module, monkeypatch):
    _ask(server_module, monkeypatch, "user-1", _declined())
    _ask(server_module, monkeypatch, "user-2", _declined())
    requests = _inbox(server_module)["requests"]
    assert len(requests) == 2 and {r["also_asked_by"] for r in requests} == {1}      # each knows about the other
    assert {r["user_email"] for r in requests} == {"asha@econz.net", "ravi@econz.net"}


def test_a_failure_to_tell_the_admin_never_breaks_the_users_answer(server_module, monkeypatch):
    def broken():
        raise RuntimeError("database unavailable")
    monkeypatch.setattr(request_store, "get_db_connection", broken)
    res = _ask(server_module, monkeypatch, "user-1", _declined())
    assert res.json()["output_type"] == "out_of_domain"                # the user still gets their answer


# ── What the administrator can do ─────────────────────────────────────────────

def test_the_admin_can_mark_a_request_handled_and_reopen_it(server_module, monkeypatch):
    _ask(server_module, monkeypatch, "user-1", _declined())
    admin = _client(server_module, "admin-1")
    request_id = _inbox(server_module)["requests"][0]["id"]

    assert admin.post(f"/api/admin/requests/{request_id}/status", json={"status": "handled", "note": "Use case written: HC-001"}).status_code == 200
    assert _inbox(server_module)["requests"] == []
    [done] = _inbox(server_module, "handled")["requests"]
    assert done["status"] == "handled" and done["admin_note"] == "Use case written: HC-001"
    assert done["handled_by"] == ADMIN_EMAIL and done["handled_at"]
    assert admin.get("/api/admin/summary").json()["open_requests"] == 0

    assert admin.post(f"/api/admin/requests/{request_id}/status", json={"status": "open"}).status_code == 200
    assert _inbox(server_module, "all")["requests"][0]["handled_by"] == ""


def test_asking_again_after_it_was_handled_is_a_new_open_request(server_module, monkeypatch):
    _ask(server_module, monkeypatch, "user-1", _declined())
    request_id = _inbox(server_module)["requests"][0]["id"]
    _client(server_module, "admin-1").post(f"/api/admin/requests/{request_id}/status", json={"status": "handled"})
    _ask(server_module, monkeypatch, "user-1", _declined())            # it was not fixed for them
    assert _inbox(server_module)["counts"] == {"open": 1, "handled": 1}


def test_the_summary_gives_the_numbers_behind_the_badges(server_module, monkeypatch):
    _ask(server_module, monkeypatch, "user-1", _declined())
    _ask(server_module, monkeypatch, "user-2", _ideas(), query="Design a solution for airport baggage handling")
    _client(server_module, "user-1").post("/api/bugs", json={"description": "The send button does nothing"})
    assert _client(server_module, "admin-1").get("/api/admin/summary").json() == {
        "open_bugs": 1, "open_requests": 2, "open_reviews": 0}


def test_requests_for_things_that_do_not_exist_or_are_malformed(server_module):
    admin = _client(server_module, "admin-1")
    assert admin.post("/api/admin/requests/999/status", json={"status": "handled"}).status_code == 404
    assert admin.post("/api/admin/requests/1/status", json={"status": "deleted"}).status_code == 422
    assert admin.get("/api/admin/requests?status=nonsense").status_code == 400


# ── Who can see it ────────────────────────────────────────────────────────────

def test_only_the_admin_can_see_or_change_requests(server_module, monkeypatch):
    _ask(server_module, monkeypatch, "user-1", _declined())
    request_id = _inbox(server_module)["requests"][0]["id"]
    for who in ("user-1", "user-2"):                                   # including the person who asked
        client = _client(server_module, who)
        assert client.get("/api/admin/requests").status_code == 403
        assert client.get("/api/admin/summary").status_code == 403
        assert client.post(f"/api/admin/requests/{request_id}/status", json={"status": "handled"}).status_code == 403
    assert _inbox(server_module)["counts"]["open"] == 1                # untouched


def test_the_admin_routes_need_a_sign_in(server_module):
    server_module.app.dependency_overrides.clear()
    client = TestClient(server_module.app)
    assert client.get("/api/admin/requests").status_code == 401
    assert client.get("/api/admin/summary").status_code == 401


# ── The store ─────────────────────────────────────────────────────────────────

def test_the_same_request_in_different_words_forms_is_the_same_key():
    assert request_store.request_key("  Create a USE CASE, for hospitals!! ") == request_store.request_key("create a use case for hospitals")
    assert request_store.request_key("a b") != request_store.request_key("a c")


def test_nothing_is_recorded_for_an_empty_request_or_an_unknown_outcome(server_module):
    request_store.record_request("u", "e", "n", "   ", "declined")
    request_store.record_request("u", "e", "n", "something real", "mystery")
    request_store.record_request("u", "e", "n", "a real topic about legal bylaws", "needs_goal")       # a question back, not a request
    assert request_store.list_requests("all")["requests"] == []


# ── only a use case someone wants and the library lacks is reported ────────────────────────────────────────────────────────

@pytest.mark.parametrize("query", [
    "What is the weather in Chennai today", "how much does Econz charge for a pilot", "who won the cricket match", "tell me a joke",
])
def test_an_out_of_scope_answer_that_is_not_a_use_case_request_is_not_reported(server_module, monkeypatch, query):
    _ask(server_module, monkeypatch, "user-1", _no_match(query=query), query=query)
    assert _inbox(server_module)["requests"] == []


@pytest.mark.parametrize("query", [
    "Is there a solution to track pharmacy stock across stores", "AI for monitoring crop disease", "automate invoice matching for a hospital",
])
def test_an_out_of_scope_answer_to_a_request_for_a_solution_is_reported(server_module, monkeypatch, query):
    _ask(server_module, monkeypatch, "user-1", _no_match(query=query), query=query)
    [req] = _inbox(server_module)["requests"]
    assert req["request"] == query


def test_a_use_case_drafted_from_the_customers_file_because_the_library_has_none_is_reported():
    from api.server import _request_outcome
    generated = _normal().model_copy(update={"generated": True})
    assert _request_outcome(generated, "", has_material=True) == "declined"
    assert _request_outcome(generated, "", has_material=False) is None          # (without a file the existing rules apply)
    assert _request_outcome(_normal(), "", has_material=True) is None           # a plain answer about the file is not a gap


def test_a_refused_general_question_does_not_reach_the_inbox(server_module, monkeypatch):
    """Seen live: 'What use cases does Econz have, by industry?' (the welcome card) was refused once and appeared as a request."""
    query = "What use cases does Econz have, by industry?"
    _ask(server_module, monkeypatch, "user-1", _declined(query), query=query)
    assert _inbox(server_module, "all")["requests"] == []


# ── the "Cross-domain synthesis" badge no longer exists ────────────────────────────────────────────────────────────────────

def test_a_synthesis_answer_is_never_shown_with_a_synthesis_badge(server_module, monkeypatch):
    """CROSS_DOMAIN_SYNTHESIS is an internal routing signal: its answers are shown as composed ('Generated use case'), never with a badge of their own."""
    composed = _normal().model_copy(update={"intent": "CROSS_DOMAIN_SYNTHESIS"})
    badge = _ask(server_module, monkeypatch, "user-1", composed).json()["status_badge"]
    assert badge == "Generated use case"
    reworked = _normal().model_copy(update={"intent": "CROSS_DOMAIN_SYNTHESIS", "generated": False})      # a rework that inherits "not composed"
    assert _ask(server_module, monkeypatch, "user-1", reworked).json()["status_badge"] == "Evidence-backed"


# ── a summary of the customer's file is not a "Generated use case" ────────────────────────────────────────────────────────

def _file_summary_turn():
    from src.attachments.evidence import attachments_to_items
    from tests.test_attachments_pipeline import _package
    items = attachments_to_items([{"name": "guide.pdf", "text": "A digital campus guide for universities and colleges."}])
    cid = items[0].chunk_id
    claim = CitedClaim(text="It is a guide for universities and colleges.", level=EvidenceLevel.FACT, chunk_ids=[cid])
    grounded = GroundedResponse(
        query="which industry is this", intent="FACTUAL_LOOKUP", sections=[GroundedSection(label="What this is", claims=[claim])],
        is_grounded=True, out_of_scope=False, chunk_ids_used=[cid],
        evidence_summary={"FACT": 1, "DERIVED": 0, "UNSUPPORTED": 0, "total": 1}, generation_model="fake", generation_latency_ms=1.0,
    )
    conv = _conv(grounded, "which industry is this").model_copy(update={"evidence_package": _package(items), "route": "file"})
    return grounded, conv


def test_a_plain_answer_about_the_customers_file_is_labelled_as_about_the_file(server_module, monkeypatch):
    """Seen in the design review: any answer that cites the customer's file was badged 'Generated use case: not an existing Econz use case'."""
    grounded, conv = _file_summary_turn()
    monkeypatch.setattr(server_module, "process_conversation_turn", lambda **kw: conv)
    res = _client(server_module, "user-1").post("/api/generate", json={"query": "which industry is this", "session_id": "s-file",
                                                                         "attachments": [{"name": "guide.pdf", "text": "A digital campus guide."}]})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["status_badge"] == "About your file"
    assert "not an existing Econz use case" not in body["user_facing"]["formatted_markdown"]
    assert _inbox(server_module, "all")["requests"] == []                                  # and it is not a gap in the library
