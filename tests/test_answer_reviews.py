"""
tests/test_answer_reviews.py

Both sides judge an answer: the USER says whether it was helpful (thumbs up / down, with a reason), and the
ADMINISTRATOR sees the question, the answer and its sources and says whether it was right. Only the administrator
can see the rated answers or give a verdict.
"""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.storage import chat_store, feedback_store, review_store

ADMIN_EMAIL = "vaishnavi.n@econz.net"
QUESTION = "more details on Readmission and care-gap risk prediction"
ANSWER = "### Readmission and Care-Gap Risk Prediction\n- **Solution:** Vertex AI supports predictive analytics use cases."
SOURCES = ["Healthcare use cases", "3. Population Health Analytics"]


@pytest.fixture()
def server_module(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'reviews.db'}")
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-key")
    monkeypatch.delenv("ADMIN_EMAILS", raising=False)
    monkeypatch.setattr("src.retrieval.reranker._get_model", lambda: None)
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: None)
    chat_store.init_chat_tables()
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


def _seed(uid, session="s1", query=QUESTION, answer=ANSWER, badge="Grounded Case Library", sources=SOURCES):
    """One finished turn in the user's own conversation, as the app stores it."""
    chat_store.create_or_get_conversation(session, uid, "t")
    chat_store.save_message_turn(
        session_id=session, user_id=uid, user_query=query, output_type="pitch",
        response={"user_facing": {"formatted_markdown": answer, "status_badge": badge}},
        sources=sources, related_files=[], include_email=False, include_deck=False,
        source_quality_note="case_study", company_context=None)


def _rate(server, who, rating, reason="", session="s1", turn=1):
    return _client(server, who).post("/api/feedback", json={
        "session_id": session, "turn_number": turn, "rating": rating, "reason": reason})


def _reviews(server, status="pending", rating="any"):
    return _client(server, "admin-1").get(f"/api/admin/reviews?status={status}&rating={rating}").json()


# ── users judge, the admin sees what they judged ──────────────────────────────

def test_a_users_rating_reaches_the_admin_with_the_answer_they_saw(server_module):
    _seed("user-1")
    assert _rate(server_module, "user-1", "down", "It calls a library use case 'generated'").status_code == 200

    data = _reviews(server_module)
    assert data["counts"] == {"pending": 1, "correct": 0, "wrong": 0}
    [review] = data["reviews"]
    assert review["query"] == QUESTION and review["answer"] == ANSWER           # exactly what the user saw
    assert review["badge"] == "Grounded Case Library" and review["sources"] == SOURCES
    assert review["user_rating"] == "down" and review["user_reason"] == "It calls a library use case 'generated'"
    assert review["user_email"] == "asha@econz.net" and review["status"] == "pending"


def test_the_users_rating_is_still_stored_as_before(server_module):
    _seed("user-1")
    _rate(server_module, "user-1", "down", "wrong")
    assert feedback_store.summary(days=1)["thumbs_down"] == 1


def test_helpful_answers_are_shown_too_so_good_answers_can_be_confirmed(server_module):
    _seed("user-1")
    _rate(server_module, "user-1", "up")
    [review] = _reviews(server_module)["reviews"]
    assert review["user_rating"] == "up" and review["user_reason"] == ""


def test_changing_a_rating_updates_the_same_review_and_keeps_the_admins_verdict(server_module):
    _seed("user-1")
    _rate(server_module, "user-1", "down", "too long")
    review_id = _reviews(server_module)["reviews"][0]["id"]
    _client(server_module, "admin-1").post(f"/api/admin/reviews/{review_id}/verdict", json={"verdict": "correct", "note": "fine"})

    _rate(server_module, "user-1", "up", "actually fine")                       # the user changes their mind
    [review] = _reviews(server_module, "all")["reviews"]
    assert review["user_rating"] == "up" and review["user_reason"] == "actually fine"
    assert review["status"] == "correct" and review["admin_note"] == "fine"      # the verdict is not undone


def test_not_helpful_answers_come_first(server_module):
    for n, rating in enumerate(("up", "down", "up"), start=1):
        _seed("user-1", session=f"s{n}", query=f"question {n}")
        _rate(server_module, "user-1", rating, session=f"s{n}")
    assert [r["user_rating"] for r in _reviews(server_module)["reviews"]] == ["down", "up", "up"]
    assert [r["query"] for r in _reviews(server_module, rating="down")["reviews"]] == ["question 2"]
    assert len(_reviews(server_module, rating="up")["reviews"]) == 2


# ── the admin judges ──────────────────────────────────────────────────────────

def test_the_admin_can_confirm_or_correct_an_answer_with_a_note(server_module):
    _seed("user-1")
    _rate(server_module, "user-1", "down", "wrong")
    admin = _client(server_module, "admin-1")
    review_id = _reviews(server_module)["reviews"][0]["id"]

    assert admin.post(f"/api/admin/reviews/{review_id}/verdict", json={"verdict": "wrong", "note": "Should be labelled as a library answer"}).status_code == 200
    assert _reviews(server_module)["reviews"] == []                              # no longer waiting
    [done] = _reviews(server_module, "wrong")["reviews"]
    assert done["status"] == "wrong" and done["admin_note"] == "Should be labelled as a library answer"
    assert done["reviewed_by"] == ADMIN_EMAIL and done["reviewed_at"]
    assert _reviews(server_module)["counts"] == {"pending": 0, "correct": 0, "wrong": 1}

    assert admin.post(f"/api/admin/reviews/{review_id}/verdict", json={"verdict": "correct"}).status_code == 200
    assert _reviews(server_module, "correct")["reviews"][0]["status"] == "correct"
    assert admin.post(f"/api/admin/reviews/{review_id}/verdict", json={"verdict": "pending"}).status_code == 200
    [again] = _reviews(server_module)["reviews"]
    assert again["status"] == "pending" and again["reviewed_by"] == "" and again["reviewed_at"] == ""


def test_the_summary_counts_answers_waiting_for_review(server_module):
    _seed("user-1")
    _rate(server_module, "user-1", "down")
    assert _client(server_module, "admin-1").get("/api/admin/summary").json()["open_reviews"] == 1
    review_id = _reviews(server_module)["reviews"][0]["id"]
    _client(server_module, "admin-1").post(f"/api/admin/reviews/{review_id}/verdict", json={"verdict": "correct"})
    assert _client(server_module, "admin-1").get("/api/admin/summary").json()["open_reviews"] == 0


def test_bad_requests_get_clear_errors(server_module):
    admin = _client(server_module, "admin-1")
    assert admin.post("/api/admin/reviews/999/verdict", json={"verdict": "correct"}).status_code == 404
    assert admin.post("/api/admin/reviews/1/verdict", json={"verdict": "maybe"}).status_code == 422
    assert admin.get("/api/admin/reviews?status=nonsense").status_code == 400
    assert admin.get("/api/admin/reviews?rating=nonsense").status_code == 400


# ── who can see it ────────────────────────────────────────────────────────────

def test_only_the_admin_can_see_rated_answers_or_judge_them(server_module):
    _seed("user-1")
    _rate(server_module, "user-1", "down")
    review_id = _reviews(server_module)["reviews"][0]["id"]
    for who in ("user-1", "user-2"):                                             # including the person who rated it
        client = _client(server_module, who)
        assert client.get("/api/admin/reviews").status_code == 403
        assert client.post(f"/api/admin/reviews/{review_id}/verdict", json={"verdict": "correct"}).status_code == 403
    assert _reviews(server_module)["counts"]["pending"] == 1


def test_the_admin_routes_need_a_sign_in(server_module):
    server_module.app.dependency_overrides.clear()
    client = TestClient(server_module.app)
    assert client.get("/api/admin/reviews").status_code == 401
    assert client.post("/api/admin/reviews/1/verdict", json={"verdict": "correct"}).status_code == 401


def test_a_user_cannot_rate_someone_elses_answer_so_nothing_is_kept_for_review(server_module):
    _seed("user-1")
    assert _rate(server_module, "user-2", "down").status_code == 403
    assert _reviews(server_module, "all")["reviews"] == []


# ── robustness ────────────────────────────────────────────────────────────────

def test_a_failure_to_keep_the_answer_never_loses_the_users_rating(server_module, monkeypatch):
    _seed("user-1")

    def broken(*a, **k):
        raise RuntimeError("history unavailable")
    monkeypatch.setattr(chat_store, "get_turn_snapshot", broken)
    assert _rate(server_module, "user-1", "down", "wrong").status_code == 200
    assert feedback_store.summary(days=1)["thumbs_down"] == 1                    # the rating itself was saved
    assert _reviews(server_module, "all")["reviews"] == []                       # only the review copy is missing


def test_recording_never_raises_and_ignores_a_bad_rating(server_module, monkeypatch):
    review_store.record_rating("u", "e", "s", 1, "q", "a", "b", [], "meh")     # not up / down: ignored
    assert _reviews(server_module, "all")["reviews"] == []
    monkeypatch.setattr(review_store, "get_db_connection", lambda: (_ for _ in ()).throw(RuntimeError("db down")))
    review_store.record_rating("u", "e", "s", 1, "q", "a", "b", [], "up")       # must simply return
    assert review_store.pending_count() == 0                                     # a badge never fails


def test_long_answers_and_many_sources_are_kept_within_limits(server_module):
    _seed("user-1", answer="x" * (review_store.MAX_ANSWER_CHARS + 500), sources=[f"doc {n}" for n in range(40)])
    _rate(server_module, "user-1", "down")
    [review] = _reviews(server_module)["reviews"]
    assert len(review["answer"]) == review_store.MAX_ANSWER_CHARS and len(review["sources"]) == review_store.MAX_SOURCES
