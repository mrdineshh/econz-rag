"""
tests/test_feedback_learning.py

A user who rates an answer "not useful" can write what they expected. The system checks it against the library:
  supported    -> guidance for similar questions (an administrator's own review always wins)
  unsupported  -> reported to the administrator as a gap; no lesson
  unchecked    -> nothing changes
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generation import expectation_check as ec
from src.storage import request_store, review_store
from tests.test_answer_reviews import _client, _rate, _reviews, _seed, server_module  # noqa: F401  (fixtures and helpers)

QUESTION = "more details on Readmission and care-gap risk prediction"
EXPECTED = "I expected the cost savings and the hospital readmission numbers"


# ── the check itself ─────────────────────────────────────────────────────────────

def test_a_bare_word_is_not_an_expectation():
    assert ec.check("q", "a", "wrong")["verdict"] == "unchecked"
    assert ec.check("q", "a", "")["verdict"] == "unchecked"


def test_an_expectation_the_library_backs_is_supported():
    seen = {}

    def judge(q, a, expectation, evidence):
        seen["evidence"] = evidence
        return {"verdict": "supported", "basis": "The case lists cost savings."}

    result = ec.check("q", "a", EXPECTED, evidence_fn=lambda q, e: "[doc] cost savings of 12%", judge_fn=judge)
    assert result == {"verdict": "supported", "basis": "The case lists cost savings."}
    assert "cost savings of 12%" in seen["evidence"]


def test_an_empty_library_result_is_unsupported_without_asking_the_model():
    def judge(*a):
        raise AssertionError("the model must not be asked when there is no evidence")
    assert ec.check("q", "a", EXPECTED, evidence_fn=lambda q, e: "  ", judge_fn=judge)["verdict"] == "unsupported"


def test_a_failure_never_raises_and_changes_nothing():
    def boom(*a):
        raise RuntimeError("model down")
    assert ec.check("q", "a", EXPECTED, evidence_fn=lambda q, e: "evidence", judge_fn=boom)["verdict"] == "unchecked"
    assert ec.check("q", "a", EXPECTED, evidence_fn=boom, judge_fn=boom)["verdict"] == "unchecked"


# ── what the system does with the result ─────────────────────────────────────────

@pytest.fixture()
def learning(server_module, monkeypatch):
    monkeypatch.setenv("FEEDBACK_LEARNING", "true")
    return server_module


def _fake_check(monkeypatch, verdict, basis="because"):
    calls = []

    def fake(question, answer, expectation, **kw):
        calls.append((question, expectation))
        return {"verdict": verdict, "basis": basis}
    monkeypatch.setattr(ec, "check", fake)
    return calls


def test_a_supported_expectation_becomes_guidance_for_similar_questions(learning, monkeypatch):
    _fake_check(monkeypatch, "supported")
    _seed("user-1")
    assert _rate(learning, "user-1", "down", EXPECTED).status_code == 200

    lessons = review_store.lessons_for("give me details on readmission and care-gap risk prediction")
    assert len(lessons) == 1
    assert lessons[0]["verdict"] == "wrong" and lessons[0]["note"] == EXPECTED


def test_it_does_not_apply_to_an_unrelated_question(learning, monkeypatch):
    _fake_check(monkeypatch, "supported")
    _seed("user-1")
    _rate(learning, "user-1", "down", EXPECTED)
    assert review_store.lessons_for("fraud detection for retail banks") == []


def test_an_unsupported_expectation_that_asks_for_a_use_case_is_no_lesson_and_is_reported_as_a_gap(learning, monkeypatch):
    wanted = "I expected a solution that predicts hospital readmissions for rural clinics"
    _fake_check(monkeypatch, "unsupported")
    _seed("user-1")
    _rate(learning, "user-1", "down", wanted)

    assert review_store.lessons_for(QUESTION) == []
    [item] = request_store.list_requests("open")["requests"]
    assert item["request"] == wanted and item["outcome"] == "feedback" and item["user_email"] == "asha@econz.net"


def test_an_unsupported_expectation_that_asks_for_facts_is_no_lesson_and_is_not_reported(learning, monkeypatch):
    """Only a use case someone wants and the library lacks reaches the administrator: numbers and prices are not theirs to add."""
    _fake_check(monkeypatch, "unsupported")
    _seed("user-1")
    _rate(learning, "user-1", "down", EXPECTED)

    assert review_store.lessons_for(QUESTION) == []
    assert request_store.list_requests("open")["requests"] == []


def test_an_unchecked_expectation_changes_nothing(learning, monkeypatch):
    _fake_check(monkeypatch, "unchecked")
    _seed("user-1")
    _rate(learning, "user-1", "down", EXPECTED)
    assert review_store.lessons_for(QUESTION) == []
    assert request_store.list_requests("open")["requests"] == []


def test_the_administrators_review_beats_the_users_expectation(learning, monkeypatch):
    _fake_check(monkeypatch, "supported")
    _seed("user-1")
    _rate(learning, "user-1", "down", EXPECTED)
    review_id = _reviews(learning)["reviews"][0]["id"]
    _client(learning, "admin-1").post(f"/api/admin/reviews/{review_id}/verdict", json={"verdict": "correct", "note": "fine"})
    lessons = review_store.lessons_for(QUESTION)
    assert [l["verdict"] for l in lessons] == ["correct"]            # confirmed, not corrected


def test_a_note_edited_after_the_check_is_checked_again(learning, monkeypatch):
    calls = _fake_check(monkeypatch, "supported")
    _seed("user-1")
    _rate(learning, "user-1", "down", EXPECTED)
    assert review_store.lessons_for(QUESTION)
    _fake_check_2 = _fake_check(monkeypatch, "unchecked")
    _rate(learning, "user-1", "down", "Actually I wanted the implementation timeline instead")
    assert _fake_check_2 and review_store.lessons_for(QUESTION) == []   # the old result no longer applies
    assert len(calls) == 1


def test_a_thumbs_up_or_a_bare_rating_never_triggers_a_check(learning, monkeypatch):
    calls = _fake_check(monkeypatch, "supported")
    _seed("user-1")
    _rate(learning, "user-1", "down")
    _rate(learning, "user-1", "up", EXPECTED)
    assert calls == []


def test_the_switch_turns_the_whole_thing_off(server_module, monkeypatch):
    monkeypatch.setenv("FEEDBACK_LEARNING", "false")
    calls = _fake_check(monkeypatch, "supported")
    _seed("user-1")
    assert _rate(server_module, "user-1", "down", EXPECTED).status_code == 200
    assert calls == []
