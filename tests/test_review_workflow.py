"""
tests/test_review_workflow.py

A reviewed answer becomes a verified engineering fix:
  rated -> reviewed -> triaged (category, assignee, resolution) -> test_added (an evaluation case covers it) -> closed
Nothing the reviewer writes becomes knowledge-base content: it becomes a regression-test CANDIDATE a person completes.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.storage import review_store as rs
from tests.test_answer_reviews import ADMIN_EMAIL, QUESTION, _client, _rate, _seed, server_module  # noqa: F401  (fixture)

NOTE = "Always finish a migration answer with the recommended first step."


@pytest.fixture()
def db(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'workflow.db'}")
    from src.storage.chat_store import init_chat_tables
    init_chat_tables()
    return tmp_path


def _reviewed(verdict="wrong", note=NOTE, refs=None, revision="rev-7"):
    rs.record_rating("u1", "u@econz.net", "s", 1, QUESTION, "an answer", "badge", ["Doc"], "down", "not right",
                     evidence_refs=refs or [{"chunk_id": "CLD-002_chunk_0001", "document_id": "CLD-002", "section": "Overview"}],
                     app_revision=revision)
    rid = rs.list_reviews("pending")["reviews"][0]["id"]
    rs.set_verdict(rid, verdict, note, ADMIN_EMAIL)
    return rid


# ── what is captured ─────────────────────────────────────────────────────────

def test_a_rating_keeps_the_evidence_it_was_built_from_and_the_revision(db):
    rid = _reviewed()
    review = next(r for r in rs.list_reviews("all")["reviews"] if r["id"] == rid)
    assert review["evidence_refs"] == [{"chunk_id": "CLD-002_chunk_0001", "document_id": "CLD-002", "section": "Overview"}]
    assert review["app_revision"] == "rev-7" and review["workflow"] == "open" and review["category"] == ""


def test_evidence_references_never_carry_chunk_text(db):
    rs.record_rating("u1", "u@econz.net", "s", 1, QUESTION, "a", "b", [], "down",
                     evidence_refs=[{"chunk_id": "c1", "document_id": "d", "content": "SECRET CHUNK TEXT", "section": "S"}, "c2", 5])
    stored = rs.list_reviews("all")["reviews"][0]["evidence_refs"]
    assert stored == [{"chunk_id": "c1", "document_id": "d", "section": "S"}, {"chunk_id": "c2"}]
    assert "SECRET" not in json.dumps(stored)


def test_a_table_created_before_the_workflow_existed_is_upgraded_in_place(monkeypatch, tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE answer_reviews (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, user_email TEXT NOT NULL DEFAULT '',
        session_id TEXT NOT NULL, turn_index INTEGER NOT NULL, query TEXT NOT NULL DEFAULT '', answer TEXT NOT NULL DEFAULT '',
        badge TEXT NOT NULL DEFAULT '', sources TEXT NOT NULL DEFAULT '[]', user_rating TEXT NOT NULL, user_reason TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT 'pending', admin_note TEXT NOT NULL DEFAULT '', reviewed_by TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL DEFAULT (datetime('now')), updated_at TEXT NOT NULL DEFAULT (datetime('now')), reviewed_at TEXT,
        UNIQUE (user_id, session_id, turn_index))""")
    conn.execute("INSERT INTO answer_reviews (user_id, session_id, turn_index, query, user_rating, status, admin_note) "
                 "VALUES ('u', 's', 1, 'an old question', 'down', 'wrong', 'old note')")
    conn.commit()
    conn.close()
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{path}")
    review = rs.list_reviews("all")["reviews"][0]
    assert review["query"] == "an old question" and review["admin_note"] == "old note"       # nothing already stored was touched
    assert review["workflow"] == "open" and review["evidence_refs"] == []


# ── the steps, in order ──────────────────────────────────────────────────────

def test_only_a_reviewed_answer_can_be_triaged_and_the_category_must_be_known(db):
    rs.record_rating("u1", "u@econz.net", "s", 1, QUESTION, "a", "b", [], "down")
    pending = rs.list_reviews("pending")["reviews"][0]["id"]
    with pytest.raises(rs.ReviewError, match="Review the answer first"):
        rs.triage(pending, "unsupported_claims")
    rid = _reviewed()
    with pytest.raises(rs.ReviewError, match="category must be one of"):
        rs.triage(rid, "made_up")
    assert rs.triage(rid, "incorrect_retrieval", "ravi", "retrieval fixed")
    review = next(r for r in rs.list_reviews("all")["reviews"] if r["id"] == rid)
    assert review["workflow"] == "triaged" and review["category"] == "incorrect_retrieval" and review["assignee"] == "ravi"
    assert rs.triage(99999, "ui_issue") is False                                                 # no such review


def test_the_test_candidate_needs_the_expectations_a_person_writes(db):
    rid = _reviewed()
    rs.triage(rid, "poor_response_structure", "ravi", "")
    case = rs.candidate_case(rid)
    assert case["id"] == f"review_{rid}" and case["needs_expectation"] is True
    assert case["turns"][0]["say"] == QUESTION and "TODO" in case["turns"][0]["expect"]            # cannot pass the gate until completed
    assert case["setup"]["reviews"][0] == {"question": QUESTION, "verdict": "wrong", "note": NOTE}  # the correction replays as a lesson
    assert "J" in case["categories"] and "B" in case["categories"]
    assert case["from_review"]["evidence_refs"][0]["chunk_id"] == "CLD-002_chunk_0001" and case["from_review"]["app_revision"] == "rev-7"


def test_a_candidate_is_refused_for_an_unreviewed_answer_and_for_a_ui_fault(db):
    rs.record_rating("u1", "u@econz.net", "s", 1, QUESTION, "a", "b", [], "down")
    with pytest.raises(rs.ReviewError, match="Only a reviewed answer"):
        rs.candidate_case(rs.list_reviews("pending")["reviews"][0]["id"])
    rid = _reviewed()
    rs.triage(rid, "ui_issue")
    with pytest.raises(rs.ReviewError, match="UI test"):
        rs.candidate_case(rid)
    assert rs.candidate_case(99999) is None


def test_a_review_closes_only_after_a_test_was_added_and_someone_verified_it(db):
    rid = _reviewed()
    with pytest.raises(rs.ReviewError, match="only after a test was added"):
        rs.close_review(rid, "vaishnavi", "conversation_x.json")
    with pytest.raises(rs.ReviewError, match="Triage the review first"):
        rs.mark_test_added(rid, "review_case")
    rs.triage(rid, "incorrect_retrieval")
    with pytest.raises(rs.ReviewError, match="case id must be"):
        rs.mark_test_added(rid, "Bad Id!")
    assert rs.mark_test_added(rid, "review_case_ok")
    with pytest.raises(rs.ReviewError, match="who verified it"):
        rs.close_review(rid, "", "")
    assert rs.close_review(rid, "vaishnavi", "conversation_20261109_150000.json")
    review = next(r for r in rs.list_reviews("all")["reviews"] if r["id"] == rid)
    assert review["workflow"] == "closed" and review["verified_case"] == "review_case_ok"
    assert review["verified_by"] == "vaishnavi" and review["verified_report"].startswith("conversation_")
    with pytest.raises(rs.ReviewError, match="closed"):
        rs.triage(rid, "other")                                                                   # a closed review stays closed


def test_the_workflow_counts_only_reviewed_answers(db):
    rs.record_rating("u1", "u@econz.net", "s", 1, "a pending question here", "a", "b", [], "down")
    rid = _reviewed()
    rs.triage(rid, "unsupported_claims")
    assert rs.workflow_counts() == {"open": 0, "triaged": 1, "test_added": 0, "closed": 0}


def test_the_replayed_correction_still_guides_the_answer_after_triage(db, monkeypatch):
    monkeypatch.setenv("REVIEW_GUIDANCE", "true")
    rid = _reviewed()
    rs.triage(rid, "poor_response_structure")
    lessons = rs.lessons_for("give me more details on readmission and care-gap risk prediction")
    assert lessons and lessons[0]["note"] == NOTE                                                  # triage did not disturb learning


# ── the endpoints ────────────────────────────────────────────────────────────

def test_only_the_administrator_can_use_the_workflow(server_module):
    _seed("user-1")
    _rate(server_module, "user-1", "down", "wrong")
    rid = rs.list_reviews("pending")["reviews"][0]["id"]
    for method, path, body in (("post", f"/api/admin/reviews/{rid}/triage", {"category": "other"}),
                               ("get", f"/api/admin/reviews/{rid}/test-candidate", None),
                               ("post", f"/api/admin/reviews/{rid}/test-added", {"case_id": "some_case"}),
                               ("post", f"/api/admin/reviews/{rid}/close", {"report": "r.json"})):
        res = getattr(_client(server_module, "user-1"), method)(path, **({"json": body} if body else {}))
        assert res.status_code == 403, (path, res.status_code)


def test_the_whole_workflow_through_the_endpoints(server_module):
    _seed("user-1")
    _rate(server_module, "user-1", "down", "wrong")
    admin = _client(server_module, "admin-1")
    rid = rs.list_reviews("pending")["reviews"][0]["id"]
    assert admin.post(f"/api/admin/reviews/{rid}/triage", json={"category": "other"}).status_code == 400   # not reviewed yet
    assert admin.post(f"/api/admin/reviews/{rid}/verdict", json={"verdict": "wrong", "note": NOTE}).status_code == 200
    assert admin.post(f"/api/admin/reviews/{rid}/triage", json={"category": "bogus"}).status_code == 400
    assert admin.post(f"/api/admin/reviews/{rid}/triage", json={"category": "unsupported_claims", "assignee": "ravi"}).status_code == 200
    candidate = admin.get(f"/api/admin/reviews/{rid}/test-candidate").json()
    assert candidate["needs_expectation"] and candidate["id"] == f"review_{rid}"
    assert admin.post(f"/api/admin/reviews/{rid}/close", json={"report": "r.json"}).status_code == 400    # no test yet
    assert admin.post(f"/api/admin/reviews/{rid}/test-added", json={"case_id": candidate["id"]}).status_code == 200
    assert admin.post(f"/api/admin/reviews/{rid}/close", json={"report": "conversation_1.json"}).status_code == 200
    assert admin.post("/api/admin/reviews/99999/close", json={"report": "r.json"}).status_code == 404
    listed = admin.get("/api/admin/reviews?status=all").json()["reviews"][0]
    assert listed["workflow"] == "closed" and listed["category"] == "unsupported_claims" and listed["verified_by"] == ADMIN_EMAIL


def test_a_rating_through_the_app_keeps_the_cited_evidence(server_module, monkeypatch):
    from src.storage import chat_store
    monkeypatch.setenv("K_REVISION", "econz-rag-assistant-00090-xyz")
    chat_store.create_or_get_conversation("s9", "user-1", "t")
    chat_store.save_message_turn(
        session_id="s9", user_id="user-1", user_query=QUESTION, output_type="pitch",
        response={"user_facing": {"formatted_markdown": "an answer", "status_badge": "Grounded Case Library"},
                  "provenance": {"evidence_drawer": [{"chunk_id": "CLD-002_chunk_0004", "document_id": "CLD-002", "section": "Solution",
                                                      "content": "must not be stored"}]}},
        sources=["Cloud Migration"], related_files=[], include_email=False, include_deck=False,
        source_quality_note="case_study", company_context=None)
    assert _rate(server_module, "user-1", "down", "wrong", session="s9").status_code == 200
    review = rs.list_reviews("pending")["reviews"][0]
    assert review["evidence_refs"] == [{"chunk_id": "CLD-002_chunk_0004", "document_id": "CLD-002", "section": "Solution"}]
    assert review["app_revision"] == "econz-rag-assistant-00090-xyz"
