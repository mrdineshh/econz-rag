"""
tests/test_review_guidance.py

The system learns from the solutions team's reviews: when a question like a reviewed one comes up, the correction
(or the confirmed answer) is put in front of the model as guidance. Guidance never replaces the evidence, and any
problem looking it up simply means no guidance.
"""
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.conversation import query_understanding_agent as qua
from src.conversation.conversation_store import InMemoryConversationStore
from src.generation import review_guidance
from src.generation.intent_classifier import IntentType
from src.generation.prompt_builder_v2 import build_prompt
from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedResponse, GroundedSection
from src.retrieval.retrieval_pipeline import EvidenceItem, EvidencePackage
from src.storage import review_store
from src.storage.chat_store import init_chat_tables

WRONG_Q = "more details on Cloud Migration Assessment and Roadmap"
WRONG_NOTE = "For a bank, always cover application dependency mapping and who owns each application."
GOOD_Q = "show me fraud detection use cases for banks"
GOOD_A = "### Real-time fraud detection\n- **Challenge:** Fraud is spotted after the money has moved."


@pytest.fixture()
def db(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'lessons.db'}")
    monkeypatch.setenv("REVIEW_GUIDANCE", "true")
    init_chat_tables()
    return tmp_path


def _review(query, verdict, note="", answer="an answer", user="u1", session="s", turn=1):
    review_store.record_rating(user, "u@econz.net", session, turn, query, answer, "badge", [], "down")
    rid = review_store.list_reviews("pending")["reviews"][0]["id"]
    if verdict != "pending":
        review_store.set_verdict(rid, verdict, note, "admin@econz.net")
    return rid


def _seed_standard():
    _review(WRONG_Q, "wrong", WRONG_NOTE, session="s1")
    _review(GOOD_Q, "correct", answer=GOOD_A, session="s2")


# ── which reviewed answers apply to a new question ───────────────────────────────

def test_a_similar_question_finds_the_correction(db):
    _seed_standard()
    lessons = review_store.lessons_for("give me details on the cloud migration roadmap for a bank")
    assert [l["verdict"] for l in lessons] == ["wrong"] and lessons[0]["note"] == WRONG_NOTE
    assert lessons[0]["score"] >= 0.5


def test_an_unrelated_or_too_short_question_finds_nothing(db):
    _seed_standard()
    assert review_store.lessons_for("what does Econz do for retail inventory") == []
    assert review_store.lessons_for("cloud") == []                                  # one word says nothing
    assert review_store.lessons_for("") == []


def test_a_confirmed_answer_is_found_for_a_similar_question(db):
    _seed_standard()
    [lesson] = review_store.lessons_for("fraud detection use cases for a bank")
    assert lesson["verdict"] == "correct" and lesson["answer"] == GOOD_A


def test_only_reviews_that_teach_something_count(db):
    _review(WRONG_Q, "wrong", note="", session="a")                                 # wrong, but nobody said what is right
    _review("cloud migration roadmap for retail", "pending", session="b")           # not reviewed yet
    assert review_store.lessons_for("details on cloud migration roadmap") == []


def test_a_correction_beats_a_confirmation_of_the_same_question(db):
    _review(WRONG_Q, "correct", answer="the first answer", session="a")
    _review(WRONG_Q, "wrong", WRONG_NOTE, session="b", user="u2")
    [lesson] = review_store.lessons_for("more details on cloud migration assessment roadmap")
    assert lesson["verdict"] == "wrong"


def test_best_match_first_and_no_more_than_the_limit(db):
    for n, sector in enumerate(("banks", "hospitals", "retailers", "airlines", "universities")):
        _review(f"cloud migration assessment roadmap for {sector}", "wrong", f"note {n}", session=f"s{n}")
    found = review_store.lessons_for("cloud migration assessment roadmap", limit=3)
    assert len(found) == 3 and found == sorted(found, key=lambda l: -l["score"])


def test_a_problem_reading_reviews_means_no_lessons(db, monkeypatch):
    monkeypatch.setattr(review_store, "get_db_connection", lambda: (_ for _ in ()).throw(RuntimeError("db down")))
    assert review_store.lessons_for("cloud migration roadmap details") == []


# ── what the model is told ───────────────────────────────────────────────────────

def test_a_correction_is_worded_as_something_not_to_repeat(db):
    _seed_standard()
    text = review_guidance.guidance_for("give me details on the cloud migration roadmap for a bank")
    assert "marked WRONG by the solutions team" in text and WRONG_NOTE in text and "Do not repeat that mistake" in text


def test_a_confirmed_answer_is_offered_as_a_guide_to_structure_not_facts(db):
    _seed_standard()
    text = review_guidance.guidance_for("fraud detection use cases for a bank")
    assert "confirmed this answer as CORRECT" in text and "never a source of facts" in text and "Real-time fraud detection" in text


def test_guidance_is_empty_without_a_match_when_off_or_when_anything_fails(db, monkeypatch):
    _seed_standard()
    assert review_guidance.guidance_for("what does Econz do for retail inventory") == ""
    monkeypatch.setenv("REVIEW_GUIDANCE", "false")
    assert review_guidance.guidance_for("give me details on the cloud migration roadmap for a bank") == ""
    monkeypatch.setenv("REVIEW_GUIDANCE", "true")
    monkeypatch.setattr(review_store, "lessons_for", lambda q: (_ for _ in ()).throw(RuntimeError("boom")))
    assert review_guidance.guidance_for("give me details on the cloud migration roadmap for a bank") == ""


def test_guidance_is_kept_short(db):
    for n, sector in enumerate(("banks", "hospitals", "retailers")):
        _review(f"cloud migration roadmap detail for {sector}", "wrong", "x" * 3000, session=f"s{n}")
    text = review_guidance.guidance_for("cloud migration roadmap detail")
    assert 0 < len(text) <= review_guidance.MAX_GUIDANCE_CHARS


def _package():
    item = EvidenceItem(
        chunk_id="c1", document_id="CLD-002", content="Assess workloads.", industry="Cloud", doc_type="use-cases",
        chunk_type="use_case", document_title="Cloud Migration", section="Overview", section_heading_original="Overview",
        source_uri="", source_relative_path="", content_hash="", chunk_content_hash="", qdrant_score=0.6,
        rerank_score=None, retrieval_score=0.6, retrieval_rank=1)
    return EvidencePackage(
        query="q", filters=None, top_k=5, top_n=5, items=[item], candidate_count=1, deduplicated_count=1, hydrated_count=1,
        mismatched_chunk_ids=[], final_count=1, retrieval_latency_ms=1.0, reranking_latency_ms=0.0, total_latency_ms=1.0,
        source_chunk_ids=["c1"])


def test_the_prompt_carries_the_guidance_right_before_the_task_and_the_evidence_still_rules():
    system, user, _ = build_prompt("q", _package(), IntentType.USE_CASE_DISCOVERY, guidance="- Correction: cover dependency mapping.")
    assert "REVIEWED GUIDANCE FROM THE SOLUTIONS TEAM" in system
    assert "## Reviewed guidance (apply it to this answer)\n- Correction: cover dependency mapping." in user
    assert user.index("## Reviewed guidance") < user.index("## Task") and user.index("## Evidence") < user.index("## Reviewed guidance")
    # corrections about structure and emphasis are followed; a fact the evidence lacks is not asserted
    assert "Follow every correction about structure, emphasis, wording or what to include" in system
    assert "never replaces the evidence" in system.lower() or "It never replaces the evidence" in system
    assert "must still come from the evidence and be cited" in system and "do not state it as a fact" in system
    assert "never quote the guidance" in system.lower()


def test_without_guidance_the_prompt_is_unchanged():
    system, user, _ = build_prompt("q", _package(), IntentType.USE_CASE_DISCOVERY)
    assert "REVIEWED GUIDANCE" not in system and "Reviewed guidance" not in user
    blank_system, blank_user, _ = build_prompt("q", _package(), IntentType.USE_CASE_DISCOVERY, guidance="   ")
    assert (blank_system, blank_user) == (system, user)


# ── the conversation passes it on ────────────────────────────────────────────────

def _turn(guidance, calls=None):
    captured = {}

    def understand(q, history=None, prior=""):
        return qua.QueryUnderstandingResult(
            category=qua.QueryCategory.RAG_QUERY, standalone_query=q, deliverable_type="", deliverable_types=[],
            chat_response="", active_industries=[], resolved_reference="", confidence=0.5, source="test", rationale="")

    def generate(query, evidence_package, **kw):
        captured.update(kw)
        if calls is not None:
            calls.append(dict(kw))
        claim = CitedClaim(text="Challenge: x.", level=EvidenceLevel.FACT, chunk_ids=["c1"])
        return GroundedResponse(
            query=query, intent="USE_CASE_DISCOVERY", sections=[GroundedSection(label="Cloud", claims=[claim])],
            is_grounded=True, out_of_scope=False, chunk_ids_used=["c1"], generation_model="fake", generation_latency_ms=1.0,
            evidence_summary={"FACT": 1, "DERIVED": 0, "UNSUPPORTED": 0, "total": 1})

    with (
        patch("src.conversation.conversational_pipeline.understand_query", understand),
        patch("src.conversation.conversational_pipeline.retrieve_evidence", return_value=_package()),
        patch("src.conversation.conversational_pipeline.retrieve_evidence_multi_query", return_value=_package()),
        patch("src.conversation.conversational_pipeline.generate_grounded_response", side_effect=generate),
        patch("src.conversation.conversational_pipeline.guidance_for", return_value=guidance),
    ):
        from src.conversation.conversational_pipeline import process_conversation_turn
        process_conversation_turn("show me the cloud use cases", "conv-g", store=InMemoryConversationStore())
    return captured


def test_the_answer_is_written_with_the_guidance_when_there_is_some():
    assert _turn("- Correction: cover dependency mapping.")["guidance"] == "- Correction: cover dependency mapping."


def test_an_answer_that_ignores_a_correction_is_rewritten_once_with_it_mandatory(monkeypatch):
    calls = []
    lessons = [{"verdict": "wrong", "question": "q", "note": "Finish with the recommended first step.", "answer": ""}]
    monkeypatch.setattr("src.conversation.conversational_pipeline.applicable_lessons", lambda q: lessons)
    monkeypatch.setattr("src.evaluation.review_checks.judge", lambda *a: (False, "no first step"))
    got = _turn("- Correction: x.", calls)
    assert len(calls) == 2 and "MANDATORY" in calls[1]["guidance"] and "no first step" in calls[1]["guidance"]
    assert got is not None


def test_an_answer_that_follows_the_correction_is_kept_as_is(monkeypatch):
    calls = []
    lessons = [{"verdict": "wrong", "question": "q", "note": "Finish with the recommended first step.", "answer": ""}]
    monkeypatch.setattr("src.conversation.conversational_pipeline.applicable_lessons", lambda q: lessons)
    monkeypatch.setattr("src.evaluation.review_checks.judge", lambda *a: (True, ""))
    _turn("- Correction: x.", calls)
    assert len(calls) == 1


def test_the_answer_is_written_as_before_when_there_is_none():
    assert "guidance" not in _turn("")
