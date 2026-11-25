"""
tests/test_suggestions.py

Context-aware follow-up suggestions, the dead-end message, and the lighter response payload.
Deterministic: no model, no network.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.generation import grounded_generation_pipeline as gp
from src.generation.content_agent.models import DeliverableContent, DeliverableType
from src.generation.suggestions import (
    MAX_SUGGESTIONS, _topic_phrase, build_suggestions, dead_end_message, kb_industries,
)
from src.retrieval.qdrant_retriever import INDUSTRY_SYNONYMS

# fixtures + helpers shared with the answer-consistency tests
from tests.test_answer_consistency import _ask, _conv, _evidence, _package, server_module  # noqa: F401
from src.conversation.conversation_models import ConversationResponse, ResolvedQuery, TurnIntent


def _valid(chips):
    assert 1 <= len(chips) <= MAX_SUGGESTIONS
    assert len({c["prompt"] for c in chips}) == len(chips)           # no duplicates
    for c in chips:
        assert c["label"].strip() and c["prompt"].strip()
        assert len(c["label"]) <= 60


# ── topic phrasing: a user's raw sentence must never be pasted into a suggestion ──

@pytest.mark.parametrize("raw,expected", [
    ("what is predictive maintenance", "predictive maintenance"),
    ("tell me about fraud detection for payments", "fraud detection for payments"),
    ("give me the use cases on manufacturing industry", "manufacturing industry"),
    ("Econz company overview, capabilities and services", "Econz's capabilities"),
    ("quality inspection", "quality inspection"),
])
def test_topic_phrase_strips_the_question_wording(raw, expected):
    assert _topic_phrase(raw, []) == expected


def test_a_known_industry_wins_over_the_raw_sentence():
    assert _topic_phrase("give me the use cases on manufacturing industry", ["Manufacturing"]) == "Manufacturing use cases"


# ── per kind ──────────────────────────────────────────────────────────────────

def test_chat_and_dead_end_offer_real_starting_points():
    available = set(kb_industries())
    for kind in ("chat", "dead_end"):
        chips = build_suggestions(kind)
        _valid(chips)
        assert chips[0]["prompt"] == "What does Econz do?"
        industries = [c["prompt"].removeprefix("Show me the use cases for ") for c in chips[1:]]
        assert industries and set(industries) <= available                # only industries the KB has


def test_every_offered_industry_exists_in_the_knowledge_base():
    assert kb_industries() and set(kb_industries()) <= set(INDUSTRY_SYNONYMS)


def test_answer_chips_go_deeper_on_the_real_sections_and_skip_generic_headings():
    chips = build_suggestions(
        "answer", topic="give me the use cases on manufacturing industry",
        section_labels=["Response", "Quality Assurance & Data Unification", "Overview", "Supply Chain Optimization"],
        target_industries=["Manufacturing"],
    )
    _valid(chips)
    prompts = [c["prompt"] for c in chips]
    assert "Tell me more about Quality Assurance & Data Unification in Manufacturing" in prompts
    assert "Tell me more about Supply Chain Optimization in Manufacturing" in prompts
    assert not any("Tell me more about Response" in p or "Tell me more about Overview" in p for p in prompts)
    assert any(p.startswith("Prepare a sales pitch for Manufacturing use cases") for p in prompts)
    assert all("give me the use cases" not in p.lower() for p in prompts)    # no pasted sentence


def test_company_overview_answers_offer_the_industries_found_in_the_sources():
    chips = build_suggestions(
        "answer", topic="Econz company overview, capabilities and services", section_labels=["Overview"],
        evidence_industries=["Healthcare", "Manufacturing", "Healthcare"],
    )
    _valid(chips)
    assert chips[0]["prompt"] == "Show me the use cases for Healthcare"
    assert "Econz's capabilities" in " ".join(c["prompt"] for c in chips)


def test_deliverable_chips_never_offer_what_was_just_made():
    chips = build_suggestions("deliverable", topic="manufacturing quality inspection", generated_types=["PITCH"])
    _valid(chips)
    text = " ".join(c["prompt"] for c in chips).lower()
    assert "sales pitch" not in text
    assert "presentation" in text and "email" in text

    after_deck = build_suggestions("deliverable", topic="x topic here", generated_types=["PRESENTATION"])
    assert "presentation" not in " ".join(c["prompt"] for c in after_deck).lower()

    after_one_page = build_suggestions("deliverable", topic="x topic here", generated_types=["ONE_PAGER"])
    assert "presentation" not in " ".join(c["prompt"] for c in after_one_page).lower()


def test_suggestions_never_exceed_the_cap_and_every_prompt_names_its_topic():
    chips = build_suggestions("answer", topic="what is predictive maintenance",
                              section_labels=["A thing", "Another thing", "Third thing", "Fourth thing"])
    _valid(chips)
    for c in chips:
        if "pitch" in c["prompt"] or "presentation" in c["prompt"]:
            assert "predictive maintenance" in c["prompt"]


# ── dead end ──────────────────────────────────────────────────────────────────

def test_dead_end_message_keeps_the_reason_and_says_what_is_available():
    msg = dead_end_message("No relevant evidence was found for this query.")
    assert msg.startswith("No relevant evidence was found for this query.")
    assert "company capabilities" in msg and "use cases for" in msg
    for industry in kb_industries()[:3]:
        assert industry in msg
    assert "rephrase" in msg.lower()
    assert "couldn't find" in dead_end_message().lower()              # sensible default wording


# ── in the real responses ─────────────────────────────────────────────────────

def test_a_knowledge_answer_carries_suggestions_and_they_are_saved_with_the_turn(server_module, monkeypatch):
    body = _ask(server_module, monkeypatch, _conv("list all the use cases on manufacturing industry.", ["c1"], _evidence(3)))
    chips = body["suggestions"]
    _valid(chips)
    assert body["response"]["suggestions"] == chips
    assert any("Inspection" in c["prompt"] for c in chips)                # the answer's own section
    saved = TestClient(server_module.app).get("/api/sessions/s1").json()["turns"][0]["response"]
    assert saved["suggestions"] == chips                                   # history shows the same chips


def test_a_no_result_answer_explains_itself_and_does_not_claim_to_have_found_something(server_module, monkeypatch):
    grounded = gp._out_of_scope_response("q", "m", reason="No relevant evidence was found for this query.")
    resolved = ResolvedQuery(original_user_query="what is xyzzy", standalone_query="what is xyzzy", turn_intent=TurnIntent.NEW_QUERY)
    conv = ConversationResponse(conversation_id="c", turn_id=1, user_query="what is xyzzy", resolved_query=resolved,
                                grounded_response=grounded, evidence_package=_package([]))
    body = _ask(server_module, monkeypatch, conv)
    md = body["response"]["user_facing"]["formatted_markdown"]
    assert "No relevant evidence was found" in md and "Here's what I can help with" in md
    assert "knowledge base has on that" not in md and "Great question" not in md   # no cheerful opener on a miss
    assert body["status_badge"] == "Out of Scope"
    assert body["suggestions"][0]["prompt"] == "What does Econz do?"


def test_a_validated_deliverable_gets_other_deliverables_as_next_steps(server_module, monkeypatch):
    conv = _conv("prepare a sales pitch for manufacturing use cases", ["c1"], _evidence(2))
    conv = conv.model_copy(update={"deliverables": [DeliverableContent(
        type=DeliverableType.PITCH, format="json", content={"opening": "x"}, validation_status="PASS")]})
    body = _ask(server_module, monkeypatch, conv)
    text = " ".join(c["prompt"] for c in body["suggestions"]).lower()
    assert "sales pitch" not in text and "presentation" in text


def test_responses_no_longer_carry_the_text_of_every_retrieved_chunk(server_module, monkeypatch):
    body = _ask(server_module, monkeypatch, _conv("list all the use cases on manufacturing industry.", ["c1"], _evidence(3)))
    assert body["context"] is None
    for drawer in (body["evidence_drawer"], body["sources_drawer"], body["response"]["provenance"]["evidence_drawer"]):
        assert drawer
        for item in drawer:
            assert "content" not in item and "snippet" not in item
            assert item["chunk_id"] and item["document_title"]              # ids/titles stay (revision needs them)
    # the ids a pitch revision relies on are unaffected: they are what turn history is checked against
    from src.storage.chat_store import get_turn_chunk_ids
    assert get_turn_chunk_ids("s1", "u1") == {"c1"}


# ── an answer about the user's own file ────────────────────────────────────────────────────────────────────────────────────

def test_an_answer_about_the_users_file_offers_things_to_make_from_it_not_library_topics():
    chips = build_suggestions("answer", topic="which industry is this", section_labels=["What this is", "Student Support Agent"],
                              evidence_industries=[], has_material=True)
    labels = [c["label"] for c in chips]
    assert labels == ["Draft an outreach email", "Create a presentation", "Prepare a sales pitch"]
    assert not any("Manufacturing" in c["label"] or "More on" in c["label"] for c in chips)
    assert all("this material" in c["prompt"] for c in chips)


def test_a_step_already_taken_is_not_offered_again_for_the_file():
    chips = build_suggestions("answer", has_material=True, history_types=["EMAIL"])
    assert [c["label"] for c in chips] == ["Create a presentation", "Prepare a sales pitch"]


def test_the_summary_heading_is_never_a_go_deeper_topic():
    chips = build_suggestions("answer", section_labels=["What this is", "Industry Alignment", "Remote Patient Monitoring"], target_industries=["Healthcare"])
    assert [c["label"] for c in chips][0] == "More on Remote Patient Monitoring"
