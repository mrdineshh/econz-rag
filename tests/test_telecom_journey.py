"""
tests/test_telecom_journey.py

A real conversation that went wrong:
  1. "an AI assistant to track sales for a telecom company"  -> ideas from existing capabilities
  2. "brief me more about this 'AI Sales Research Assistant for Telecom Sales'" -> was treated as a brand-new question,
     lost the idea's context and was labelled "not an existing Econz use case"
  3. "generate a ppt on this topic" -> built from unrelated library use cases, invented specifics, and said nothing
     about being a proposal

An idea named by its title is a follow-up on that idea, a deck built on ideas keeps only that evidence and is marked
a proposal (inside the file as well).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.conversation import conversational_pipeline as cp
from src.conversation.conversation_models import ConversationState, ConversationTurn, ResolvedQuery, TurnIntent
from src.conversation.followup import section_for_mention
from src.generation.proposal import PROPOSAL_BANNER, PROPOSAL_DELIVERABLE_RULES, mark_as_proposal
from src.generation.render_markdown import is_generated_use_case
from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedResponse, GroundedSection

CRM = "CRM 360 for Telecom Sales Oversight"
RESEARCH = "AI Sales Research Assistant for Telecom Sales"


def _ideas_answer():
    def section(label, chunk):
        return GroundedSection(label=label, claims=[
            CitedClaim(text=f"Goal: {label}.", level=EvidenceLevel.DERIVED, chunk_ids=[chunk]),
            CitedClaim(text="Capability: from the library.", level=EvidenceLevel.FACT, chunk_ids=[chunk]),
        ])
    return GroundedResponse(
        query="q", intent="CAPABILITY_IDEAS", sections=[section(CRM, "CRM-001_chunk_0001"), section(RESEARCH, "AI-007_chunk_0001")],
        chunk_ids_used=["CRM-001_chunk_0001", "AI-007_chunk_0001"], is_grounded=True, generated=True)


def _state(previous):
    state = ConversationState(conversation_id="t")
    resolved = ResolvedQuery(original_user_query="telecom sales", standalone_query="telecom sales", turn_intent=TurnIntent.NEW_QUERY)
    state.turns.append(ConversationTurn(turn_id=1, user_query="telecom sales", resolved_query=resolved, grounded_response=previous))
    return state


def _turn(previous=None):
    return _state(previous or _ideas_answer()).turns[0]


# â”€â”€ naming an idea by its title â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def test_an_idea_named_by_its_title_is_found():
    s = section_for_mention(_turn(), f'brief me more about this "{RESEARCH}"')
    assert s is not None and s.label == RESEARCH
    assert section_for_mention(_turn(), f"tell me more about {CRM.lower()}").label == CRM


def test_a_new_question_that_only_shares_words_is_not_taken_for_a_follow_up():
    assert section_for_mention(_turn(), "what is an AI sales assistant for retail banks") is None
    assert section_for_mention(_turn(), "list the sales research use cases") is None


def test_the_title_must_be_asked_about_not_merely_present():
    assert section_for_mention(_turn(), RESEARCH) is None                      # no "more / explain / describe ..." at all
    assert section_for_mention(_turn(), "more about sales") is None


def test_a_one_word_title_is_never_matched():
    one = GroundedResponse(query="q", intent="USE_CASE_DISCOVERY", chunk_ids_used=["c"], is_grounded=True, sections=[
        GroundedSection(label="Deliverable", claims=[CitedClaim(text="x", level=EvidenceLevel.FACT, chunk_ids=["c"])])])
    assert section_for_mention(_turn(one), "tell me more about the deliverable") is None


def test_the_longest_matching_title_wins():
    resp = _ideas_answer()
    resp.sections.append(GroundedSection(label="AI Sales Research", claims=resp.sections[1].claims))
    assert section_for_mention(_turn(resp), f"explain {RESEARCH}").label == RESEARCH


# â”€â”€ the follow-up stays an idea, on that idea's own evidence â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def test_brief_me_more_about_an_idea_is_a_detail_on_that_idea(monkeypatch):
    seen = {}
    monkeypatch.setattr(cp, "_rebuild_evidence", lambda ids, query, state: seen.setdefault("ids", ids) and SimpleNamespace(items=[]))
    detail = GroundedResponse(
        query="q", intent="FACTUAL_LOOKUP", chunk_ids_used=["AI-007_chunk_0001"], is_grounded=True,
        sections=[GroundedSection(label=RESEARCH, claims=[CitedClaim(text="Goal: x.", level=EvidenceLevel.FACT, chunk_ids=["AI-007_chunk_0001"])])])
    asked = {}
    monkeypatch.setattr(cp, "generate_grounded_response", lambda **kw: asked.update(kw) or detail)
    resp = cp._try_refine_turn(f'brief me more about this "{RESEARCH}"', _state(_ideas_answer()), "t",
                               SimpleNamespace(save_state=lambda s: None), 0.0, lambda *a: None)
    assert resp is not None and resp.route == "detail"
    assert seen["ids"] == ["AI-007_chunk_0001"]                          # only this idea's evidence, not the CRM one
    assert resp.grounded_response.intent == "CAPABILITY_IDEAS" and is_generated_use_case(resp.grounded_response)
    assert "do not invent" in asked["query"].lower() and "next step" in asked["query"].lower()


def test_a_brand_new_question_does_not_take_the_follow_up_route(monkeypatch):
    monkeypatch.setattr(cp, "_rebuild_evidence", lambda *a: SimpleNamespace(items=[]))
    resp = cp._try_refine_turn("what is an AI sales assistant for retail banks", _state(_ideas_answer()), "t",
                               SimpleNamespace(save_state=lambda s: None), 0.0, lambda *a: None)
    assert resp is None


# â”€â”€ a deck built on ideas is a proposal, inside the file too â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _deck():
    return SimpleNamespace(content={"slides": [
        {"slide_type": "title_slide", "title": RESEARCH, "subtitle": "Empowering telecom sales teams."},
        {"slide_type": "current_state", "title": "THE CHALLENGE"}]})


def test_the_title_slide_says_it_is_a_proposal():
    deck = _deck()
    mark_as_proposal(deck)
    assert deck.content["slides"][0]["subtitle"] == "Proposal concept - Empowering telecom sales teams."
    mark_as_proposal(deck)                                               # marking twice changes nothing
    assert deck.content["slides"][0]["subtitle"].count("Proposal concept") == 1


def test_marking_never_loses_a_deliverable_of_another_shape():
    for odd in (SimpleNamespace(content=None), SimpleNamespace(content={"slides": "x"}), SimpleNamespace(content={})):
        mark_as_proposal(odd)                                            # must not raise
    empty_subtitle = SimpleNamespace(content={"slides": [{"slide_type": "title_slide", "subtitle": ""}]})
    mark_as_proposal(empty_subtitle)
    assert "Proposal concept" in empty_subtitle.content["slides"][0]["subtitle"]


def test_the_writer_is_told_not_to_invent_specifics():
    for word in ("PROPOSAL", "Do not invent", "job titles", "figures", "phases", "to be confirmed"):
        assert word in PROPOSAL_DELIVERABLE_RULES
    assert "not a delivered Econz" in PROPOSAL_BANNER and "solutions team" in PROPOSAL_BANNER


# â”€â”€ the server sends the notice with the deliverable â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _server_answer(monkeypatch, tmp_path, proposal):
    from fastapi.testclient import TestClient
    from src.conversation.conversation_models import ConversationResponse
    from src.generation.content_agent.models import DeliverableContent, DeliverableType
    from src.storage.chat_store import init_chat_tables

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'p.db'}")
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-key")
    monkeypatch.setenv("RATE_LIMIT_CHAT_PER_MIN", "0")
    monkeypatch.setattr("src.retrieval.reranker._get_model", lambda: None)
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: None)
    init_chat_tables()
    import api.server as server
    server.app.dependency_overrides[server.get_current_uid] = lambda: "u1"
    try:
        email = DeliverableContent(type=DeliverableType.EMAIL, format="json", validation_status="PASS", content={
            "subject": "S", "greeting": "Hi", "body": "Body", "cta": "Call?", "sign_off": "Bye"})
        resolved = ResolvedQuery(original_user_query="email it", standalone_query="x", turn_intent=TurnIntent.CONTINUE_PREVIOUS)
        grounded = GroundedResponse(query="q", intent="RECOMMENDATION", chunk_ids_used=[], is_grounded=True, sections=[
            GroundedSection(label="Deliverable", claims=[CitedClaim(text="Your email is ready.", level=EvidenceLevel.DERIVED, chunk_ids=[])])])
        from src.conversation.conversation_models import ConversationResponse
        conv = ConversationResponse(conversation_id="c", turn_id=2, user_query="email it", resolved_query=resolved,
                                    grounded_response=grounded, evidence_package=None, deliverables=[email], proposal_basis=proposal)
        monkeypatch.setattr(server, "process_conversation_turn", lambda **kw: conv)
        res = TestClient(server.app).post("/api/generate", json={"query": "email it", "session_id": "s1"})
        assert res.status_code == 200, res.text
        return res.json()
    finally:
        server.app.dependency_overrides.clear()


def test_the_server_sends_the_proposal_notice_with_a_deliverable_built_on_ideas(monkeypatch, tmp_path):
    body = _server_answer(monkeypatch, tmp_path, proposal=True)
    assert body["response"]["proposal_notice"] == PROPOSAL_BANNER


def test_an_ordinary_deliverable_carries_no_proposal_notice(monkeypatch, tmp_path):
    assert "proposal_notice" not in _server_answer(monkeypatch, tmp_path, proposal=False)["response"]

