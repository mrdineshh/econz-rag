"""
tests/test_rework_label.py

"Tell me more about <a use case from the library>" is an explanation of a library answer, not a generated use
case. A rework keeps the status of the answer it reworks: library stays library (with the short "explains beyond
the documents" note), generated stays generated, ideas stay ideas, and none of them is a new request for the
administrator.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import cfg
from src.conversation import conversational_pipeline as cp
from src.conversation.conversation_models import ConversationState, ConversationTurn, ResolvedQuery, TurnIntent
from src.generation.render_markdown import is_generated_use_case, render_sections_markdown
from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedResponse, GroundedSection

FACT, DERIVED = EvidenceLevel.FACT, EvidenceLevel.DERIVED


def _answer(intent, levels, label="Readmission and Care-Gap Risk Prediction", generated=None):
    # (the text mentions the topic, as the real library answer does: a "more details on X" is only a rework of
    # an answer that already talks about X)
    claims = [CitedClaim(text=f"{lab}: Vertex AI supports readmission and care-gap risk prediction, point {i}.", level=lvl, chunk_ids=["c1"])
              for i, (lab, lvl) in enumerate(zip(("Challenge", "Solution", "How it works", "What it takes", "In practice", "Outcome"), levels))]
    return GroundedResponse(
        query="q", intent=intent, sections=[GroundedSection(label=label, claims=claims)], chunk_ids_used=["c1"],
        is_grounded=True, generated=generated,
    )


def _state_after(previous):
    state = ConversationState(conversation_id="t")
    resolved = ResolvedQuery(original_user_query="healthcare use cases", standalone_query="healthcare use cases",
                             turn_intent=TurnIntent.NEW_QUERY)
    state.turns.append(ConversationTurn(turn_id=1, user_query="healthcare use cases", resolved_query=resolved, grounded_response=previous))
    return state


def _rework(monkeypatch, previous, rework_answer, message="more details on Readmission and care-gap risk prediction"):
    """Run the rework route with the given previous answer and the answer the model gives for the rework."""
    monkeypatch.setattr(cp, "build_evidence_package", lambda ids, query="": SimpleNamespace(items=[]))
    monkeypatch.setattr(cp, "generate_grounded_response", lambda **kw: rework_answer)
    state = _state_after(previous)
    resp = cp._try_refine_turn(message, state, "t", SimpleNamespace(save_state=lambda s: None), 0.0, lambda *a: None)
    assert resp is not None, "the message should have been handled as a rework"
    return resp


LIBRARY_LIST = _answer("USE_CASE_DISCOVERY", [FACT, FACT, FACT])
MOSTLY_EXPLANATION = [FACT, FACT, DERIVED, DERIVED, DERIVED, FACT]     # an elaboration: 4 of 6 points are reasoned


# ── the explicit status ──────────────────────────────────────────────────────

def test_an_inherited_status_wins_over_the_share_of_reasoned_points():
    assert not is_generated_use_case(_answer("FACTUAL_LOOKUP", MOSTLY_EXPLANATION, generated=False))
    assert is_generated_use_case(_answer("FACTUAL_LOOKUP", [FACT, FACT], generated=True))


def test_without_an_inherited_status_the_old_rules_apply_unchanged():
    assert is_generated_use_case(_answer("FACTUAL_LOOKUP", MOSTLY_EXPLANATION))               # mostly reasoned: still flagged
    assert not is_generated_use_case(_answer("FACTUAL_LOOKUP", [FACT, FACT, FACT]))
    assert is_generated_use_case(_answer("CROSS_DOMAIN_SYNTHESIS", [FACT]))


def test_a_refusal_or_chat_is_never_called_generated_whatever_it_inherited():
    refusal = _answer("OUT_OF_SCOPE", [FACT], generated=True)
    refusal.out_of_scope = True
    assert not is_generated_use_case(refusal)


# ── the scenario from the user ───────────────────────────────────────────────

def test_more_details_on_a_library_use_case_is_not_called_generated(monkeypatch):
    elaboration = _answer("FACTUAL_LOOKUP", MOSTLY_EXPLANATION)            # on its own this would be flagged
    resp = _rework(monkeypatch, LIBRARY_LIST, elaboration)
    assert resp.route in ("rework", "detail") and resp.grounded_response.generated is False
    assert not is_generated_use_case(resp.grounded_response)
    text = render_sections_markdown(resp.grounded_response)
    assert text.rstrip().endswith(f"*{cfg.EXPLANATORY_NOTE}*")               # the short, honest note instead
    assert "How it works" in text and "In practice" in text                  # and the detail is all still there


def test_a_rework_of_a_generated_answer_stays_generated(monkeypatch):
    generated = _answer("CROSS_DOMAIN_SYNTHESIS", [FACT, DERIVED])
    resp = _rework(monkeypatch, generated, _answer("FACTUAL_LOOKUP", [FACT, FACT, FACT]), message="make it shorter")
    assert resp.grounded_response.generated is True and is_generated_use_case(resp.grounded_response)


def test_a_rework_of_an_answer_flagged_for_being_mostly_reasoned_stays_flagged(monkeypatch):
    flagged = _answer("FACTUAL_LOOKUP", [DERIVED, DERIVED, FACT])
    assert is_generated_use_case(flagged)
    resp = _rework(monkeypatch, flagged, _answer("FACTUAL_LOOKUP", [FACT, FACT, FACT]), message="make it shorter")
    assert resp.grounded_response.generated is True


def test_a_rework_of_ideas_stays_ideas(monkeypatch):
    ideas = _answer("CAPABILITY_IDEAS", [FACT, DERIVED])
    resp = _rework(monkeypatch, ideas, _answer("FACTUAL_LOOKUP", [FACT, FACT]), message="make it shorter")
    assert resp.grounded_response.intent == "CAPABILITY_IDEAS" and resp.grounded_response.generated is True


# ── and it is not a new request for the administrator ─────────────────────────

@pytest.fixture()
def server_module(monkeypatch, tmp_path):
    from src.storage.chat_store import init_chat_tables
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'rework.db'}")
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-key")
    monkeypatch.setenv("RATE_LIMIT_CHAT_PER_MIN", "0")
    monkeypatch.setattr("src.retrieval.reranker._get_model", lambda: None)
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: None)
    init_chat_tables()
    import api.server as server
    server.app.dependency_overrides[server.get_current_uid] = lambda: "u1"
    yield server
    server.app.dependency_overrides.clear()


def test_reworking_ideas_is_not_logged_as_a_new_use_case_request(server_module, monkeypatch):
    from fastapi.testclient import TestClient
    from src.storage import request_store
    from src.storage.feedback_store import summary

    ideas = _answer("CAPABILITY_IDEAS", [FACT, DERIVED])
    resolved = ResolvedQuery(original_user_query="make it shorter", standalone_query="x", turn_intent=TurnIntent.CONTINUE_PREVIOUS)
    from src.conversation.conversation_models import ConversationResponse
    conv = ConversationResponse(conversation_id="c", turn_id=2, user_query="make it shorter", resolved_query=resolved,
                                grounded_response=ideas, evidence_package=None, route="rework")
    monkeypatch.setattr(server_module, "process_conversation_turn", lambda **kw: conv)
    res = TestClient(server_module.app).post("/api/generate", json={"query": "make it shorter", "session_id": "s1"})
    assert res.status_code == 200, res.text
    assert request_store.list_requests("all")["requests"] == []                  # "make it shorter" is not a request for anything
    assert summary(days=1)["unanswered_questions"] == []                         # nor a gap in the library
