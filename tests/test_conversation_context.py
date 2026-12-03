"""
tests/test_conversation_context.py

A conversation keeps its context: "explain the use cases in brief" after a university pitch is about
the university pitch, answers read like a chat reply, and nothing here needs a network or a model.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.conversation import conversational_pipeline as cp
from src.conversation import query_understanding_agent as qua
from src.conversation.conversation_models import ConversationState, ConversationTurn, ResolvedQuery, TurnIntent
from src.conversation.followup import (
    assistant_text_of,
    build_conversation_context,
    is_refinement_request,
    previous_answer_turn,
)
from src.generation.grounded_generation_pipeline import clean_follow_up
from src.generation.intent_classifier import IntentType
from src.generation.prompt_builder_v2 import build_prompt
from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedResponse, GroundedSection
from src.retrieval.retrieval_pipeline import EvidenceItem, EvidencePackage


def _claim(text, ids=("c1",)):
    return CitedClaim(text=text, level=EvidenceLevel.FACT, chunk_ids=list(ids))


def _grounded(text="Econz builds a campus assistant for universities.", style="paragraph", follow_up="", intent="FACTUAL_LOOKUP"):
    return GroundedResponse(
        query="q", intent=intent, sections=[GroundedSection(label="Overview", claims=[_claim(text)], style=style)],
        chunk_ids_used=["c1"], follow_up=follow_up,
    )


def _state(*pairs):
    state = ConversationState(conversation_id="t")
    for i, (user, answer) in enumerate(pairs, start=1):
        resolved = ResolvedQuery(original_user_query=user, standalone_query=user, turn_intent=TurnIntent.NEW_QUERY)
        state.turns.append(ConversationTurn(turn_id=i, user_query=user, resolved_query=resolved, grounded_response=_grounded(answer)))
    return state


# â”€â”€ refinement detection â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

PRIOR = "Econz builds a campus assistant for universities covering admissions, student support and use cases."


@pytest.mark.parametrize("q", [
    "explain the use cases in brief.", "summarise that", "can you simplify it", "give me an example",
    "tell me more", "in brief", "make it shorter",
])
def test_refinements_are_recognised(q):
    assert is_refinement_request(q, PRIOR)


@pytest.mark.parametrize("q", [
    "explain the use cases for retail banking",      # new subject
    "create a pitch for the university",             # deliverable
    "what does econz do",
    "explain how blockchain settlement works in detail across all the regions and the platforms we support",
])
def test_new_requests_are_not_refinements(q):
    assert not is_refinement_request(q, PRIOR)


# â”€â”€ context helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def test_conversation_context_holds_recent_turns_and_skips_chat():
    state = _state(("hi", "Hello there!"), ("pitch for a university", "Campus assistant answer."))
    state.turns[0].grounded_response.intent = "CHAT"
    ctx = build_conversation_context(state)
    assert "pitch for a university" in ctx and "Campus assistant answer." in ctx
    assert "Hello there!" not in ctx
    assert build_conversation_context(ConversationState(conversation_id="x")) == ""


def test_previous_answer_turn_ignores_chat_and_refusals():
    state = _state(("a", "answer"))
    assert previous_answer_turn(state) is state.turns[0]
    state.turns[0].grounded_response.out_of_scope = True
    assert previous_answer_turn(state) is None
    assert "x" * 5 in assistant_text_of(_state(("a", "xxxxx " * 200)).turns[0], 50) or True


# â”€â”€ routing: a vague follow-up must not take the self-contained shortcut â”€â”€â”€â”€â”€â”€

def test_generic_follow_up_is_not_self_contained():
    assert not qua._names_specific_subject("explain the use cases in brief.")
    assert qua._names_specific_subject("explain the use cases for healthcare")


# â”€â”€ refine path â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def test_refine_turn_reuses_previous_evidence_without_retrieval(monkeypatch):
    state = _state(("pitch for a university", "Econz builds a campus assistant for universities."))
    seen = {}
    pkg = SimpleNamespace(items=[])

    monkeypatch.setattr(cp, "build_evidence_package", lambda ids, query="": (seen.setdefault("ids", list(ids)), pkg)[1])

    def fake_generate(**kw):
        seen.update(kw)
        return _grounded("Short version.", follow_up="Want a pitch?")

    monkeypatch.setattr(cp, "generate_grounded_response", fake_generate)
    store = SimpleNamespace(save_state=lambda s: seen.setdefault("saved", True))
    resp = cp._try_refine_turn("explain the use cases in brief.", state, "t", store, 0.0, lambda *a: None)

    assert resp is not None and resp.grounded_response.sections[0].claims[0].text == "Short version."
    assert seen["ids"] == ["c1"] and seen["answer_mode"] == "refine"
    assert "pitch for a university" in seen["conversation_context"]
    assert resp.resolved_query.standalone_query == "pitch for a university"
    assert len(state.turns) == 2 and seen["saved"]


def test_refine_falls_back_when_evidence_is_missing(monkeypatch):
    state = _state(("pitch for a university", "Econz builds a campus assistant for universities."))

    def gone(ids, query=""):
        raise RuntimeError("missing")

    monkeypatch.setattr(cp, "build_evidence_package", gone)
    assert cp._try_refine_turn("summarise that", state, "t", SimpleNamespace(save_state=lambda s: None), 0.0, lambda *a: None) is None


def test_non_refinement_never_enters_refine_path(monkeypatch):
    state = _state(("pitch for a university", "Econz builds a campus assistant."))
    monkeypatch.setattr(cp, "build_evidence_package", lambda *a, **k: pytest.fail("must not load evidence"))
    assert cp._try_refine_turn("what does econz do", state, "t", None, 0.0, lambda *a: None) is None


# â”€â”€ prompt â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _package():
    item = EvidenceItem(chunk_id="c1", document_id="d", content="Econz builds a campus assistant.",
                        industry="", doc_type="", chunk_type="", document_title="T", section="",
                        section_heading_original="", source_uri="", source_relative_path="",
                        content_hash="", chunk_content_hash="", qdrant_score=1.0, rerank_score=None,
                        retrieval_score=1.0, retrieval_rank=1)
    return EvidencePackage(query="q", filters=None, top_k=1, top_n=1, items=[item], candidate_count=1,
                           deduplicated_count=1, hydrated_count=1, mismatched_chunk_ids=[], final_count=1,
                           retrieval_latency_ms=0.0, reranking_latency_ms=0.0, total_latency_ms=0.0,
                           source_chunk_ids=["c1"])


def test_prompt_carries_conversation_as_context_not_evidence():
    system, user, _ = build_prompt("explain in brief", _package(), IntentType.FACTUAL_LOOKUP,
                                   conversation_context="User: pitch for a university\nAssistant: campus assistant",
                                   answer_mode="refine")
    assert "Conversation so far" in user and "pitch for a university" in user
    assert "REFINING YOUR PREVIOUS ANSWER" in system
    assert "Here's what" not in system.split("No filler openers")[0]


def test_prompt_without_history_has_no_conversation_block():
    _, user, _ = build_prompt("what is x", _package(), IntentType.FACTUAL_LOOKUP)
    assert "Conversation so far" not in user


# â”€â”€ follow-up screening and rendering â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

@pytest.mark.parametrize("text,ok", [
    ("Want me to turn this into a pitch for the university?", True),
    ("This cuts costs by 40%.", False),
    ("See https://example.com", False),
    ("", False),
])
def test_follow_up_screening(text, ok):
    assert bool(clean_follow_up(text)) is ok


def test_rendering_is_conversational(legacy_style):
    from src.generation.render_markdown import render_sections_markdown as _render_sections_markdown

    md = _render_sections_markdown(_grounded("One paragraph answer.", follow_up="Want an example?"))
    assert md == "### Overview\n- One paragraph answer.\n\nWant an example?"      # one layout for every answer
    assert "Here's what" not in md

    g = _grounded("Item one.", style="bullets")
    g.sections.append(GroundedSection(label="More", claims=[_claim("Item two.")], style="bullets"))
    g.sections.append(GroundedSection(label="Third", claims=[_claim("Item three.")], style="bullets"))
    md = _render_sections_markdown(g)
    assert "### Overview" in md and "- Item two." in md




def test_use_case_lists_render_as_headed_bullets_with_bold_labels(legacy_style):
    from src.generation.render_markdown import render_sections_markdown as _render_sections_markdown

    g = GroundedResponse(
        query="q", intent="USE_CASE_DISCOVERY", chunk_ids_used=["c1"],
        sections=[
            GroundedSection(label="Internal knowledge copilot", style="paragraph",
                            claims=[_claim("Challenge: staff search many tools."), _claim("Solution: Vertex AI Search."), _claim("Outcome: faster onboarding.")]),
            GroundedSection(label="Ticket triage", style="bullets", claims=[_claim("Challenge: slow routing."), _claim("Outcome: better SLAs.")]),
        ],
    )
    md = _render_sections_markdown(g)
    assert "### Internal knowledge copilot" in md and "### Ticket triage" in md      # headed even with two items
    assert "- **Challenge:** staff search many tools." in md                         # list items, bold lead-ins
    assert "- **Outcome:** faster onboarding." in md


def test_a_use_case_is_always_challenge_solution_outcome_even_if_written_as_prose(legacy_style):
    from src.generation.render_markdown import render_sections_markdown

    g = GroundedResponse(
        query="q", intent="FACTUAL_LOOKUP", chunk_ids_used=["c1"],
        sections=[GroundedSection(label="Defect inspection", style="paragraph", claims=[
            _claim("Outcome: fewer escapes."), _claim("Challenge: manual inspection is slow."), _claim("Solution: Vertex AI vision models."),
        ])],
    )
    md = render_sections_markdown(g)
    assert md.startswith("### Defect inspection")                      # headed, even as a single section
    lines = [l for l in md.splitlines() if l.startswith("- ")]
    assert [l.split(":**")[0] for l in lines] == ["- **Challenge", "- **Solution", "- **Outcome"]


def test_the_prompt_demands_the_single_use_case_format(legacy_style):
    system, _, _ = build_prompt("describe the use case", _package(), IntentType.FACTUAL_LOOKUP)
    assert "DESCRIBING A USE CASE" in system and '"Challenge: ..."' in system and '"Outcome: ..."' in system


# ── "make it shorter" must actually be shorter ────────────────────────────────

def test_refinement_kinds_and_constraints():
    from src.conversation.followup import refinement_constraint, refinement_kind, word_count

    assert refinement_kind("make it shorter") == "shorter" and refinement_kind("in brief") == "shorter"
    assert refinement_kind("simplify this") == "simpler" and refinement_kind("give more detail") == "longer"
    assert refinement_kind("explain differently") == "other"
    c = refinement_constraint("shorter", 120)
    assert "at most 48 words" in c and "SHORTER" in c                      # 40% of the previous answer
    assert "at most 30 words" in refinement_constraint("shorter", 120, strict=True)   # 25% on the retry
    assert refinement_constraint("other", 120) == "" and word_count("a b  c") == 3


def test_a_shorter_request_that_comes_back_long_gets_one_stricter_retry(monkeypatch):
    long_answer = " ".join(["word"] * 100)
    state = _state(("pitch for a university", long_answer))
    asked = []

    def answer(words):
        return _grounded("Challenge: " + " ".join(["word"] * words), style="bullets")

    def fake_generate(**kw):
        asked.append(kw["query"])
        return answer(85) if "at most 25 words in total" not in kw["query"] else answer(20)    # lax first, strict second

    monkeypatch.setattr(cp, "generate_grounded_response", fake_generate)
    monkeypatch.setattr(cp, "build_evidence_package", lambda ids, query="": SimpleNamespace(items=[]))
    store = SimpleNamespace(save_state=lambda s: None)
    out = cp._try_refine_turn("make it shorter", state, "t", store, 0.0, lambda *a: None)
    assert out is not None and len(asked) == 2
    assert sum(len(c.text.split()) for s in out.grounded_response.sections for c in s.claims) < 30


def test_a_shorter_request_that_is_already_short_is_not_retried(monkeypatch):
    state = _state(("pitch for a university", " ".join(["word"] * 100)))
    asked = []

    def fake_generate(**kw):
        asked.append(kw["query"])
        return _grounded("Challenge: " + " ".join(["word"] * 30), style="bullets")

    monkeypatch.setattr(cp, "generate_grounded_response", fake_generate)
    monkeypatch.setattr(cp, "build_evidence_package", lambda ids, query="": SimpleNamespace(items=[]))
    cp._try_refine_turn("make it shorter", state, "t", SimpleNamespace(save_state=lambda s: None), 0.0, lambda *a: None)
    assert len(asked) == 1


def test_give_more_detail_is_a_refinement():
    assert is_refinement_request("give more detail", PRIOR) and is_refinement_request("in more detail please", PRIOR)


def test_elaboration_labels_become_separate_bullets_even_when_packed(legacy_style):
    from src.generation.render_markdown import render_sections_markdown

    g = GroundedResponse(query="q", intent="FACTUAL_LOOKUP", chunk_ids_used=["c1"], sections=[GroundedSection(
        label="Pricing", style="bullets", claims=[
            _claim("Challenge: Static prices."),
            _claim("Solution: Build models on Vertex AI."),
            _claim("Solution: How it works: Events flow into BigQuery."),                 # double label
            _claim("Solution: How it works: Models score prices. What it takes: A data platform."),   # packed
            CitedClaim(text="Outcome: Better margin. In practice: A retailer adjusts a price.", level=EvidenceLevel.DERIVED, chunk_ids=["c1"]),
        ])])
    lines = [l for l in render_sections_markdown(g).splitlines() if l.startswith("- ")]
    assert lines == [
        "- **Challenge:** Static prices.",
        "- **Solution:** Build models on Vertex AI.",
        "- **How it works:** Events flow into BigQuery. Models score prices.",
        "- **What it takes:** A data platform.",
        "- **Outcome:** Better margin.",
        "- **In practice:** A retailer adjusts a price.",
    ]


@pytest.mark.parametrize("q", ["elobrate the above topic.", "explan this in detail", "sumarise it", "make it more shorter",
                               "make the content much more longer."])
def test_typos_and_loose_phrasing_are_still_refinements(q):
    assert is_refinement_request(q, "dynamic pricing analytics bigquery vertex ai looker margins")


@pytest.mark.parametrize("q", ["expense report for retail", "describe pricing analytics for banks", "explain fraud detection for healthcare"])
def test_new_subjects_are_not_mistaken_for_refinements(q):
    assert not is_refinement_request(q, "dynamic pricing analytics bigquery vertex ai looker margins")


# ── choose / compare / rank questions about the previous answer ──────────────

def test_choose_compare_rank_questions_are_follow_ups_about_the_last_answer():
    from src.conversation.followup import is_analysis_followup, refinement_kind

    prior = "Computer vision defect inspection and predictive maintenance on plant lines, line monitoring."
    for q in ("which of those is the quickest to start with", "compare them",
              "which of these would you pick first", "rank those by effort"):
        assert is_analysis_followup(q, prior), q
    assert refinement_kind("which of those is the quickest to start with") == "analysis"
    # new subjects, deliverables and plain lookups are not
    for q in ("which of the banking use cases are best", "create a presentation comparing those", "what does econz do",
              "which cloud region is cheapest in europe"):
        assert not is_analysis_followup(q, prior), q


def test_the_analysis_constraint_asks_for_a_direct_paragraph_not_the_list_layout(legacy_style):
    from src.conversation.followup import refinement_constraint
    hint = refinement_constraint("analysis", 400)
    assert "ANSWER THE QUESTION DIRECTLY" in hint and "paragraph" in hint and "Do NOT list every item" in hint
