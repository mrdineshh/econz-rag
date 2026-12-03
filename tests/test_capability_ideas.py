"""
tests/test_capability_ideas.py

When a requested use case is not in the library, existing CAPABILITIES are offered as clearly labelled ideas:
the request is reduced to capability queries, the library is searched, the model confirms which documents show
a capability that really transfers, and the answer is written as ideas. When nothing fits, Econz declines.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.conversation import query_understanding_agent as qua
from src.conversation.conversation_store import InMemoryConversationStore
from src.generation import capability_ideas as ci
from src.generation.claim_labels import _unlabelled
from src.generation.capability_ideas import CapabilityMatch, IDEAS_INTENT, find_capability_evidence
from src.generation.intent_classifier import IntentType
from src.generation.prompt_builder_v2 import build_prompt
from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedResponse, GroundedSection
from src.generation.scope_gate import ScopeVerdict
from src.retrieval.retrieval_pipeline import EvidenceItem, EvidencePackage
from src.storage.chat_store import init_chat_tables
from src.storage.feedback_store import summary

REQUEST = "Create a use case to cut emergency department waiting times at a hospital"


def _item(chunk_id, doc_id, title, text="Scores a stream of events as they arrive."):
    return EvidenceItem(
        chunk_id=chunk_id, document_id=doc_id, content=text, industry="Fintech", doc_type="use-cases",
        chunk_type="use_case", document_title=title, section="Overview", section_heading_original="Overview",
        source_uri="", source_relative_path="", content_hash="", chunk_content_hash="", qdrant_score=0.6,
        rerank_score=None, retrieval_score=0.6, retrieval_rank=1,
    )


def _package(items):
    return EvidencePackage(
        query="q", filters=None, top_k=10, top_n=10, items=items, candidate_count=len(items),
        deduplicated_count=len(items), hydrated_count=len(items), mismatched_chunk_ids=[],
        final_count=len(items), retrieval_latency_ms=1.0, reranking_latency_ms=0.0, total_latency_ms=1.0,
        source_chunk_ids=[i.chunk_id for i in items],
    )


LIBRARY = {
    "forecasting demand": [_item("RET-1", "RET-004", "Demand forecasting", "Forecasts demand from sales history.")],
    "anomaly detection": [_item("FIN-1", "FIN-001", "Real-time fraud detection"), _item("CLD-1", "CLD-002", "Cloud migration")],
}


def _fake_model(monkeypatch, plan=None, judge=None, plan_error=None, judge_error=None, confirm="all", confirm_error=None,
                confirm_words=None):
    """
    A model that answers the planning, judging and sceptical-review calls (told apart by their instructions).
    `confirm` is the list of document ids the sceptical reviewer confirms; "all" confirms whatever the judge accepted.
    """
    calls = []

    class _Models:
        def generate_content(self, **kwargs):
            system = kwargs["config"]["system_instruction"]
            calls.append(system[:30])
            if "GENERAL capabilities" in system:
                if plan_error:
                    raise plan_error
                return SimpleNamespace(text=json.dumps(plan))
            if "sceptical reviewer" in system:
                if confirm_error:
                    raise confirm_error
                ids = (judge or {}).get("relevant_doc_ids", []) if confirm == "all" else confirm
                words = "how long patients wait" if confirm_words is None else confirm_words
                return SimpleNamespace(text=json.dumps({"confirmed": [{"doc_id": i, "need_words": words} for i in ids],
                                                        "reasoning": "reviewed"}))
            if judge_error:
                raise judge_error
            return SimpleNamespace(text=json.dumps(judge))

    import src.utils.gemini_client as gc
    monkeypatch.setattr(gc, "get_gemini_client", lambda: SimpleNamespace(models=_Models()))
    return calls


def _search(query):
    for key, items in LIBRARY.items():
        if key.split()[0] in query:
            return _package(items)
    return _package([])


PLAN = {"need": "Reduce how long patients wait before a doctor sees them",
        "capability_queries": ["forecasting demand from history", "anomaly detection on live data"]}


# ── The capability search ─────────────────────────────────────────────────────

def test_ideas_come_from_the_documents_the_model_confirms_would_do_the_job(monkeypatch):
    _fake_model(monkeypatch, PLAN, {"verdict": "IDEAS", "relevant_doc_ids": ["RET-004", "FIN-001", "ghost"],
                                    "reasoning": "forecasting and anomaly scoring transfer"})
    pkg, match = find_capability_evidence(REQUEST, _search)
    assert match.found and match.need == PLAN["need"] and match.queries == PLAN["capability_queries"]
    assert match.relevant_doc_ids == ["RET-004", "FIN-001"]                  # an unknown id is dropped
    assert [i.chunk_id for i in pkg.items] == ["RET-1", "FIN-1"]             # only the confirmed documents; CLD-002 is left out
    assert pkg.final_count == 2 and pkg.source_chunk_ids == ["RET-1", "FIN-1"]


def test_a_sceptical_second_look_drops_capabilities_it_does_not_confirm(monkeypatch):
    # seen live: predictive maintenance was offered for "plan launch schedules" (a side need nobody stated)
    _fake_model(monkeypatch, PLAN, {"verdict": "IDEAS", "relevant_doc_ids": ["RET-004", "FIN-001"], "reasoning": "both"},
                confirm=["RET-004"])
    pkg, match = find_capability_evidence(REQUEST, _search)
    assert match.relevant_doc_ids == ["RET-004"] and [i.chunk_id for i in pkg.items] == ["RET-1"]


def test_a_confirmation_must_say_a_part_of_the_need_it_serves(monkeypatch):
    # seen live: "Workforce Intelligence" was confirmed for "plan orbital launch schedules" (a staffing need nobody stated).
    # What a capability is said to serve is now judged by MEANING (see tests/test_evidence_expansion.py), not by three copied words: a
    # part that is not about the need is rejected, a part that is about it is accepted however it is worded.
    judge = {"verdict": "IDEAS", "relevant_doc_ids": ["RET-004"], "reasoning": "x"}
    _fake_model(monkeypatch, PLAN, judge, confirm_words="optimise staffing of launch crews")     # not about the need
    assert find_capability_evidence(REQUEST, _search)[0] is None
    _fake_model(monkeypatch, PLAN, judge, confirm_words="")                                      # says nothing it serves
    assert find_capability_evidence(REQUEST, _search)[0] is None
    _fake_model(monkeypatch, PLAN, judge, confirm_words="how long patients wait before")
    assert find_capability_evidence(REQUEST, _search)[0] is not None


def test_when_the_second_look_confirms_nothing_there_are_no_ideas(monkeypatch):
    _fake_model(monkeypatch, PLAN, {"verdict": "IDEAS", "relevant_doc_ids": ["RET-004"], "reasoning": "maybe"}, confirm=[])
    pkg, match = find_capability_evidence(REQUEST, _search)
    assert pkg is None and not match.found


def test_when_the_second_look_cannot_run_there_are_no_ideas(monkeypatch):
    _fake_model(monkeypatch, PLAN, {"verdict": "IDEAS", "relevant_doc_ids": ["RET-004"], "reasoning": "x"},
                confirm_error=RuntimeError("down"))
    assert find_capability_evidence(REQUEST, _search)[0] is None


def test_each_capability_is_searched_and_duplicates_collapse(monkeypatch):
    _fake_model(monkeypatch, PLAN, {"verdict": "NONE", "relevant_doc_ids": [], "reasoning": "no"})
    seen = []
    find_capability_evidence(REQUEST, lambda q: (seen.append(q), _search(q))[1])
    assert seen == PLAN["capability_queries"]


def test_when_nothing_would_genuinely_do_the_job_there_are_no_ideas(monkeypatch):
    _fake_model(monkeypatch, PLAN, {"verdict": "NONE", "relevant_doc_ids": ["CLD-002"], "reasoning": "only a shared platform"})
    pkg, match = find_capability_evidence(REQUEST, _search)
    assert pkg is None and not match.found                                   # NONE wins even if ids were listed
    assert "shared platform" in match.reasoning


def test_ideas_with_no_document_named_are_no_ideas(monkeypatch):
    _fake_model(monkeypatch, PLAN, {"verdict": "IDEAS", "relevant_doc_ids": [], "reasoning": "vague"})
    assert find_capability_evidence(REQUEST, _search)[0] is None


def test_it_fails_closed_when_the_model_fails(monkeypatch):
    _fake_model(monkeypatch, plan_error=RuntimeError("boom"))
    assert find_capability_evidence(REQUEST, _search)[0] is None
    _fake_model(monkeypatch, PLAN, judge_error=RuntimeError("boom"))
    assert find_capability_evidence(REQUEST, _search)[0] is None


def test_it_declines_when_the_library_search_returns_nothing(monkeypatch):
    calls = _fake_model(monkeypatch, PLAN, {"verdict": "IDEAS", "relevant_doc_ids": ["x"], "reasoning": "x"})
    pkg, match = find_capability_evidence(REQUEST, lambda q: _package([]))
    assert pkg is None and not match.found
    assert len(calls) == 1                                                    # nothing retrieved: no point asking the judge


def test_a_request_that_names_a_topic_but_no_goal_gets_a_question_not_invented_ideas(monkeypatch):
    # Seen live: "a use case for <programme> for students and faculty" got a need the user never stated.
    calls = _fake_model(monkeypatch, {"need": "", "need_stated": False, "capability_queries": ["document search"]},
                        {"verdict": "IDEAS", "relevant_doc_ids": ["ITS-003"], "transfers": {"ITS-003": "x"}})
    pkg, match = find_capability_evidence("Create a use case for Digital Campus on Google Cloud for students", _search)
    assert pkg is None and match.verdict == "UNCLEAR" and not match.found
    assert len(calls) == 1                                                    # planned, then stopped: nothing was searched or judged


def test_a_stated_goal_is_the_default_when_the_model_does_not_say(monkeypatch):
    _fake_model(monkeypatch, PLAN, {"verdict": "IDEAS", "relevant_doc_ids": ["RET-004"], "transfers": {"RET-004": "forecast arrivals"}})
    assert find_capability_evidence(REQUEST, _search)[1].found                # PLAN has no need_stated key


def test_the_planner_is_told_when_a_goal_counts_as_stated():
    assert "need_stated" in ci._PLAN_PROMPT and "Never make a goal up" in ci._PLAN_PROMPT
    assert "DIFFERENT technique family" in ci._PLAN_PROMPT                    # several technique families are searched


def test_the_judge_says_what_job_each_capability_would_do(monkeypatch):
    _fake_model(monkeypatch, PLAN, {
        "verdict": "IDEAS", "relevant_doc_ids": ["RET-004", "FIN-001", "CLD-002"],
        "transfers": {"RET-004": "forecast patient arrivals", "FIN-001": "flag unusual vitals", "ghost": "x"},
        "reasoning": "ok"})
    pkg, match = find_capability_evidence(REQUEST, _search)
    assert match.transfers == {"RET-004": "forecast patient arrivals", "FIN-001": "flag unusual vitals"}   # CLD-002 has no job: no idea for it
    query = ci.ideas_query(REQUEST, pkg, match)
    assert query.startswith(REQUEST)
    assert "- Demand forecasting: forecast patient arrivals" in query and "- Real-time fraud detection: flag unusual vitals" in query
    assert "one idea per capability" in query


def test_without_a_mapping_the_request_is_sent_as_it_is():
    pkg = _package([_item("FIN-1", "FIN-001", "Real-time fraud detection")])
    assert ci.ideas_query(REQUEST, pkg, CapabilityMatch("IDEAS", relevant_doc_ids=["FIN-001"])) == REQUEST


def test_the_planning_prompt_keeps_the_customers_industry_words_out_of_the_search():
    assert "Leave out the user's industry words" in ci._PLAN_PROMPT
    assert "a shared platform" in ci._JUDGE_PROMPT and "Be strict" in ci._JUDGE_PROMPT
    assert "never invent a side need" in ci._JUDGE_PROMPT                      # no inventing a need to fit a capability
    assert "meaningful PART" in ci._JUDGE_PROMPT                               # but a capability need not solve the whole need


# ── Writing the ideas ─────────────────────────────────────────────────────────

def test_the_ideas_prompt_describes_capabilities_never_delivered_work(legacy_style):
    pkg = _package([_item("FIN-1", "FIN-001", "Real-time fraud detection")])
    system, _, _ = build_prompt(REQUEST, pkg, IntentType.CROSS_DOMAIN_SYNTHESIS, knowledge_type="synthesis", answer_mode="ideas")
    assert "IDEAS FROM EXISTING CAPABILITIES" in system
    for label in ('"Goal: ..."', '"Capability: ..."', '"Idea: ..."', '"Next step: ..."'):
        assert label in system
    # positive about what is possible, but never a promise
    assert "confident, constructive voice" in system and "can help" in system and "Avoid hedging" in system
    assert "never promise results, figures or timelines" in system
    assert "Never say or imply that Econz has done this" in system and "No fitting capability" in system
    assert "Never introduce a need they did not state" in system
    assert "Describe the sector application with the ANSWER FORMAT" not in system      # the synthesis layout would contradict it


def test_other_answers_do_not_get_the_ideas_rules():
    pkg = _package([_item("FIN-1", "FIN-001", "Real-time fraud detection")])
    for mode in ("", "refine"):
        system, _, _ = build_prompt("q", pkg, IntentType.CROSS_DOMAIN_SYNTHESIS, knowledge_type="synthesis", answer_mode=mode)
        assert "IDEAS FROM EXISTING CAPABILITIES" not in system


def test_idea_labels_are_not_relabelled_as_challenge_solution_outcome():
    claims = [CitedClaim(text=f"{label}: something", level=EvidenceLevel.DERIVED, chunk_ids=["FIN-1"])
              for label in ("Goal", "Need", "Capability", "Idea", "Next step", "To validate")]
    assert _unlabelled([GroundedSection(label="Predict arrivals", claims=claims)]) == []


# ── The conversation ──────────────────────────────────────────────────────────

def _ideas_answer(cited):
    claims = [CitedClaim(text="Capability: Econz scores event streams in real time.", level=EvidenceLevel.FACT, chunk_ids=cited),
              CitedClaim(text="Idea: flag unusual patient vitals the same way.", level=EvidenceLevel.DERIVED, chunk_ids=cited)] if cited else []
    return GroundedResponse(
        query=REQUEST, intent="CROSS_DOMAIN_SYNTHESIS",
        sections=[GroundedSection(label="Flag deteriorating patients", claims=claims)] if claims else [],
        is_grounded=True, out_of_scope=False, chunk_ids_used=list(cited),
        evidence_summary={"FACT": 1, "DERIVED": 1, "UNSUPPORTED": 0, "total": 2},
        generation_model="fake", generation_latency_ms=1.0,
    )


def _library_answer(cited, intent="USE_CASE_DISCOVERY", levels=("FACT", "FACT")):
    """An answer the way the library gives it: its claims are stated by the documents."""
    claims = [CitedClaim(text=f"Solution: statement {n}.", level=EvidenceLevel(level), chunk_ids=list(cited)) for n, level in enumerate(levels)]
    return GroundedResponse(query=REQUEST, intent=intent, sections=[GroundedSection(label="Cloud migration", claims=claims)],
                            is_grounded=True, out_of_scope=False, chunk_ids_used=list(cited),
                            evidence_summary={"FACT": levels.count("FACT"), "DERIVED": levels.count("DERIVED"), "UNSUPPORTED": 0, "total": len(levels)},
                            generation_model="fake", generation_latency_ms=1.0)


def _turn(monkeypatch, scope, found, cited=("FIN-1",), message=REQUEST, ideas_enabled=True, answer=None):
    """One turn with a gate verdict and a capability search result. Returns (response, generate kwargs, searches)."""
    monkeypatch.setenv("CAPABILITY_IDEAS", "true" if ideas_enabled else "false")
    library = _package([_item("CLD-1", "CLD-002", "Cloud migration")])
    captured, searches = {}, []

    def understand(q, history=None, prior=""):
        return qua.QueryUnderstandingResult(
            category=qua.QueryCategory.RAG_QUERY, standalone_query=q, deliverable_type="", deliverable_types=[],
            chat_response="", active_industries=[], resolved_reference="", confidence=0.5, source="test", rationale="")

    def generate(query, evidence_package, **kw):
        captured.update(kw, query=query, evidence=[i.chunk_id for i in evidence_package.items])
        return answer if answer is not None else _ideas_answer(list(cited))

    def capability_search(request, search, **kw):
        searches.append(request)
        return found

    with (
        patch("src.conversation.conversational_pipeline.understand_query", understand),
        patch("src.conversation.conversational_pipeline.retrieve_evidence", return_value=library),
        patch("src.conversation.conversational_pipeline.retrieve_evidence_multi_query", return_value=library),
        patch("src.conversation.conversational_pipeline.generate_grounded_response", side_effect=generate),
        patch("src.conversation.conversational_pipeline.check_scope", return_value=scope),
        patch("src.conversation.conversational_pipeline.find_capability_evidence", side_effect=capability_search),
    ):
        from src.conversation.conversational_pipeline import process_conversation_turn
        resp = process_conversation_turn(message, "conv-ideas", store=InMemoryConversationStore())
    return resp, captured, searches


def _found(*chunk_ids):
    return (
        _package([_item(c, c.split("-")[0], f"Capability {c}") for c in chunk_ids]),
        CapabilityMatch("IDEAS", relevant_doc_ids=[c.split("-")[0] for c in chunk_ids],
                        transfers={c.split("-")[0]: f"job of {c}" for c in chunk_ids}),
    )


def test_an_uncovered_request_gets_ideas_from_capabilities_instead_of_a_refusal(monkeypatch):
    resp, captured, searches = _turn(monkeypatch, ScopeVerdict("NONE", reasoning="no hospital use case"), _found("FIN-1", "RET-1"))
    g = resp.grounded_response
    assert not g.out_of_scope and g.intent == IDEAS_INTENT                       # marked as ideas
    assert searches == [REQUEST]                                                 # capabilities were searched for the request
    assert captured["answer_mode"] == "ideas" and captured["knowledge_type"] == "synthesis"
    assert captured["evidence"] == ["FIN-1", "RET-1"]                            # only the capability documents, not the cloud one
    assert captured["query"].startswith(REQUEST) and "- Capability FIN-1: job of FIN-1" in captured["query"]   # writer gets the mapping


def test_when_no_capability_fits_it_still_declines_with_the_administrator_message(monkeypatch):
    resp, captured, searches = _turn(monkeypatch, ScopeVerdict("NONE"), (None, CapabilityMatch(reasoning="nothing transfers")))
    assert resp.grounded_response.out_of_scope and "administrator" in resp.grounded_response.sections[0].claims[0].text
    assert searches == [REQUEST] and captured == {}                              # searched, found nothing, never generated


def test_when_the_request_states_no_goal_the_user_is_asked_what_to_achieve(monkeypatch):
    resp, captured, searches = _turn(monkeypatch, ScopeVerdict("NONE"), (None, CapabilityMatch("UNCLEAR", reasoning="no goal")))
    text = resp.grounded_response.sections[0].claims[0].text
    assert resp.grounded_response.out_of_scope and captured == {}             # nothing was written
    assert "doesn't say what you want to achieve" in text and "attach the brief" in text and "administrator" in text
    assert "outside the current Econz use-case library" not in text           # a question, not the generic refusal


def test_an_answer_that_cites_no_capability_is_turned_into_the_refusal(monkeypatch):
    resp, _, _ = _turn(monkeypatch, ScopeVerdict("NONE"), _found("FIN-1"), cited=())
    assert resp.grounded_response.out_of_scope                                   # the model found nothing it could cite


def test_adjacent_documents_become_ideas_too(monkeypatch):
    # the evidence is expanded around them; when the expansion confirms nothing more, the gate's own related documents stand
    resp, captured, searches = _turn(monkeypatch, ScopeVerdict("ADJACENT", relevant_doc_ids=["CLD-002"]), (None, CapabilityMatch(reasoning="nothing new")))
    assert resp.grounded_response.intent == IDEAS_INTENT and captured["answer_mode"] == "ideas"
    assert captured["evidence"] == ["CLD-1"] and searches == [REQUEST]
    assert resp.grounded_response.evidence_basis == "synthesis"


def test_covered_requests_are_answered_from_the_library_unchanged(monkeypatch):
    resp, captured, searches = _turn(monkeypatch, ScopeVerdict("COVERED", relevant_doc_ids=["CLD-002"]), None,
                                     answer=_library_answer(["CLD-1"]))
    g = resp.grounded_response
    assert not g.out_of_scope and g.intent == "USE_CASE_DISCOVERY" and "answer_mode" not in captured and searches == []


def test_the_feature_can_be_switched_off(monkeypatch):
    resp, captured, searches = _turn(monkeypatch, ScopeVerdict("NONE"), _found("FIN-1"), ideas_enabled=False)
    assert resp.grounded_response.out_of_scope and searches == [] and captured == {}


# ── What the user sees, and what the administrator sees ──────────────────────────

@pytest.fixture()
def server_module(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'ideas.db'}")
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-key")
    monkeypatch.setattr("src.retrieval.reranker._get_model", lambda: None)
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: None)
    init_chat_tables()
    import api.server as server

    server.app.dependency_overrides[server.get_current_uid] = lambda: "u1"
    yield server
    server.app.dependency_overrides.clear()


def test_ideas_are_labelled_as_ideas_and_logged_as_a_gap_in_the_library(server_module, monkeypatch):
    from src.conversation.conversation_models import ConversationResponse, ResolvedQuery, TurnIntent

    item = _item("FIN-1", "FIN-001", "Real-time fraud detection")
    grounded = _ideas_answer(["FIN-1"]).model_copy(update={"intent": IDEAS_INTENT})
    resolved = ResolvedQuery(original_user_query=REQUEST, standalone_query=REQUEST, turn_intent=TurnIntent.NEW_QUERY)
    conv = ConversationResponse(conversation_id="c", turn_id=1, user_query=REQUEST, resolved_query=resolved,
                                grounded_response=grounded, evidence_package=_package([item]))
    monkeypatch.setattr(server_module, "process_conversation_turn", lambda **kw: conv)
    body = TestClient(server_module.app).post("/api/generate", json={"query": REQUEST, "session_id": "s1"}).json()

    assert body["status_badge"] == "Ideas from existing capabilities" and body["output_type"] == "synthesis"
    md = body["response"]["user_facing"]["formatted_markdown"]
    # the notice leads with what is possible, then says plainly that these are proposals
    assert md.startswith("> **Ideas from existing capabilities.** Here are practical ways Econz's existing capabilities can help with this.")
    assert "no documented Econz use case for the topic yet" in md and "proposals rather than delivered work" in md
    assert "contact the administrator" in md
    assert "**Idea:** flag unusual patient vitals" in md and "**Capability:** Econz scores event streams" in md
    assert "> - **Real-time fraud detection** (Fintech)" in md                           # names the case, not the generic heading "Overview"
    assert "Based on existing capabilities" not in md and "Built from" not in md

    gaps = summary(days=1)["unanswered_questions"]                               # the administrator's "write this next" list
    assert gaps and gaps[0]["query"] == REQUEST
    # and it is tagged as not being in the library, with who to ask
    assert md.split("\n\n")[0].count("\n") >= 1 and "> **Not in the library.** Please contact the administrator to have it added." in md


def test_ideas_name_the_existing_cases_they_relate_to_and_carry_the_tag_through_the_api(server_module, monkeypatch):
    from src.conversation.conversation_models import ConversationResponse, ResolvedQuery, TurnIntent

    item = _item("FIN-1", "FIN-001", "Real-time fraud detection")
    related = [{"title": "AI Powered Fraud Detection", "source": "", "industry": "BFSI",
                "job": "scoring event streams for anomalies could flag unusual patient vitals"}]
    grounded = _ideas_answer(["FIN-1"]).model_copy(update={"intent": IDEAS_INTENT, "related_cases": related})
    resolved = ResolvedQuery(original_user_query=REQUEST, standalone_query=REQUEST, turn_intent=TurnIntent.NEW_QUERY)
    conv = ConversationResponse(conversation_id="c", turn_id=1, user_query=REQUEST, resolved_query=resolved,
                                grounded_response=grounded, evidence_package=_package([item]))
    monkeypatch.setattr(server_module, "process_conversation_turn", lambda **kw: conv)
    body = TestClient(server_module.app).post("/api/generate", json={"query": REQUEST, "session_id": "s2"}).json()
    md = body["response"]["user_facing"]["formatted_markdown"]
    assert "> **Related existing use cases:**" in md
    assert "> - **AI Powered Fraud Detection** (BFSI): scoring event streams for anomalies could flag unusual patient vitals" in md
    assert md.index("Related existing use cases") < md.index("Not in the library") < md.index("**Idea:**")      # notice, cases, tag, then the ideas
