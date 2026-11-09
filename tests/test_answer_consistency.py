"""
tests/test_answer_consistency.py

Golden tests for answer routing, consistency and honesty. They are deterministic (no LLM, no
network): they pin the behaviour that was wrong in real conversations —

  * a question about Econz was answered with generic small talk and an "Evidence-backed" badge,
  * "give me the use cases on X" and "list all the use cases on X" took different retrieval paths
    and returned different amounts of content,
  * a list request was capped at three sections,
  * the same question opened with a random greeting and was generated with default sampling.

If one of these starts failing, answer quality has regressed. Add new real-world phrasings to the
tables below rather than loosening a check.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.conversation import query_understanding_agent as qua
from src.conversation.conversation_models import ConversationResponse, ResolvedQuery, TurnIntent
from src.conversation.query_understanding_agent import QueryCategory, understand_query
from src.generation.intent_classifier import IntentType
from src.generation.prompt_builder_v2 import build_prompt
from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedResponse, GroundedSection
from src.retrieval.query_director import COMPANY_OVERVIEW_TOPIC, RetrievalMode, plan_retrieval_rules
from src.retrieval.retrieval_pipeline import EvidenceItem, EvidencePackage
from src.storage.chat_store import init_chat_tables


# ── Routing: what is small talk, what is a knowledge-base question ────────────

@pytest.fixture()
def no_llm(monkeypatch):
    """Queries in the tables below must be decided by rules alone — fail if a model is consulted."""
    def _boom(*a, **k):
        raise AssertionError("the language model should not be needed for this query")
    monkeypatch.setattr(qua, "_call_adk_agent", _boom)


COMPANY_QUESTIONS = [
    "i would like to exploer econz capabilities",
    "what does econz do?",
    "What does Econz do",
    "who is econz",
    "tell me about econz",
    "explain more about Econz",
    "What are your capabilities?",
    "what do you offer",
    "what services do you offer",
    "what solutions does econz provide",
    "show me econz's offerings",
    "what is econz",
]

SMALL_TALK = [
    "hello", "hi", "hey there", "good morning", "thanks!", "thank you so much", "ok", "got it",
    "that was helpful", "bye", "what can you do", "how can you help me", "who are you",
]

DELIVERABLE_REQUESTS = [
    "create a presentation on econz capabilities",
    "prepare a pitch for manufacturing",
    "draft an email about healthcare use cases",
]


@pytest.mark.parametrize("query", COMPANY_QUESTIONS)
@pytest.mark.offline_profile_only        # pins the keyword-rule path (no model); the live path is covered by eval/understanding_gold.json
def test_questions_about_econz_are_answered_from_the_knowledge_base(no_llm, query):
    result = understand_query(query, [], "")
    assert result.category == QueryCategory.RAG_QUERY, f"{query!r} was routed to {result.category}"
    assert result.standalone_query == COMPANY_OVERVIEW_TOPIC
    assert not result.chat_response


@pytest.mark.parametrize("query", SMALL_TALK)
@pytest.mark.offline_profile_only
def test_greetings_thanks_and_assistant_meta_stay_conversational(no_llm, query):
    assert understand_query(query, [], "").category == QueryCategory.CHAT


@pytest.mark.parametrize("query", DELIVERABLE_REQUESTS)
@pytest.mark.offline_profile_only
def test_company_wording_does_not_hijack_deliverable_requests(no_llm, query):
    assert understand_query(query, [], "").category in (QueryCategory.DELIVERABLE, QueryCategory.DELIVERABLE_FOLLOWUP)


def test_company_overview_plan_is_deterministic_and_unfiltered():
    plan = plan_retrieval_rules(COMPANY_OVERVIEW_TOPIC)
    assert plan is not None and plan.source == "rules"            # no planner LLM call
    assert plan.retrieval_mode == RetrievalMode.BROAD_DISCOVERY.value
    assert plan.structured_filters == {} and plan.target_industries == []
    assert len(plan.search_queries) >= 2


# ── Consistency: one intent => one plan, whatever the wording ─────────────────

INDUSTRIES = {
    "manufacturing": "Manufacturing",
    "healthcare": "Healthcare",
    "banking": "BFSI",
    "retail": "Retail & E-commerce",
    "pharma": "Pharmaceuticals & Life Sciences",
}

USE_CASE_PHRASINGS = [
    "give me the use cases on {x} industry",
    "list all the use cases on {x} industry.",
    "what are the use cases for {x}",
    "show me use cases in {x}",
    "use cases for {x}",
    "tell me the {x} use cases",
    "{x} use cases",
    "which use cases exist in {x}",
    "what use cases do you have for {x}",
]


@pytest.mark.parametrize("word,canonical", INDUSTRIES.items())
def test_every_phrasing_of_a_use_case_request_gets_the_same_plan(word, canonical):
    plans = {}
    for template in USE_CASE_PHRASINGS:
        query = template.format(x=word)
        plan = plan_retrieval_rules(query)
        assert plan is not None, f"{query!r} fell through to the planner LLM"
        plans[query] = (
            plan.retrieval_mode, plan.intent, tuple(plan.target_industries),
            plan.completeness_required, json.dumps(plan.structured_filters, sort_keys=True),
        )
    assert len(set(plans.values())) == 1, f"phrasings disagree: {plans}"
    mode, intent, industries, completeness, filters = next(iter(plans.values()))
    assert mode == RetrievalMode.FILTERED_LIST.value             # the COMPLETE set, not a top-k sample
    assert intent == "USE_CASE_DISCOVERY" and completeness is True
    assert industries == (canonical,)


@pytest.mark.parametrize(
    "query,expected_mode",
    [
        ("compare banking and retail use cases", RetrievalMode.COMPARISON.value),
        ("how could manufacturing use cases apply to airports", RetrievalMode.SYNTHESIS.value),
        ("prepare a pitch for manufacturing use cases", RetrievalMode.SEMANTIC.value),
        ("how does Vertex AI help in healthcare", RetrievalMode.SEMANTIC.value),
    ],
)
def test_other_question_types_keep_their_own_retrieval_path(query, expected_mode):
    assert plan_retrieval_rules(query).retrieval_mode == expected_mode


# ── Output contract: a list request is not capped, a summary still is ─────────

def _evidence(n_docs=3, doc_type="use-cases"):
    items = []
    for i in range(1, n_docs + 1):
        items.append(EvidenceItem(
            chunk_id=f"c{i}", document_id=f"d{i}", content=f"Content of use case number {i} about inspection.",
            industry="Manufacturing", doc_type=doc_type, chunk_type="body", document_title=f"Use Case {i} Title",
            section="Overview", section_heading_original="Overview", source_uri="", source_relative_path="",
            content_hash="", chunk_content_hash="", qdrant_score=0.9, rerank_score=None, retrieval_score=0.9,
            retrieval_rank=i,
        ))
    return items


def _package(items):
    return EvidencePackage(
        query="q", filters=None, top_k=len(items), top_n=len(items), items=items, candidate_count=len(items),
        deduplicated_count=len(items), hydrated_count=len(items), mismatched_chunk_ids=[], final_count=len(items),
        retrieval_latency_ms=0, reranking_latency_ms=0, total_latency_ms=0, source_chunk_ids=[i.chunk_id for i in items],
    )


def test_list_requests_are_not_capped_at_three_sections():
    system, user, ids = build_prompt("list all manufacturing use cases", _package(_evidence(5)), IntentType.USE_CASE_DISCOVERY)
    assert "Maximum 3 sections" not in system
    assert "LIST OF USE CASES" in system and "NO limit on the number of sections" in system
    # every document is named so none can be overlooked
    for i in range(1, 6):
        assert f"Use Case {i} Title" in user
    assert ids == [f"c{i}" for i in range(1, 6)]


@pytest.mark.parametrize("intent", [IntentType.FACTUAL_LOOKUP, IntentType.RECOMMENDATION, IntentType.COMPARISON])
def test_summary_style_questions_keep_the_short_format(intent):
    system, user, _ = build_prompt("what is predictive maintenance", _package(_evidence(3)), intent)
    assert "Never exceed 4 sections" in system
    assert "Documents in the evidence" not in user


# ── Determinism: same question, same evidence, same settings ──────────────────

def test_grounded_answers_use_zero_temperature_and_a_fixed_seed(monkeypatch):
    from src.generation import grounded_generation_pipeline as gp

    seen = {}

    class FakeModels:
        def generate_content(self, **kw):
            seen["config"] = kw["config"]
            return SimpleNamespace(text=json.dumps({"intent": "FACTUAL_LOOKUP", "sections": []}))

    monkeypatch.delenv("RAG_TEMPERATURE", raising=False)
    monkeypatch.delenv("RAG_SEED", raising=False)
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: SimpleNamespace(models=FakeModels()))
    gp._call_gemini("sys", "user", "model-x", max_retries=0)
    assert seen["config"].temperature == 0.0
    assert seen["config"].seed == 7


def test_the_opening_line_is_the_same_every_time():
    from src.generation.grounded_generation_pipeline import conversational_preamble

    for kwargs in ({"intent": "rag"}, {"intent": "deliverable", "deliverable_type": "PITCH"},
                   {"intent": "deliverable", "deliverable_type": "PRESENTATION"}, {"intent": "deliverable", "deliverable_type": "EMAIL"}):
        assert len({conversational_preamble(**kwargs) for _ in range(40)}) == 1, kwargs
    assert conversational_preamble(intent="chat") == ""


# ── What the user sees: honest badge, guaranteed-complete list ────────────────

@pytest.fixture()
def server_module(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'consistency.db'}")
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-key")
    monkeypatch.setattr("src.retrieval.reranker._get_model", lambda: None)
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: None)
    init_chat_tables()
    import api.server as server

    server.app.dependency_overrides[server.get_current_uid] = lambda: "u1"
    yield server
    server.app.dependency_overrides.clear()


def _conv(plan_query, cited, items):
    claims = [CitedClaim(text=f"Claim about {cid}", level=EvidenceLevel.FACT, chunk_ids=[cid]) for cid in cited]
    grounded = GroundedResponse(
        query=plan_query, intent="USE_CASE_DISCOVERY",
        sections=[GroundedSection(label="Inspection", claims=claims)],
        is_grounded=True, out_of_scope=False, chunk_ids_used=list(cited),
        evidence_summary={"FACT": len(claims), "DERIVED": 0, "UNSUPPORTED": 0, "total": len(claims)},
        generation_model="fake", generation_latency_ms=1.0,
    )
    resolved = ResolvedQuery(
        original_user_query=plan_query, standalone_query=plan_query, turn_intent=TurnIntent.NEW_QUERY,
        retrieval_plan=plan_retrieval_rules(plan_query),
    )
    return ConversationResponse(
        conversation_id="c", turn_id=1, user_query=plan_query, resolved_query=resolved,
        grounded_response=grounded, evidence_package=_package(items),
    )


def _ask(server, monkeypatch, conv):
    monkeypatch.setattr(server, "process_conversation_turn", lambda **kw: conv)
    res = TestClient(server.app).post("/api/generate", json={"query": conv.user_query, "session_id": "s1"})
    assert res.status_code == 200, res.text
    return res.json()


def test_a_list_answer_always_names_every_retrieved_document(server_module, monkeypatch):
    items = _evidence(4)
    body = _ask(server_module, monkeypatch, _conv("list all the use cases on manufacturing industry.", ["c1"], items))
    md = body["response"]["user_facing"]["formatted_markdown"]
    assert "### Also in the knowledge base" in md
    for title in ("Use Case 2 Title", "Use Case 3 Title", "Use Case 4 Title"):    # not cited by the model
        assert f"- {title}" in md
    assert "- Use Case 1 Title" not in md                                          # already covered, not repeated
    assert [e["chunk_id"] for e in body["evidence_drawer"]] == ["c1"]              # drawer = cited only


def test_the_same_request_in_other_words_gets_the_same_guarantee(server_module, monkeypatch):
    items = _evidence(3)
    a = _ask(server_module, monkeypatch, _conv("give me the use cases on manufacturing industry", ["c1"], items))
    b = _ask(server_module, monkeypatch, _conv("list all the use cases on manufacturing industry.", ["c1"], items))
    tail = lambda body: body["response"]["user_facing"]["formatted_markdown"].split("### Also in the knowledge base")[-1]
    assert tail(a) == tail(b) and "Use Case 2 Title" in tail(a)


def test_no_appendix_for_questions_that_are_not_list_requests(server_module, monkeypatch):
    conv = _conv("how does Vertex AI help in manufacturing", ["c1"], _evidence(3))
    md = _ask(server_module, monkeypatch, conv)["response"]["user_facing"]["formatted_markdown"]
    assert "Also in the knowledge base" not in md


def test_badge_says_case_library_only_when_a_case_study_was_cited(server_module, monkeypatch):
    use_case_docs = _ask(server_module, monkeypatch, _conv("list all the use cases on manufacturing industry.", ["c1"], _evidence(2, "use-cases")))
    assert use_case_docs["status_badge"] == "Grounded Case Library"
    overview_docs = _ask(server_module, monkeypatch, _conv("list all the use cases on manufacturing industry.", ["c1"], _evidence(2, "technical-overview")))
    assert overview_docs["status_badge"] == "Capability overview"
