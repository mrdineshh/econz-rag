"""
tests/test_speed_and_style.py

Behaviour added to make answers (a) quicker and (b) written rather than copied:

  speed  - obvious knowledge questions are routed by rules (no model call)
         - a validated deliverable is not followed by a second full answer generation
         - one shared Qdrant client (no 240 ms re-open, no "already accessed" failure)
         - pooled database connections
         - one batched embedding request instead of one per sub-query
         - no reranker/torch pre-warm at start-up
  style  - copy detection + a single rewrite attempt
Deterministic: no live model, database or network.
"""
from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.conversation import query_understanding_agent as qua
from src.conversation.conversation_store import InMemoryConversationStore
from src.conversation.query_understanding_agent import QueryCategory, understand_query
from src.generation import copy_guard
from src.generation import grounded_generation_pipeline as gp
from src.generation.content_agent.models import DeliverableContent, DeliverableType
from src.generation.response_models import GeminiClaimOutput, GeminiResponseDraft, GeminiSectionOutput, EvidenceLevel
from src.retrieval.retrieval_pipeline import EvidenceItem, EvidencePackage

SOURCE = (
    "Computer vision models trained on labelled defect imagery inspect every unit on the production line "
    "and flag surface defects before they reach packaging, which reduces rework and scrap."
)


def _item(i=1, content=SOURCE, doc_type="use-cases"):
    return EvidenceItem(
        chunk_id=f"c{i}", document_id=f"d{i}", content=content, industry="Manufacturing", doc_type=doc_type,
        chunk_type="body", document_title=f"Doc {i}", section="Overview", section_heading_original="Overview",
        source_uri="", source_relative_path="", content_hash="", chunk_content_hash="", qdrant_score=0.9,
        rerank_score=None, retrieval_score=0.9, retrieval_rank=i,
    )


def _package(items):
    return EvidencePackage(
        query="q", filters=None, top_k=len(items), top_n=len(items), items=items, candidate_count=len(items),
        deduplicated_count=len(items), hydrated_count=len(items), mismatched_chunk_ids=[], final_count=len(items),
        retrieval_latency_ms=0, reranking_latency_ms=0, total_latency_ms=0, source_chunk_ids=[i.chunk_id for i in items],
    )


# ═══ Style: copy detection ═══════════════════════════════════════════════════

def test_verbatim_runs_are_detected_regardless_of_case_and_punctuation():
    copied = "COMPUTER VISION models, trained on labelled defect imagery: inspect every unit on the production line!"
    assert copy_guard.find_copied_claims([copied], [SOURCE], min_run=8) == [copied]


def test_a_genuine_rewrite_is_not_flagged():
    rewrite = ("Cameras on the line check each product against learned examples of faults, so problems are "
               "caught early and fewer items need to be reworked or thrown away.")
    assert copy_guard.find_copied_claims([rewrite], [SOURCE], min_run=8) == []


def test_short_claims_and_short_overlaps_are_ignored():
    assert copy_guard.find_copied_claims(["Computer vision models inspect every unit"], [SOURCE], min_run=8) == []
    # product names / short phrases shared with the source are fine
    mixed = "Vertex AI custom vision models, trained on labelled defect imagery, support the plant's quality team daily."
    assert copy_guard.find_copied_claims([mixed], [SOURCE], min_run=8) == []


def test_copy_ratio_counts_claims():
    claims = [SOURCE, "A fresh sentence that explains the same idea in completely different words today."]
    assert copy_guard.copy_ratio(claims, [SOURCE], min_run=8) == 0.5
    assert copy_guard.copy_ratio([], [SOURCE]) == 0.0
    assert copy_guard.copy_ratio([SOURCE], []) == 0.0


def test_longest_run_reports_the_copied_stretch():
    index = copy_guard.build_source_index([SOURCE], 6)
    claim = "In short, " + " ".join(SOURCE.split()[:12]) + " and that is all."
    assert copy_guard.longest_copied_run(claim, index, 6) >= 12


def _draft(*claims, label="Inspection"):
    return GeminiResponseDraft(
        intent="FACTUAL_LOOKUP",
        sections=[GeminiSectionOutput(label=label, claims=[
            GeminiClaimOutput(text=c, level=EvidenceLevel.FACT, chunk_ids=["c1"]) for c in claims
        ])],
    )


REWRITTEN = ("Cameras on the line compare every product with examples of known faults, so defects are caught "
             "before packaging and less material is reworked or scrapped.")


@pytest.fixture()
def gen_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("COPY_RETRY_RATIO", raising=False)
    monkeypatch.delenv("COPY_MIN_RUN", raising=False)


def _run(drafts, monkeypatch):
    calls = []

    def fake_call(system_prompt, user_prompt, model_name, max_retries=1, response_schema=None):
        calls.append(system_prompt)
        return drafts[min(len(calls) - 1, len(drafts) - 1)], 10.0

    monkeypatch.setattr(gp, "_call_gemini", fake_call)
    resp = gp.generate_grounded_response("what is quality inspection", _package([_item()]))
    return resp, calls


def test_a_copied_answer_gets_exactly_one_rewrite_and_the_rewrite_is_used(gen_env, monkeypatch):
    resp, calls = _run([_draft(SOURCE), _draft(REWRITTEN)], monkeypatch)
    assert len(calls) == 2
    assert "REWRITE REQUIRED" in calls[1] and "REWRITE REQUIRED" not in calls[0]
    assert resp.sections[0].claims[0].text == REWRITTEN


def test_an_original_answer_costs_no_extra_call(gen_env, monkeypatch):
    resp, calls = _run([_draft(REWRITTEN)], monkeypatch)
    assert len(calls) == 1 and resp.sections[0].claims[0].text == REWRITTEN


def test_a_rewrite_that_is_no_better_is_discarded_and_there_is_no_third_attempt(gen_env, monkeypatch):
    resp, calls = _run([_draft(SOURCE), _draft(SOURCE + " Extra words follow here.")], monkeypatch)
    assert len(calls) == 2                                         # one rewrite, never a loop
    assert resp.sections[0].claims[0].text == SOURCE               # the better (original) one is kept


def test_a_failing_rewrite_keeps_the_first_answer(gen_env, monkeypatch):
    drafts = iter([(_draft(SOURCE), 5.0)])

    def fake_call(system_prompt, user_prompt, model_name, max_retries=1, response_schema=None):
        try:
            return next(drafts)
        except StopIteration:
            raise RuntimeError("model overloaded")

    monkeypatch.setattr(gp, "_call_gemini", fake_call)
    resp = gp.generate_grounded_response("what is quality inspection", _package([_item()]))
    assert resp.error == "" or resp.error is None
    assert resp.sections[0].claims[0].text == SOURCE


def test_the_style_rules_ask_for_synthesis_not_transcription(legacy_style):
    from src.generation.prompt_builder_v2 import build_prompt
    from src.generation.intent_classifier import IntentType

    system, _, _ = build_prompt("what is quality inspection", _package([_item()]), IntentType.FACTUAL_LOOKUP)
    assert "WRITE, DON'T COPY" in system
    assert "FIRST claim must answer it directly" in system
    assert "own words" in system.lower()


# ═══ Speed: routing without a model call ═════════════════════════════════════

@pytest.fixture()
def no_llm(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("the language model should not be needed for this query")
    monkeypatch.setattr(qua, "_call_adk_agent", _boom)


SELF_CONTAINED = [
    "what is predictive maintenance in manufacturing",
    "how does Vertex AI help in healthcare",
    "give me the use cases on manufacturing industry",
    "what fraud detection capabilities exist for banking",
    "compare retail and healthcare use cases",
    "list all the use cases on manufacturing industry.",
    "how can IT services companies use generative AI",       # the acronym "IT" is not a pronoun
]


@pytest.mark.parametrize("query", SELF_CONTAINED)
@pytest.mark.offline_profile_only        # asserts the rule path needs no model; in production every message is read by the model first
def test_self_contained_knowledge_questions_need_no_model_call(no_llm, query):
    result = understand_query(query, [], "")
    assert result.category == QueryCategory.RAG_QUERY
    assert result.source == "fast_path_rag"
    assert result.confidence < 0.8      # must not override the rewriter's standalone query


FOLLOW_UPS = [
    "tell me more about that",
    "how could that apply to healthcare",
    "and for banking?",
    "what about retail use cases",
    "how does it work",
    "explain the previous one in more detail",
    "ok",
]


@pytest.mark.parametrize("query", FOLLOW_UPS)
@pytest.mark.offline_profile_only
def test_follow_ups_still_go_to_the_model_which_resolves_what_they_refer_to(monkeypatch, query):
    seen = []
    monkeypatch.setattr(qua, "_call_adk_agent", lambda *a, **k: seen.append(a) or qua.QueryUnderstandingResult(
        category=QueryCategory.RAG_QUERY, standalone_query="resolved", deliverable_type="", deliverable_types=[],
        chat_response="", active_industries=[], resolved_reference="", confidence=0.9, source="adk_agent", rationale=""))
    result = understand_query(query, [{"user_query": "x", "standalone_query": "y"}], "prior topic")
    if query == "ok":
        assert result.category == QueryCategory.CHAT           # small talk is still rule-based
    else:
        assert seen, f"{query!r} should have been resolved by the model"


def test_understanding_reuses_the_shared_gemini_client(monkeypatch):
    calls = []
    fake_resp = SimpleNamespace(text=json.dumps({"category": "RAG_QUERY", "standalone_query": "s", "confidence": 0.9}))
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: calls.append(kw) or fake_resp))
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: client)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    result = qua._call_adk_agent("tell me more about that", "tell me more about that", [], "topic")
    assert calls and result.category == QueryCategory.RAG_QUERY


# ═══ Speed: no second answer generation after a validated deliverable ════════

def _run_turn(query, deliverable_status, monkeypatch):
    from src.conversation import conversational_pipeline as cp

    pkg = _package([_item(1), _item(2)])
    gen_calls = []
    agent_calls = []

    def fake_agent(**kw):
        agent_calls.append(kw["deliverable_type"])
        return DeliverableContent(type=kw["deliverable_type"], format="json",
                                  content={"opening": "x"} if deliverable_status == "PASS" else {},
                                  validation_status=deliverable_status,
                                  validation_issues=[] if deliverable_status == "PASS" else ["bad"])

    def fake_generate(**kw):
        gen_calls.append(kw)
        return gp._out_of_scope_response(kw["query"], "m", reason="fake summary")

    from src.generation.content_agent.template_resolver import ResolvedTemplate
    with patch.object(cp, "retrieve_evidence", lambda **kw: pkg), \
         patch.object(cp, "retrieve_evidence_multi_query", lambda **kw: pkg), \
         patch.object(cp, "generate_grounded_response", fake_generate), \
         patch("src.generation.content_agent.agent.run_content_agent", fake_agent), \
         patch("src.generation.content_agent.template_resolver.TemplateResolver.resolve",
               lambda dtype, industry="": ResolvedTemplate(is_available=False)):
        resp = cp.process_conversation_turn(query, "conv-x", store=InMemoryConversationStore())
    return resp, gen_calls, agent_calls


@pytest.mark.offline_profile_only
def test_a_validated_deliverable_skips_the_second_full_generation(no_llm, monkeypatch):
    resp, gen_calls, agent_calls = _run_turn("Prepare a sales pitch for manufacturing quality inspection", "PASS", monkeypatch)
    assert agent_calls, "the deliverable agent should have run"
    assert gen_calls == []                                           # no extra answer generation
    assert resp.deliverables and resp.deliverables[0].validation_status == "PASS"
    g = resp.grounded_response
    assert g.is_grounded and not g.out_of_scope and not g.error
    assert g.chunk_ids_used == ["c1", "c2"]                          # provenance: what it was built from
    assert "pitch" in g.sections[0].claims[0].text.lower()


@pytest.mark.offline_profile_only
def test_a_failed_deliverable_still_gets_a_real_answer(no_llm, monkeypatch):
    resp, gen_calls, _ = _run_turn("Prepare a sales pitch for manufacturing quality inspection", "FAIL", monkeypatch)
    assert len(gen_calls) == 1                                       # fall back to the normal answer
    assert resp.deliverables[0].validation_status == "FAIL"


# ═══ Speed: batched embeddings ═══════════════════════════════════════════════

class _FakeEmbedClient:
    def __init__(self, dim=4, drop=0):
        self.calls, self.dim, self.drop = [], dim, drop
        self.models = SimpleNamespace(embed_content=self._embed)

    def _embed(self, model, contents, config):
        self.calls.append(list(contents))
        vecs = [SimpleNamespace(values=[float(i + 1)] * self.dim) for i, _ in enumerate(contents)]
        return SimpleNamespace(embeddings=vecs[: len(vecs) - self.drop])


def test_several_queries_are_embedded_in_one_request_in_order():
    from src.retrieval.query_embedder import embed_query_texts

    client = _FakeEmbedClient()
    vectors = embed_query_texts(["alpha", "beta", "gamma"], dimension=4, client=client)
    assert client.calls == [["alpha", "beta", "gamma"]]               # ONE request
    assert [v[0] for v in vectors] == [1.0, 2.0, 3.0]                 # order preserved


def test_batched_embedding_edge_cases():
    from src.retrieval.query_embedder import embed_query_texts

    assert embed_query_texts(["", "  "], client=_FakeEmbedClient()) == []
    single = _FakeEmbedClient()
    assert len(embed_query_texts(["only"], dimension=4, client=single)) == 1 and len(single.calls) == 1
    with pytest.raises(RuntimeError):                                  # server returned too few vectors
        embed_query_texts(["a", "b"], dimension=4, client=_FakeEmbedClient(drop=1), max_retries=1)


def test_multi_query_retrieval_embeds_once_not_once_per_query(monkeypatch):
    from src.retrieval import retrieval_pipeline as rp

    embed_calls = []
    monkeypatch.setattr(rp, "embed_query_texts", lambda qs: embed_calls.append(list(qs)) or [[0.1] * 4 for _ in qs])
    monkeypatch.setattr(rp, "embed_query_text", lambda q: (_ for _ in ()).throw(AssertionError("per-query embedding used")))
    monkeypatch.setattr(rp, "search_qdrant", lambda **kw: [])
    pkg = rp.retrieve_evidence_multi_query(
        ["q one", "q two", "q three"], conn=object(), qdrant_client=object(), retrieval_mode="SEMANTIC",
    )
    assert embed_calls == [["q one", "q two", "q three"]] and pkg.final_count == 0


# ═══ Speed: one shared Qdrant client ═════════════════════════════════════════

@pytest.fixture()
def qdrant_env(monkeypatch, tmp_path):
    from src.ingestion import qdrant_indexer as qi

    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.setenv("QDRANT_STORAGE_PATH", str(tmp_path / "qdrant"))
    qi.release_shared_qdrant_clients()
    yield qi
    qi.release_shared_qdrant_clients()


def test_every_caller_gets_the_same_client_even_from_many_threads(qdrant_env):
    qi = qdrant_env
    seen, errors = [], []

    def grab():
        try:
            seen.append(qi.get_shared_qdrant_client())
        except Exception as e:  # noqa
            errors.append(repr(e))

    threads = [threading.Thread(target=grab) for _ in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and len({id(c) for c in seen}) == 1             # one instance, no lock errors


def test_closing_the_shared_client_in_request_code_is_harmless(qdrant_env):
    qi = qdrant_env
    client = qi.get_shared_qdrant_client()
    client.close()                                                     # what old per-request code did
    assert qi.get_shared_qdrant_client() is client
    assert client.get_collections().collections == []                  # still usable


def test_legacy_retrievers_share_the_same_handle(qdrant_env, monkeypatch):
    from src.retrieval import searcher
    from src.ingestion import store

    monkeypatch.setattr(searcher, "QDRANT_PATH", str(qdrant_env.DEFAULT_QDRANT_STORAGE))
    shared = qdrant_env.get_shared_qdrant_client()
    assert searcher._get_client() is shared and store.get_qdrant_client() is shared


def test_release_really_closes_so_the_folder_can_be_reopened(qdrant_env):
    from qdrant_client import QdrantClient
    import os

    qi = qdrant_env
    qi.get_shared_qdrant_client()
    qi.release_shared_qdrant_clients()
    private = QdrantClient(path=os.environ["QDRANT_STORAGE_PATH"])      # would raise if still locked
    private.close()


# ═══ Speed: pooled database connections ══════════════════════════════════════

class _FakeRaw:
    opened = 0

    def __init__(self, ping_fails=False, rollback_fails=False):
        _FakeRaw.opened += 1
        self.id = _FakeRaw.opened
        self.closed = False
        self.rollbacks = 0
        self.ping_fails, self.rollback_fails = ping_fails, rollback_fails
        self.pings = 0

    def cursor(self):
        raw = self

        class C:
            def execute(self, sql):
                if sql.strip().upper() == "SELECT 1":
                    raw.pings += 1
                    if raw.ping_fails:
                        raise ConnectionError("server closed the connection")

            def fetchall(self):
                return [(1,)]

            def close(self):
                pass

        return C()

    def rollback(self):
        if self.rollback_fails:
            raise ConnectionError("dead")
        self.rollbacks += 1

    def commit(self):
        pass

    def close(self):
        self.closed = True


@pytest.fixture()
def pg(monkeypatch):
    import src.utils.db as db

    db.pool_clear()
    _FakeRaw.opened = 0
    made = []

    class Connector:
        def connect(self, *a, **k):
            raw = _FakeRaw(**pg.next_kwargs)
            made.append(raw)
            return raw

    pg.next_kwargs = {}
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("CLOUD_SQL_CONNECTION_NAME", "p:r:i")
    monkeypatch.setenv("DB_USER", "u")
    monkeypatch.setenv("DB_PASS", "p")
    monkeypatch.setattr(db, "_get_connector", lambda cls: Connector())
    monkeypatch.setattr(db, "POOL_MAX_IDLE", 5)
    monkeypatch.setattr(db, "POOL_MAX_AGE_S", 240.0)
    monkeypatch.setattr(db, "POOL_PING_AFTER_S", 20.0)
    yield db, made
    db.pool_clear()


def test_a_connection_is_reused_instead_of_reopened(pg):
    db, made = pg
    for _ in range(5):
        conn = db._get_postgres_connection()
        conn.close()
    assert len(made) == 1                                             # opened once, reused five times


def test_closing_twice_does_not_pool_the_same_connection_twice(pg):
    db, made = pg
    conn = db._get_postgres_connection()
    conn.close()
    conn.close()
    assert len(db._pool) == 1


def test_uncommitted_work_is_rolled_back_before_reuse(pg):
    db, made = pg
    conn = db._get_postgres_connection()
    conn.close()
    assert made[0].rollbacks == 1


def test_an_old_connection_is_retired_not_reused(pg, monkeypatch):
    db, made = pg
    db._get_postgres_connection().close()
    monkeypatch.setattr(db, "POOL_MAX_AGE_S", -1.0)
    db._get_postgres_connection().close()
    assert len(made) == 2 and made[0].closed


def test_a_dead_idle_connection_is_detected_and_replaced(pg, monkeypatch):
    db, made = pg
    pg_next = db._get_postgres_connection()
    made[0].ping_fails = True
    pg_next.close()
    monkeypatch.setattr(db, "POOL_PING_AFTER_S", -1.0)                # force a health check on borrow
    fresh = db._get_postgres_connection()
    assert len(made) == 2 and made[0].closed and not made[1].closed
    fresh.close()


def test_a_connection_that_cannot_roll_back_is_never_returned_to_the_pool(pg):
    db, made = pg
    conn = db._get_postgres_connection()
    made[0].rollback_fails = True
    conn.close()
    assert db._pool == [] and made[0].closed


def test_the_pool_never_holds_more_idle_connections_than_allowed(pg, monkeypatch):
    db, made = pg
    monkeypatch.setattr(db, "POOL_MAX_IDLE", 2)
    conns = [db._get_postgres_connection() for _ in range(5)]
    for c in conns:
        c.close()
    assert len(db._pool) == 2 and sum(r.closed for r in made) == 3


def test_pool_clear_closes_everything(pg):
    db, made = pg
    db._get_postgres_connection().close()
    db.pool_clear()
    assert db._pool == [] and made[0].closed


def test_sqlite_is_not_pooled(monkeypatch, tmp_path):
    import src.utils.db as db

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'x.db'}")
    c = db.get_db_connection()
    c.close()
    assert db._pool == [] or all(not isinstance(item[0], type(c)) for item in db._pool)


# ═══ Speed: start-up ═════════════════════════════════════════════════════════

def test_startup_no_longer_loads_the_reranker(monkeypatch):
    import api.server as srv

    def boom(*a, **k):
        raise AssertionError("the reranker must not be loaded at start-up")

    monkeypatch.setattr("src.retrieval.reranker._get_model", boom)
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: None)
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    srv.startup_prewarm()


@pytest.fixture(autouse=True)
def _no_claim_labelling(monkeypatch):
    """These tests count model calls and compare claim text; the layout labeller is covered elsewhere."""
    monkeypatch.setattr("src.generation.claim_labels.label_unlabelled_claims", lambda sections: False)
