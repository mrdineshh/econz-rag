"""
tests/test_reranker_upgrades.py

Measured on eval/retrieval_gold.json (39 cases): the LLM reranker read only 260 characters of each candidate and ranked the
correct chunk first less often (MRR 0.825); at 600 characters MRR is 0.918 with recall@8 at 1.000. A multi-query search was
reranked against its first query only; the cross-encoder fell back to a bare vector order and was not reachable by a setting.
"""
import pytest

from src.retrieval.reranker import (
    CrossEncoderReranker, HybridReranker, LLMReranker, PassThroughReranker, default_reranker, rerank_for_queries,
)


def _items(n=5, content="x"):
    return [{"chunk_id": chr(97 + i), "fusion_score": 0.05 - i * 0.001, "qdrant_score": 0.1 * (i + 1),
             "content": content, "document_title": "t", "section": "s"} for i in range(n)]


class _Client:
    def __init__(self, text='{"order": [3, 1, 2]}'):
        self.prompts = []
        outer = self

        class Models:
            def generate_content(self, **kw):
                outer.prompts.append(kw["contents"])
                return type("R", (), {"text": text})()
        self.models = Models()


def _use(monkeypatch, client):
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: client)


# ── the LLM reranker reads enough, and reads every query ─────────────────────

def test_the_llm_reranker_reads_the_configured_amount_of_each_candidate(monkeypatch):
    client = _Client()
    _use(monkeypatch, client)
    LLMReranker(candidates=4, snippet_chars=600).rerank("q", _items(4, content="a" * 2000))
    prompt = client.prompts[0]
    assert "a" * 600 in prompt and "a" * 601 not in prompt


def test_the_default_snippet_is_the_measured_one():
    from src.config import cfg
    assert cfg.RERANK_SNIPPET_CHARS == 600 and LLMReranker().snippet_chars == 600


def test_a_multi_query_search_shows_every_query_to_the_model(monkeypatch):
    client = _Client()
    _use(monkeypatch, client)
    LLMReranker(candidates=4).rerank_many(["fraud alerts", "transaction monitoring", "fraud alerts"], _items(4))
    prompt = client.prompts[0]
    assert "fraud alerts" in prompt and "transaction monitoring" in prompt and prompt.count("- fraud alerts") == 1   # duplicates dropped


def test_a_single_query_prompt_is_unchanged(monkeypatch):
    client = _Client()
    _use(monkeypatch, client)
    LLMReranker(candidates=4).rerank("fraud alerts", _items(4))
    assert client.prompts[0].startswith("Query: fraud alerts")


def test_without_a_blend_the_models_order_is_final_and_with_one_the_fusion_order_still_counts(monkeypatch):
    _use(monkeypatch, _Client('{"order": [3, 1, 2]}'))
    assert [i["chunk_id"] for i in LLMReranker(candidates=3).rerank("q", _items(4))] == ["c", "a", "b", "d"]
    _use(monkeypatch, _Client('{"order": [3, 1, 2]}'))
    # fusion positions a=1 b=2 c=3, model positions c=1 a=2 b=3, k=1: a .83, c .75, b .58
    assert [i["chunk_id"] for i in LLMReranker(candidates=3, blend_k=1).rerank("q", _items(4))] == ["a", "c", "b", "d"]


def test_a_model_failure_keeps_the_fusion_order_for_many_queries_too(monkeypatch):
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: (_ for _ in ()).throw(RuntimeError("down")))
    out = LLMReranker(candidates=3).rerank_many(["a", "b"], _items(4))
    assert [i["chunk_id"] for i in out] == ["a", "b", "c", "d"]


def test_a_clear_leader_needs_no_model_call_and_a_close_race_does(monkeypatch):
    client = _Client()
    _use(monkeypatch, client)
    clear = _items(4)
    clear[0]["fusion_score"] = 0.060                                     # 0.060 / 0.049 = 1.22x
    out = LLMReranker(candidates=4, skip_ratio=1.15).rerank("q", clear)
    assert client.prompts == [] and out[0]["chunk_id"] == "a"            # kept the fusion order, no call
    LLMReranker(candidates=4, skip_ratio=1.15).rerank("q", _items(4))    # 0.050 / 0.049 = 1.02x
    assert len(client.prompts) == 1
    LLMReranker(candidates=4).rerank("q", clear)                         # skip_ratio 0: always asks
    assert len(client.prompts) == 2


def test_the_skip_setting_has_the_measured_default_and_survives_bad_input(monkeypatch):
    from src.config import cfg
    assert cfg.RERANK_SKIP_RATIO == 1.15
    monkeypatch.setenv("RERANK_SKIP_RATIO", "nonsense")
    assert cfg.RERANK_SKIP_RATIO == 0.0


# ── the cross-encoder ────────────────────────────────────────────────────────

class _FakeModel:
    def __init__(self, score):
        self.score, self.pairs = score, []

    def predict(self, pairs, **kw):
        self.pairs = list(pairs)
        return [self.score(q, c) for q, c in pairs]


def _cross(monkeypatch, model, **kw):
    reranker = CrossEncoderReranker(**kw)
    monkeypatch.setattr(reranker, "_get_model", lambda: model)
    return reranker


def test_the_cross_encoder_scores_each_chunk_against_every_query_and_keeps_the_best(monkeypatch):
    items = [{"chunk_id": "a", "content": "about fraud", "qdrant_score": 0.9}, {"chunk_id": "b", "content": "about onboarding", "qdrant_score": 0.8}]
    model = _FakeModel(lambda q, c: 1.0 if (q == "onboarding" and "onboarding" in c) else 0.1)
    out = _cross(monkeypatch, model).rerank_many(["fraud", "onboarding"], items)
    assert [i["chunk_id"] for i in out] == ["b", "a"]                   # b matches the SECOND query: it is not lost
    assert len(model.pairs) == 4                                        # 2 chunks x 2 queries


def test_the_cross_encoder_scores_only_the_best_candidates_and_keeps_the_rest_after_them(monkeypatch):
    model = _FakeModel(lambda q, c: 1.0 - 0.1 * (ord(c) - 97))          # the chunk's content is its letter: a scores highest
    items = [{**i, "content": i["chunk_id"]} for i in _items(5)]
    out = _cross(monkeypatch, model, inner=HybridReranker(), candidates=2).rerank("q", items)
    assert len(model.pairs) == 2                                        # cost is bounded by the candidate count
    assert [i["chunk_id"] for i in out][:2] == ["a", "b"] and [i["chunk_id"] for i in out][2:] == ["c", "d", "e"]
    assert all(out[1]["rerank_score"] > i["rerank_score"] for i in out[2:])          # unscored chunks never outrank scored ones


def test_when_the_cross_encoder_cannot_load_the_fusion_order_is_kept_not_a_bare_vector_order(monkeypatch):
    items = _items(4)                                                    # qdrant_score rises a->d, fusion_score falls a->d
    out = _cross(monkeypatch, None, inner=HybridReranker()).rerank("q", [dict(i) for i in items])
    assert [i["chunk_id"] for i in out] == ["a", "b", "c", "d"]          # fusion order
    plain = PassThroughReranker().rerank("q", [dict(i) for i in items])
    assert [i["chunk_id"] for i in plain] == ["d", "c", "b", "a"]        # the old fallback would have reversed it


def test_a_cross_encoder_error_mid_scoring_falls_back_too(monkeypatch):
    class Broken:
        def predict(self, *a, **k):
            raise RuntimeError("out of memory")
    out = _cross(monkeypatch, Broken(), inner=HybridReranker()).rerank("q", _items(3))
    assert [i["chunk_id"] for i in out] == ["a", "b", "c"]


# ── Google's Ranking API ─────────────────────────────────────────────────────

class _FakeRankClient:
    """Stands in for discoveryengine RankServiceClient: scores each record by how many query words its content holds."""
    def __init__(self, fail=None, drop=0):
        self.requests, self.fail, self.drop = [], fail, drop

    def ranking_config_path(self, project, location, ranking_config):
        return f"projects/{project}/locations/{location}/rankingConfigs/{ranking_config}"

    def rank(self, request, timeout=None):
        if self.fail:
            raise self.fail
        self.requests.append((request, timeout))
        words = set(request.query.lower().split())
        recs = [type("R", (), {"id": r.id, "score": len(words & set(r.content.lower().split())) / max(1, len(words))})()
                for r in request.records]
        return type("Resp", (), {"records": recs[: len(recs) - self.drop]})()


def _vertex(client, **kw):
    pytest.importorskip("google.cloud.discoveryengine_v1")
    from src.retrieval.reranker import VertexReranker
    return VertexReranker(inner=HybridReranker(), client=client, **kw)


def _docs():
    return [{"chunk_id": c, "fusion_score": 0.05 - n * 0.001, "qdrant_score": 0.5, "document_title": f"doc {c}", "section": "s", "content": text}
            for n, (c, text) in enumerate([("a", "onboarding of new customers"), ("b", "fraud alert investigation agent"),
                                           ("c", "skills of employees"), ("d", "fraud alert tools"), ("e", "other")])]


def test_the_ranking_api_reorders_by_its_scores_and_keeps_scores_in_the_range_the_pipeline_expects():
    client = _FakeRankClient()
    out = _vertex(client, candidates=4).rerank("fraud alert investigation", _docs())
    assert [i["chunk_id"] for i in out][:2] == ["b", "d"]                        # the chunks that answer the query come first
    scored, tail = out[:4], out[4:]
    assert all(0.55 <= i["rerank_score"] <= 1.0 for i in scored)                  # never reads as weak evidence
    assert all(0.5 <= i["rerank_score"] < 0.55 for i in tail) and tail[0]["chunk_id"] == "e"     # beyond the candidates: after them
    request, timeout = client.requests[0]
    assert request.model == "semantic-ranker-fast@latest" and len(request.records) == 4 and timeout == 5.0
    assert request.ranking_config.endswith("/locations/global/rankingConfigs/default_ranking_config")


def test_the_ranking_api_reads_the_configured_amount_of_each_chunk():
    client = _FakeRankClient()
    docs = [dict(d, content="word " * 1000) for d in _docs()]
    _vertex(client, candidates=3, snippet_chars=1500).rerank("q", docs)
    assert all(len(r.content) <= 1500 for r in client.requests[0][0].records)


def test_every_failure_of_the_ranking_api_keeps_the_fusion_order():
    for client in (_FakeRankClient(fail=RuntimeError("403 permission denied")), _FakeRankClient(fail=TimeoutError("slow")),
                   _FakeRankClient(drop=1)):                                      # a reply that scored too few records
        out = _vertex(client, candidates=4).rerank("fraud", _docs())
        assert [i["chunk_id"] for i in out] == ["a", "b", "c", "d", "e"]
    unavailable = _vertex(None)
    unavailable._init_failed = True                                               # the client library or credentials are missing
    assert [i["chunk_id"] for i in unavailable.rerank("fraud", _docs())] == ["a", "b", "c", "d", "e"]


def test_a_search_with_several_queries_keeps_each_chunks_best_score():
    client = _FakeRankClient()
    out = _vertex(client, candidates=4).rerank_many(["fraud alert investigation", "skills of employees"], _docs())
    assert len(client.requests) == 2                                              # one call per distinct query
    assert {i["chunk_id"] for i in out[:3]} == {"b", "c", "d"}                    # c is found by the second query and is not lost


def test_too_few_candidates_or_no_items_need_no_call():
    client = _FakeRankClient()
    assert _vertex(client).rerank("q", []) == []
    assert [i["chunk_id"] for i in _vertex(client).rerank("q", _docs()[:1])] == ["a"]
    assert client.requests == []


def test_the_vertex_setting_and_its_measured_defaults(monkeypatch):
    pytest.importorskip("google.cloud.discoveryengine_v1")
    from src.config import cfg
    from src.retrieval.reranker import VertexReranker
    assert (cfg.RERANK_VERTEX_MODEL, cfg.RERANK_VERTEX_CANDIDATES, cfg.RERANK_VERTEX_CHARS) == ("semantic-ranker-fast@latest", 8, 1500)
    monkeypatch.setenv("RERANKER", "vertex")
    monkeypatch.setenv("HYBRID_SEARCH", "true")
    reranker = default_reranker()
    assert isinstance(reranker, VertexReranker) and isinstance(reranker.inner, HybridReranker) and reranker.candidates == 8
    assert default_reranker() is reranker                                         # shared: the connection is opened once
    monkeypatch.setenv("RERANK_VERTEX_TIMEOUT_S", "nonsense")
    assert cfg.RERANK_VERTEX_TIMEOUT_S == 5.0


# ── choosing and calling them ────────────────────────────────────────────────

def test_the_reranker_setting_picks_the_implementation(monkeypatch):
    monkeypatch.setenv("HYBRID_SEARCH", "true")
    monkeypatch.setenv("RERANKER", "none")
    assert isinstance(default_reranker(), HybridReranker)
    monkeypatch.setenv("RERANKER", "llm")
    monkeypatch.setenv("RERANK_BLEND_K", "7")
    llm = default_reranker()
    assert isinstance(llm, LLMReranker) and llm.blend_k == 7 and llm.snippet_chars == 600
    monkeypatch.setenv("RERANKER", "cross")
    cross = default_reranker()
    assert isinstance(cross, CrossEncoderReranker) and isinstance(cross.inner, HybridReranker) and cross.candidates == 12


def test_a_reranker_that_only_has_rerank_still_works_for_many_queries():
    class Old:
        def rerank(self, query, items, top_n=None):
            return [{"query_seen": query}]
    assert rerank_for_queries(Old(), ["first", "second"], [{"chunk_id": "a"}]) == [{"query_seen": "first"}]


def test_the_default_for_many_queries_judges_by_the_first():
    items = _items(3)
    assert [i["chunk_id"] for i in rerank_for_queries(HybridReranker(), ["q1", "q2"], items)] == ["a", "b", "c"]
