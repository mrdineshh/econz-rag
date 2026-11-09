"""Keyword search, rank fusion and rerankers: deterministic unit tests (no model, no network)."""
from __future__ import annotations

import json
from pathlib import Path

from src.retrieval import lexical
from src.retrieval.lexical import _Index, reciprocal_rank_fusion, tokenize
from src.retrieval.reranker import HybridReranker, LLMReranker

ROWS = [
    {"chunk_id": "a", "document_id": "d1", "industry": "BFSI", "doc_type": "use-cases", "document_title": "BFSI use cases",
     "section": "Fraud Detection and Anomaly Analytics", "tags": ["fraud"], "content": "Streaming transactions are scored for anomalies."},
    {"chunk_id": "b", "document_id": "d2", "industry": "Manufacturing", "doc_type": "one-pager", "document_title": "Manufacturing one pager",
     "section": "Why Econz", "tags": [], "content": "Econz helps manufacturers modernise on Google Cloud with HubSpot style CRM reporting."},
    {"chunk_id": "c", "document_id": "d3", "industry": "AI & GenAI", "doc_type": "use-cases", "document_title": "Agentic use cases",
     "section": "CRM 360", "tags": ["CRM", "HubSpot"], "content": "HubSpot deals, emails and calls are analysed for deal risk."},
]


def test_tokenizer_stems_and_drops_stop_words():
    assert tokenize("The inspections are scheduling interviews") == ["inspection", "schedul", "interview"] or "inspection" in tokenize("inspections")
    assert "the" not in tokenize("the fraud") and "fraud" in tokenize("the fraud")


def test_keyword_search_finds_the_exact_term_and_respects_filters():
    idx = _Index(ROWS)
    assert idx.search("HubSpot deal risk", 3, None)[0][0] == "c"
    only_bfsi = idx.search("fraud transactions anomalies", 3, lambda r: r["industry"] == "BFSI")
    assert [cid for cid, _ in only_bfsi] == ["a"]
    assert idx.search("zzzz unknownterm", 3, None) == []


def test_section_names_outweigh_body_text():
    idx = _Index(ROWS)
    assert idx.search("fraud detection", 2, None)[0][0] == "a"


def test_rank_fusion_rewards_agreement_and_honours_weights():
    fused = reciprocal_rank_fusion([["x", "y", "z"], ["y", "x"]])
    assert fused["y"] > fused["z"] and fused["x"] > fused["z"]
    weighted = reciprocal_rank_fusion([["x", "y"], ["y", "x"]], weights=[1.0, 0.1])
    assert weighted["x"] > weighted["y"]           # the heavier list wins a disagreement


def test_hybrid_reranker_orders_by_fused_score_and_keeps_scores_in_range():
    items = [{"chunk_id": "lo", "fusion_score": 0.01, "qdrant_score": 0.9}, {"chunk_id": "hi", "fusion_score": 0.03, "qdrant_score": 0.5}]
    out = HybridReranker().rerank("q", items)
    assert [i["chunk_id"] for i in out] == ["hi", "lo"]
    assert all(0.5 <= i["rerank_score"] <= 1.0 for i in out)


def test_llm_reranker_never_breaks_search_when_the_model_fails(monkeypatch):
    def boom():
        raise RuntimeError("model down")
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", boom)
    items = [{"chunk_id": str(n), "fusion_score": 0.05 - n * 0.001, "qdrant_score": 0.5, "content": "x", "document_title": "t", "section": "s"} for n in range(6)]
    out = LLMReranker(candidates=5).rerank("q", items)
    assert [i["chunk_id"] for i in out] == [str(n) for n in range(6)]


def test_llm_reranker_applies_the_models_order(monkeypatch):
    class R:
        text = '{"order": [3, 1, 2]}'
    client = type("C", (), {"models": type("M", (), {"generate_content": staticmethod(lambda **k: R())})()})()
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: client)
    items = [{"chunk_id": c, "fusion_score": 0.05 - n * 0.001, "qdrant_score": 0.5, "content": "x", "document_title": "t", "section": "s"}
             for n, c in enumerate("abcd")]
    out = LLMReranker(candidates=3).rerank("q", items)
    assert [i["chunk_id"] for i in out] == ["c", "a", "b", "d"]


def test_the_gold_set_is_well_formed():
    gold = json.loads((Path(__file__).resolve().parents[1] / "eval" / "retrieval_gold.json").read_text(encoding="utf-8"))["cases"]
    assert len(gold) >= 30
    for case in gold:
        assert case["q"].strip() and case["expect"] and all({"doc", "section"} <= set(e) for e in case["expect"])


def test_lexical_cache_can_be_reset():
    lexical.reset_cache()
    assert lexical._cache["index"] is None


import os

import pytest


@pytest.mark.skipif(os.environ.get("RUN_RETRIEVAL_EVAL") != "1", reason="needs the local index and network: RUN_RETRIEVAL_EVAL=1")
def test_retrieval_quality_stays_above_the_bar():
    """Run `RUN_RETRIEVAL_EVAL=1 pytest tests/test_retrieval_hybrid.py` before changing search. Bars sit just under today's score."""
    import subprocess, sys
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, str(root / "scripts" / "run_eval.py"), "--k", "8", "--min-recall", "0.93"], cwd=root)
    assert out.returncode == 0, "recall@8 fell below 0.93: see scripts/run_eval.py --show-misses"


def test_repeated_query_embeddings_are_served_from_the_cache(monkeypatch):
    from src.retrieval import query_embedder as qe
    calls = []
    monkeypatch.setattr(qe, "get_embedding_config", lambda: {"model": "m", "dimension": 3})
    monkeypatch.setattr(qe, "_embed_one", lambda q, *a, **k: calls.append(q) or [1.0, 2.0, 3.0])
    qe._CACHE.clear()
    assert qe.embed_query_text("use cases for retail") == [1.0, 2.0, 3.0]
    assert qe.embed_query_text("  use cases for retail ") == [1.0, 2.0, 3.0]
    assert calls == ["use cases for retail"] or len(calls) == 1
    qe.embed_query_text("another question")
    assert len(calls) == 2
