"""
Relevance selection: which retrieved chunks reach the answer.

The scorer is injected (a stand-in for the cross-encoder that says how relevant a passage is to a question, 0 to 1), so these tests check the
selection logic: thresholds from settings, protections, multi-part coverage, insufficient evidence, the fallback, and the recorded scores.
"""
import re
from types import SimpleNamespace

import pytest

from src.retrieval import relevance as rel
from src.retrieval import retrieval_pipeline as rp


def _item(cid, doc, title, text, rank_score=0.5, **extra):
    return {"chunk_id": cid, "document_id": doc, "document_title": title, "section": extra.pop("section", cid), "content": text,
            "industry": extra.pop("industry", "X"), "doc_type": "use-cases", "qdrant_score": rank_score, "fusion_score": rank_score / 10,
            "source_uri": f"uri/{doc}", "source_relative_path": f"{doc}.md", **extra}


class Judge:
    """A stand-in cross-encoder: relevance is given per (reference word, chunk id) in a table, so each test states what 'relevant' means."""
    name = "stand-in"

    def __init__(self, table):
        self.table = table
        self.calls = []

    def score(self, reference, items):
        self.calls.append(reference)
        return [max((v for k, v in self.table.items() if k[0] in reference.lower() and k[1] == it["chunk_id"]), default=0.0) for it in items]


def _select(items, judge, question="contract renewals", intent="", parts=(), entities=(), settings=None, max_keep=0):
    refs = {"question": question, "intent": intent, "parts": list(parts)}
    return rel.select_evidence(items, refs, settings or rel.Settings(), judge, entities, max_keep)


def _ids(selection):
    return [i["chunk_id"] for i in selection.items]


# ── relevant documents ───────────────────────────────────────────────────────────

def test_relevant_chunks_are_kept_and_unrelated_ones_dropped():
    items = [_item("a", "d1", "Procurement Review", "analyses contracts and renewals"),
             _item("b", "d2", "Fraud", "scores card transactions"),
             _item("c", "d1", "Procurement Review", "renewals are raised early")]
    judge = Judge({("renew", "a"): 0.9, ("renew", "c"): 0.7, ("renew", "b"): 0.05})
    result = _select(items, judge)
    assert _ids(result) == ["a", "c"]
    assert [d["chunk_id"] for d in result.dropped] == ["b"]


def test_the_most_relevant_chunk_comes_first_whatever_the_first_stage_order():
    items = [_item("weak", "d1", "T", "x", 0.9), _item("strong", "d2", "T", "y", 0.1)]
    result = _select(items, Judge({("renew", "weak"): 0.4, ("renew", "strong"): 0.95}))
    assert _ids(result)[0] == "strong"


# ── keyword-overlapping irrelevant documents ─────────────────────────────────────

def test_a_chunk_that_repeats_the_questions_words_but_is_about_something_else_is_dropped():
    items = [_item("real", "d1", "Contract renewal tracking", "renewals of agreements are tracked and raised early"),
             _item("noise", "d2", "Press release", "our contract renewals team won an award for renewals, contract and renewals")]
    result = _select(items, Judge({("renew", "real"): 0.9, ("renew", "noise"): 0.08}))
    assert _ids(result) == ["real"]
    assert result.dropped[0]["chunk_id"] == "noise" and result.dropped[0]["reason"] == "below the relevance threshold"
    # the lexical fallback WOULD have kept it: that is the failure this selection exists to prevent
    lexical = rel.LexicalScorer().score("contract renewals", items)
    assert lexical[1] >= lexical[0]


# ── semantically related documents (different terminology) ───────────────────────

def test_a_chunk_worded_differently_but_clearly_relevant_is_kept():
    items = [_item("syn", "d1", "Agreement lifecycle", "agreements that roll over automatically are flagged before they lapse")]
    assert _ids(_select(items, Judge({("renew", "syn"): 0.82}))) == ["syn"]


def test_a_high_ranked_supporting_chunk_is_not_dropped_for_its_wording():
    # below the main threshold, but the first-stage search ranked it among its best and the scorer sees some relevance
    items = [_item("main", "d1", "T", "a", 0.9), _item("support", "d2", "T", "b", 0.8), _item("far", "d3", "T", "c", 0.1)]
    settings = rel.Settings(min_score=0.5, relative_floor=0.9, min_keep=0, support_rank=2, support_min=0.15)
    result = _select(items, Judge({("renew", "main"): 0.95, ("renew", "support"): 0.2, ("renew", "far"): 0.2}), settings=settings)
    assert _ids(result) == ["main", "support"]
    assert next(i for i in result.items if i["chunk_id"] == "support")["score_detail"]["reason"].startswith("supporting")


def test_a_chunk_that_names_an_entity_in_the_question_is_kept():
    items = [_item("musubi", "d1", "Musubi", "Musubi keeps every customer record", 0.2), _item("other", "d2", "T", "something else", 0.9)]
    settings = rel.Settings(min_keep=0, support_rank=0)
    result = _select(items, Judge({("record", "musubi"): 0.1, ("record", "other"): 0.6}), question="customer records", entities=["Musubi"],
                      settings=settings)
    assert "musubi" in _ids(result)
    assert next(i for i in result.items if i["chunk_id"] == "musubi")["score_detail"]["entity_hit"] is True


def test_a_chunk_from_the_document_of_a_relevant_chunk_gets_context_credit_that_can_tip_it_over():
    items = [_item("lead", "d1", "T", "a"), _item("sibling", "d1", "T", "b"), _item("stranger", "d2", "T", "c")]
    # sibling and stranger score the same, just under the threshold; only the one beside a relevant chunk is lifted over it
    settings = rel.Settings(min_score=0.30, relative_floor=0.0, min_keep=0, support_rank=0, context_bonus=0.05)
    result = _select(items, Judge({("renew", "lead"): 0.9, ("renew", "sibling"): 0.27, ("renew", "stranger"): 0.27}), settings=settings)
    assert _ids(result) == ["lead", "sibling"]
    assert items[1]["score_detail"]["context"] is True and items[2]["score_detail"]["context"] is False


# ── multiple documents and multi-part questions ──────────────────────────────────

def test_every_part_of_a_multi_part_question_gets_its_best_chunk():
    items = [_item("crm1", "d1", "CRM", "a", 0.9), _item("crm2", "d1", "CRM", "b", 0.8), _item("crm3", "d1", "CRM", "c", 0.7),
             _item("sign", "d2", "Signatures", "electronic signatures for contracts", 0.2)]
    judge = Judge({("deal", "crm1"): 0.9, ("deal", "crm2"): 0.85, ("deal", "crm3"): 0.8, ("deal", "sign"): 0.05,
                   ("signature", "sign"): 0.7, ("signature", "crm1"): 0.1, ("question", "crm1"): 0.9, ("question", "crm2"): 0.8,
                   ("question", "crm3"): 0.7, ("question", "sign"): 0.1})
    result = _select(items, judge, question="question: track deals and collect signatures", parts=["track deals", "collect signatures"],
                     settings=rel.Settings(min_keep=0, support_rank=0), max_keep=3)
    assert "sign" in _ids(result)                                           # the second part is not crowded out by the first
    assert [p["covered"] for p in result.summary["parts"]] == [True, True]
    assert result.summary["uncovered_parts"] == []


def test_a_part_with_no_relevant_evidence_is_reported_not_papered_over():
    items = [_item("crm", "d1", "CRM", "deals", 0.9)]
    judge = Judge({("deal", "crm"): 0.9, ("blockchain", "crm"): 0.02, ("question", "crm"): 0.8})
    result = _select(items, judge, question="question: track deals and use blockchain", parts=["track deals", "use blockchain"])
    assert result.summary["uncovered_parts"] == ["use blockchain"]


def test_chunks_from_several_documents_all_survive_when_each_is_relevant():
    items = [_item("a", "d1", "T1", "x"), _item("b", "d2", "T2", "y"), _item("c", "d3", "T3", "z")]
    result = _select(items, Judge({("renew", "a"): 0.8, ("renew", "b"): 0.75, ("renew", "c"): 0.7}))
    assert {i["document_id"] for i in result.items} == {"d1", "d2", "d3"}


# ── insufficient evidence ────────────────────────────────────────────────────────

def test_when_nothing_is_relevant_the_package_says_so_and_returns_only_the_minimum():
    items = [_item(f"c{n}", f"d{n}", "T", "text", 0.9 - n * 0.1) for n in range(6)]
    result = _select(items, Judge({}), settings=rel.Settings(min_keep=2))
    assert result.summary["insufficient"] is True
    assert len(result.items) == 2                                           # not the top N: just enough to be judged
    assert all(i["score_detail"]["reason"].startswith("kept so the next step can judge it") for i in result.items)


def test_when_something_is_relevant_the_package_is_not_insufficient():
    items = [_item("a", "d1", "T", "x"), _item("b", "d2", "T", "y")]
    assert _select(items, Judge({("renew", "a"): 0.9})).summary["insufficient"] is False


def test_no_candidates_is_reported():
    result = _select([], Judge({}))
    assert result.items == [] and result.summary["insufficient"] is True


# ── thresholds come from settings, not from the code ─────────────────────────────

def test_the_thresholds_are_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("RELEVANCE_MIN_SCORE", "0.55")
    monkeypatch.setenv("RELEVANCE_MIN_KEEP", "0")
    monkeypatch.setenv("RELEVANCE_RELATIVE_FLOOR", "0.1")
    monkeypatch.setenv("RELEVANCE_SUPPORT_RANK", "0")
    settings = rel.Settings.from_config()
    assert (settings.min_score, settings.min_keep, settings.relative_floor) == (0.55, 0, 0.1)
    items = [_item("a", "d1", "T", "x"), _item("b", "d2", "T", "y")]
    result = _select(items, Judge({("renew", "a"): 0.6, ("renew", "b"): 0.5}), settings=settings)
    assert _ids(result) == ["a"]
    monkeypatch.setenv("RELEVANCE_MIN_SCORE", "0.45")
    assert _ids(_select([_item("a", "d1", "T", "x"), _item("b", "d2", "T", "y")], Judge({("renew", "a"): 0.6, ("renew", "b"): 0.5}),
                        settings=rel.Settings.from_config())) == ["a", "b"]


def test_the_limit_on_chunks_is_respected_and_the_best_are_kept():
    items = [_item(f"c{n}", f"d{n}", "T", "x") for n in range(5)]
    judge = Judge({("renew", f"c{n}"): 0.9 - n * 0.05 for n in range(5)})
    assert _ids(_select(items, judge, max_keep=2)) == ["c0", "c1"]


# ── the question AND the intent are what chunks are judged against ───────────────

def test_chunks_are_scored_against_the_original_question_and_the_understood_intent_not_search_rewrites():
    judge = Judge({})
    _select([_item("a", "d1", "T", "x")], judge, question="where do we keep who we sell to", intent="a CRM to keep customer and deal records")
    assert judge.calls == ["where do we keep who we sell to", "a CRM to keep customer and deal records"]


def test_the_two_references_are_combined_by_configured_weights():
    items = [_item("only_question", "d1", "T", "x"), _item("only_intent", "d2", "T", "y")]
    judge = Judge({("sell", "only_question"): 0.9, ("record", "only_intent"): 0.9})
    heavy_question = rel.Settings(w_question=0.9, w_intent=0.1, min_keep=0, support_rank=0, relative_floor=0.0, min_score=0.0)
    result = _select(items, judge, question="who we sell to", intent="customer records", settings=heavy_question)
    assert _ids(result)[0] == "only_question"


# ── fallback when the scorer is unavailable ──────────────────────────────────────

def test_a_failing_scorer_falls_back_to_keyword_overlap_and_says_so():
    class Broken:
        name = "vertex"

        def score(self, reference, items):
            raise TimeoutError("the ranking service did not answer")

    items = [_item("a", "d1", "Contract renewals", "contract renewals are tracked"), _item("b", "d2", "Fraud", "card payments")]
    result = _select(items, Broken(), question="contract renewals")
    assert result.summary["status"].startswith("fallback: vertex failed (TimeoutError")
    assert result.summary["scorer"] == "lexical"
    assert _ids(result)[0] == "a"


def test_the_fallback_does_not_apply_thresholds_calibrated_for_the_other_scorer():
    class Broken:
        name = "vertex"

        def score(self, reference, items):
            raise RuntimeError("down")

    items = [_item("a", "d1", "T", "renewals are raised early")]
    settings = rel.Settings(min_score=0.99, min_keep=0, support_rank=0)
    assert _ids(_select(items, Broken(), settings=settings)) == ["a"]


# ── scores and source metadata are kept ──────────────────────────────────────────

def test_scores_and_reasons_are_recorded_on_every_candidate_and_metadata_is_untouched():
    items = [_item("a", "d1", "Title", "renewals", 0.7, section="How it helps"), _item("b", "d2", "Other", "cards", 0.3)]
    result = _select(items, Judge({("renew", "a"): 0.9}), intent="contract renewals")
    kept = result.items[0]
    detail = kept["score_detail"]
    assert {"scorer", "vector", "fusion", "first_stage_rank", "question", "intent", "entity_hit", "relevance", "selected", "reason"} <= set(detail)
    assert detail["vector"] == 0.7 and detail["selected"] is True
    assert (kept["document_id"], kept["source_uri"], kept["source_relative_path"], kept["section"]) == ("d1", "uri/d1", "d1.md", "How it helps")
    assert items[1]["score_detail"]["selected"] is False                      # the dropped one is explained too
    assert result.summary["thresholds"]["min_score"] == rel.Settings().min_score
