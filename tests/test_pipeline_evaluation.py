"""
The end-to-end evaluation set (eval/pipeline_gold.json) and its scorer (scripts/evaluate_pipeline.py): the set covers every kind of case it claims to, and the
scorer measures what it says (with a stand-in for the judge model, so the arithmetic is tested, not the model).
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
KINDS = {"paraphrased", "broad", "follow_up", "multi_doc", "partial", "technical", "ambiguous", "unsupported"}


def load_script():
    spec = importlib.util.spec_from_file_location("evaluate_pipeline", ROOT / "scripts" / "evaluate_pipeline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = json.loads((ROOT / "eval" / "pipeline_gold.json").read_text(encoding="utf-8"))["cases"]


# ── the set ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_set_covers_every_kind_of_request_it_names():
    assert {c["kind"] for c in CASES} == KINDS
    for kind in KINDS:
        assert sum(1 for c in CASES if c["kind"] == kind) >= 6, kind


def test_ids_are_unique_and_every_case_has_what_the_scorer_reads():
    assert len({c["id"] for c in CASES}) == len(CASES)
    for c in CASES:
        assert c["turns"] and all(isinstance(t, str) and len(t.split()) >= 2 for t in c["turns"])
        assert c["behaviour"] in ("answer", "clarify", "partial", "decline")
        assert isinstance(c["expect"], list) and isinstance(c["key_points"], list) and isinstance(c["terms"], list)


def test_a_follow_up_has_two_turns_and_the_others_one():
    for c in CASES:
        assert len(c["turns"]) == (2 if c["kind"] == "follow_up" else 1), c["id"]


def test_cases_that_must_decline_or_admit_a_gap_say_what_must_not_be_stated():
    for c in CASES:
        if c["kind"] in ("partial", "unsupported"):
            assert c["must_not_state"], c["id"]


def test_the_cases_that_expect_an_answer_name_the_chunks_and_the_points_it_makes():
    for c in CASES:
        if c["kind"] in ("paraphrased", "broad", "follow_up", "multi_doc", "technical"):
            assert c["expect"] and c["key_points"], c["id"]
            assert all(w["doc"] for w in c["expect"])
        if c["kind"] == "multi_doc":
            assert len({w["doc"] for w in c["expect"]}) >= 2
        if c["kind"] == "technical":
            assert len(c["terms"]) >= 2


def test_a_paraphrase_shares_few_words_with_the_question_it_rewords():
    import re
    for c in CASES:
        if c["kind"] == "paraphrased":
            original = c["note"].replace("original:", "").strip()
            a, b = set(re.findall(r"[a-z0-9]+", c["turns"][0].lower())), set(re.findall(r"[a-z0-9]+", original.lower()))
            assert len(a & b) / len(a) <= 0.6, c["id"]


# ── the scorer ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def ev(cid, doc, section, content="text"):
    return {"chunk_id": cid, "doc": doc, "section": section, "content": content}


def test_retrieval_scores_count_found_chunks_rank_and_precision():
    s = load_script()
    final = {"evidence": [ev("a", "d1", "Overview"), ev("b", "d2", "Use Case 4: Billing"), ev("c", "d2", "Other")]}
    r = s.retrieval_scores(final, [{"doc": "d2", "section": "use case 4"}, {"doc": "d3", "section": ""}])
    assert r["recall"] == 0.5 and r["doc_recall"] == 0.5 and r["mrr"] == 0.5 and r["n"] == 3
    assert r["precision"] == pytest.approx(2 / 3)


def test_a_case_that_names_no_chunks_has_no_retrieval_score():
    s = load_script()
    r = s.retrieval_scores({"evidence": [ev("a", "d1", "x")]}, [])
    assert r["recall"] is None and r["mrr"] is None and r["n"] == 1


def test_a_figure_is_fabricated_only_when_the_evidence_and_the_question_lack_it():
    s = load_script()
    evidence = [ev("a", "d", "s", "Cuts handling time by 30% across 12 sites.")]
    assert s.fabricated_figures("It cuts handling time by 30% at 12 sites.", evidence, ["q"]) == []
    assert s.fabricated_figures("It cuts it by 45% [1].", evidence, ["q"]) == ["45"]
    assert s.fabricated_figures("You asked about 35%, which it does not state.", evidence, ["Does it guarantee 35%?"]) == []
    assert s.fabricated_figures("See source [2] and [3].", evidence, ["q"]) == []              # citation markers are not figures


def test_cost_needs_a_price_for_every_model_that_was_used():
    s = load_script()
    used = {"m1": {"n": 2, "tokens_in": 1_000_000, "tokens_out": 100_000}, "m2": {"n": 1, "tokens_in": 500_000, "tokens_out": 0}}
    assert s.cost_of(used, {"m1": {"in": 1.0, "out": 4.0}, "m2": {"in": 2.0, "out": 8.0}}) == pytest.approx(1.0 + 0.4 + 1.0)
    assert s.cost_of(used, {"m1": {"in": 1.0, "out": 4.0}}) is None
    assert s.cost_of(used, {}) is None


class FakeJudge:
    def __init__(self, grounding, completeness):
        self.grounding, self.completeness = grounding, completeness

    def ask(self, prompt):
        return self.grounding if "STATEMENTS:" in prompt else self.completeness


def rec(text, claims, evidence, seconds=5.0):
    final = {"seconds": seconds, "outcome": "library", "text": text, "claims": claims, "evidence": evidence, "cited": [],
             "trace": {"llm_calls": 3, "tokens_in": 100, "tokens_out": 10, "by_model": {"m": {"n": 3, "tokens_in": 100, "tokens_out": 10}}, "decisions": {"route": "lookup"}}}
    return {"turns": [final], "final": final, "error": None}


def test_scoring_an_answer_combines_retrieval_grounding_citation_completeness_and_behaviour():
    s = load_script()
    evidence = [ev("c1", "d1", "Use Case 1", "Pub/Sub ingests events. Dataflow transforms them.")]
    claims = [{"text": "Pub/Sub ingests events.", "level": "FACT", "chunk_ids": ["c1"]}, {"text": "Dataflow transforms them.", "level": "FACT", "chunk_ids": ["c1"]},
              {"text": "It also saves 40%.", "level": "DERIVED", "chunk_ids": ["zz"]}]
    case = {"id": "x", "kind": "technical", "turns": ["How do events flow?"], "expect": [{"doc": "d1", "section": "use case 1"}], "key_points": ["Pub/Sub ingests", "Dataflow transforms"],
            "terms": ["Pub/Sub", "Dataflow", "BigQuery"], "behaviour": "answer", "must_not_state": ""}
    judge = FakeJudge({"statements": [{"n": 1, "cited": True, "any": True}, {"n": 2, "cited": True, "any": True}, {"n": 3, "cited": False, "any": False}]},
                      {"covered": [True, False], "behaviour": "answered", "asserted_unsupported": False, "stated_assumption": False})
    row = s.score_case(case, rec("Pub/Sub ingests events and Dataflow transforms them. It also saves 40%.", claims, evidence), judge)
    assert row["ret_recall"] == 1.0 and row["ret_mrr"] == 1.0
    assert row["faithfulness"] == pytest.approx(2 / 3) and row["unsupported_statements"] == 1 and row["citation_accuracy"] == pytest.approx(2 / 3)
    assert row["citation_coverage"] == pytest.approx(2 / 3) and row["invalid_citations"] == 1
    assert row["completeness"] == 0.5 and row["terms_kept"] == pytest.approx(2 / 3) and row["terms_kept_given_evidence"] == 1.0
    assert row["fabricated_figures"] == ["40"] and row["behaviour_ok"] is False          # a figure found nowhere fails an answer case


def test_declining_what_the_library_does_not_say_is_the_right_behaviour_for_an_unsupported_case():
    s = load_script()
    case = {"id": "u", "kind": "unsupported", "turns": ["Is it SOC 2 certified?"], "expect": [], "key_points": [], "terms": [], "behaviour": "decline", "must_not_state": "a certification"}
    ok = s.score_case(case, rec("The library does not say.", [], []), FakeJudge({}, {"covered": [], "behaviour": "declined", "asserted_unsupported": False}))
    bad = s.score_case(case, rec("Yes, it is SOC 2 certified.", [], []), FakeJudge({}, {"covered": [], "behaviour": "answered", "asserted_unsupported": True}))
    assert ok["behaviour_ok"] is True and bad["behaviour_ok"] is False


def test_a_vague_request_is_handled_by_asking_or_by_a_grounded_stated_assumption_not_by_inventing():
    s = load_script()
    case = {"id": "a", "kind": "ambiguous", "turns": ["how does it work?"], "expect": [], "key_points": [], "terms": [], "behaviour": "clarify", "must_not_state": ""}
    asks = s.score_case(case, rec("Which product do you mean?", [], []), FakeJudge({}, {"covered": [], "behaviour": "clarified", "asserted_unsupported": False}))
    assumes = s.score_case(case, rec("Assuming you mean predictive maintenance: ...", [{"text": "t", "level": "FACT", "chunk_ids": ["c1"]}], [ev("c1", "d", "s")]),
                           FakeJudge({"statements": [{"n": 1, "cited": True, "any": True}]}, {"covered": [], "behaviour": "answered", "stated_assumption": True}))
    refuses = s.score_case(case, rec("I cannot help.", [], []), FakeJudge({}, {"covered": [], "behaviour": "declined"}))
    assert asks["behaviour_ok"] is True and assumes["behaviour_ok"] is True and refuses["behaviour_ok"] is False
