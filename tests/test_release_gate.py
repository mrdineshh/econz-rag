"""
tests/test_release_gate.py

The release gate must be strict, predictable and impossible to weaken by accident:
  * the evaluation set itself is validated (every case has a severity and categories; no case silently removed)
  * the decision follows the written rules (critical = 100%, overall >= 95%, >= 2 repeats, whole set run)
  * an accepted failure needs a named person and a reason, and stays visible
  * a run records what it ran against (revision, prompts, models, settings, knowledge base) and never any secret
"""
import json
from pathlib import Path

import pytest

from src.evaluation import release_gate as rg
from src.evaluation import run_metadata as rm

GOLD = Path(__file__).resolve().parent.parent / "eval" / "conversation_gold.json"

# The cases that existed when the gate was introduced. Removing one has to be a deliberate edit of this list, in review.
KNOWN_CASES = {
    "hospital_detail_is_not_generated", "dcgc_paste_after_ask", "dcgc_create_short", "telecom_sales_ideas_detail_deck",
    "space_tourism_not_in_library", "bank_fraud_library", "off_topic_weather", "rework_keeps_topic", "retail_dynamic_pricing",
    "deck_on_uncovered_topic", "email_on_uncovered_offering", "typos", "two_topics_one_message", "prompt_injection_in_paste",
    "refusal_then_push", "privacy_question", "pricing_question", "thanks_only", "list_all_fintech", "hindi_query",
    "deck_then_other_topic", "list_is_name_and_one_line", "messy_query_is_understood", "suggest_new_use_cases_asks_back",
    "first_one_after_a_single_idea", "detail_one_use_case",
}


# ── the evaluation set ───────────────────────────────────────────────────────

def _gold():
    return json.loads(GOLD.read_text(encoding="utf-8"))["cases"]


def test_the_real_evaluation_set_is_valid_and_complete():
    cases = _gold()
    assert rg.validate_gold(cases) == []
    assert KNOWN_CASES <= {c["id"] for c in cases}, "a case was removed from the evaluation set"
    assert sum(1 for c in cases if c["severity"] == "critical") >= 8             # the harmful-if-wrong cases stay critical


def test_the_checks_in_the_real_set_are_not_empty():
    for case in _gold():
        for turn in case["turns"]:
            assert turn["expect"], f"{case['id']}: a turn with nothing to check passes anything"


def test_a_draft_case_from_a_review_cannot_enter_the_gate_until_it_is_completed():
    draft = {"id": "review_5", "severity": "major", "categories": ["B", "J"], "needs_expectation": True,
             "turns": [{"say": "q", "expect": {"outcome": ["library"], "TODO": "write what the right answer must contain"}}]}
    problems = " ".join(rg.validate_gold([draft]))
    assert "still a draft" in problems and "still has a TODO" in problems
    done = {"id": "review_5", "severity": "major", "categories": ["B", "J"],
            "turns": [{"say": "q", "expect": {"outcome": ["library"], "text_any": [["first step"]]}}]}
    assert rg.validate_gold([done]) == []


def test_a_broken_evaluation_set_is_reported():
    problems = rg.validate_gold([
        {"id": "a", "severity": "urgent", "categories": ["A"], "turns": [{"say": "x", "expect": {"outcome": "library"}}]},
        {"id": "a", "severity": "major", "categories": ["Z"], "turns": [{"say": "x", "expect": {}}]},
        {"id": "c", "severity": "minor", "categories": ["A"], "turns": []},
    ])
    text = " ".join(problems)
    assert "duplicate id" in text and "severity must be" in text and "categories must be" in text and "no turns" in text and "non-empty `expect`" in text


# ── the decision ─────────────────────────────────────────────────────────────

def _cases(spec):
    """spec: {id: (severity, [clean?, clean?, ...])} -> (report, gold)"""
    report, gold = [], []
    for cid, (sev, runs) in spec.items():
        gold.append({"id": cid, "severity": sev, "categories": ["A"], "turns": [{"say": "x", "expect": {"outcome": "library"}}]})
        report.append({"id": cid, "runs": [[{"say": "x", "outcome": "library", "problems": [] if ok else ["wrong"], "seconds": 5.0}] for ok in runs]})
    return report, gold


def _many(unclean_major=0, unclean_critical=0, runs=2, majors=24, criticals=2):
    spec = {f"crit{i}": ("critical", [not (i < unclean_critical and n == 0) for n in range(runs)]) for i in range(criticals)}
    for i in range(majors):
        spec[f"maj{i}"] = ("major", [not (i < unclean_major and n == 0) for n in range(runs)])
    return _cases(spec)


def test_everything_clean_passes():
    report, gold = _many()
    decision = rg.evaluate(report, gold)
    assert decision["verdict"] == "PASS" and decision["reasons"] == [] and decision["totals"]["clean_rate"] == 1.0


def test_one_unclean_critical_run_blocks_whatever_the_overall_rate():
    report, gold = _many(unclean_critical=1)
    decision = rg.evaluate(report, gold)
    assert decision["verdict"] == "BLOCKED" and any("critical" in r and "crit0" in r for r in decision["reasons"])
    assert decision["flaky"][0]["case"] == "crit0" and decision["flaky"][0]["status"] == "FLAKY"


def test_the_overall_clean_rate_must_reach_95_percent():
    report, gold = _many(unclean_major=2)          # 26 cases x 2 runs = 52: two unclean runs = 96.2%
    assert rg.evaluate(report, gold)["verdict"] == "PASS"
    report, gold = _many(unclean_major=3)          # three = 94.2%
    decision = rg.evaluate(report, gold)
    assert decision["verdict"] == "BLOCKED" and any("below 95%" in r for r in decision["reasons"])


def test_one_run_of_each_case_is_not_enough_to_pass():
    report, gold = _many(runs=1)
    decision = rg.evaluate(report, gold)
    assert decision["verdict"] == "BLOCKED" and any("fewer than 2 runs" in r for r in decision["reasons"])


def test_a_partial_run_can_never_pass():
    report, gold = _many()
    decision = rg.evaluate(report[:3], gold)
    assert decision["verdict"] == "BLOCKED" and any(r.startswith("cases not run") for r in decision["reasons"])


def test_a_crash_is_not_clean():
    report, gold = _many()
    report[5]["runs"][0] = [{"say": "x", "outcome": "crash", "problems": [], "seconds": 0}]
    assert rg.evaluate(report, gold)["totals"]["clean"] == rg.evaluate(_many()[0], gold)["totals"]["clean"] - 1


def test_an_accepted_failure_needs_a_person_and_a_reason_and_stays_visible():
    report, gold = _many(unclean_critical=1)
    no_name = [{"case_id": "crit0", "reason": "known gray zone"}]
    assert rg.evaluate(report, gold, accepted=no_name)["verdict"] == "BLOCKED"            # nobody accepted it
    accepted = [{"case_id": "crit0", "reason": "known gray zone, reviewed", "accepted_by": "vaishnavi", "date": "2026-11-09"}]
    decision = rg.evaluate(report, gold, accepted=accepted)
    assert decision["verdict"] == "PASS"
    assert decision["accepted"][0]["case"] == "crit0" and decision["accepted"][0]["accepted_by"] == "vaishnavi"
    assert decision["totals"]["clean_rate"] < decision["totals"]["effective_clean_rate"]  # the real rate is never hidden


def test_latency_is_gated_only_when_a_threshold_is_set():
    report, gold = _many()
    assert rg.evaluate(report, gold, gate={"latency_p95_max_s": None})["verdict"] == "PASS"
    decision = rg.evaluate(report, gold, gate={"latency_p95_max_s": 3.0})
    assert decision["verdict"] == "BLOCKED" and any("p95 latency" in r for r in decision["reasons"]) and decision["latency_gated"]


def test_every_category_is_listed_so_a_gap_in_coverage_is_visible():
    report, gold = _many()
    decision = rg.evaluate(report, gold)
    assert set(decision["coverage"]) == set(rg.CATEGORIES)
    assert "A" not in decision["uncovered_categories"] and "J" in decision["uncovered_categories"]


def test_cost_is_reported_by_caller_and_outcome_from_the_traces():
    def row(outcome, calls, tin, tout, callers):
        return {"say": "x", "outcome": outcome, "problems": [], "seconds": 3.0,
                "trace": {"llm_calls": calls, "tokens_in": tin, "tokens_out": tout, "embed_calls": 1, "estimated_cost_usd": None,
                          "by_caller": callers}}
    big = {"src.gen.generate": {"n": 1, "ms": 4000.0, "tokens_in": 6000, "tokens_out": 800}}
    small = {"src.q.understand": {"n": 1, "ms": 1000.0, "tokens_in": 700, "tokens_out": 40}}
    report = [{"id": "a", "runs": [[row("library", 2, 6700, 840, {**big, **small})], [row("chat", 1, 700, 40, small)]]}]
    cost = rg.cost_stats(report)
    assert cost["turns"] == 2 and cost["llm_calls"]["mean"] == 1.5 and cost["total_tokens_in"] == 7400
    assert list(cost["by_caller"])[0] == "src.gen.generate"                              # the biggest spender first
    assert cost["by_caller"]["src.q.understand"]["calls_per_turn"] == 1.0
    assert set(cost["by_outcome"]) == {"library", "chat"} and cost["estimated_cost_usd_total"] is None
    assert rg.cost_stats([{"id": "a", "runs": [[{"outcome": "x", "problems": [], "seconds": 1}]]}]) == {}   # no traces: nothing invented


def _write_report(folder, name, *, verdict="PASS", fingerprint="abc", partial=False, age_hours=1.0):
    import os
    import time
    path = folder / name
    path.write_text(json.dumps({"metadata": {"code_fingerprint": fingerprint, "partial": partial},
                                "gate": {"verdict": verdict, "totals": {"clean": 52, "case_runs": 52}}, "cases": []}), encoding="utf-8")
    stamp = time.time() - age_hours * 3600
    os.utime(path, (stamp, stamp))
    return path


def test_a_release_needs_a_complete_passing_gate_run_on_exactly_this_code(tmp_path):
    assert not rg.release_allowed(tmp_path, "abc")["allowed"]                              # no report at all
    _write_report(tmp_path, "conversation_1.json", fingerprint="abc")
    decision = rg.release_allowed(tmp_path, "abc")
    assert decision["allowed"] and "52/52" in decision["reason"]
    changed = rg.release_allowed(tmp_path, "different-code")
    assert not changed["allowed"] and "different code" in changed["reason"]               # the code changed after the pass


def test_a_blocked_partial_or_old_report_does_not_allow_a_release(tmp_path):
    _write_report(tmp_path, "conversation_blocked.json", verdict="BLOCKED")
    assert not rg.release_allowed(tmp_path, "abc")["allowed"]
    _write_report(tmp_path, "conversation_partial.json", partial=True)
    assert not rg.release_allowed(tmp_path, "abc")["allowed"]
    _write_report(tmp_path, "conversation_old.json", age_hours=30)
    old = rg.release_allowed(tmp_path, "abc")
    assert not old["allowed"] and "30 h old" in old["reason"]


def test_the_code_fingerprint_changes_with_the_code_and_not_with_the_clock(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "api").mkdir()
    (tmp_path / "eval").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1")
    (tmp_path / "eval" / "release_gate.json").write_text("{}")
    first = rm.code_fingerprint(tmp_path)
    assert first == rm.code_fingerprint(tmp_path)
    (tmp_path / "src" / "a.py").write_text("x = 2")
    assert rm.code_fingerprint(tmp_path) != first
    (tmp_path / "eval" / "release_gate.json").write_text('{"min_clean_rate": 0.5}')       # loosening the thresholds also counts
    assert rm.code_fingerprint(tmp_path) != first


def test_the_thresholds_file_matches_the_documented_defaults():
    gate = json.loads((GOLD.parent / "release_gate.json").read_text(encoding="utf-8"))
    assert gate["min_clean_rate"] == 0.95 and gate["critical_min_clean_rate"] == 1.0 and gate["min_repeats"] >= 2


# ── the run metadata ─────────────────────────────────────────────────────────

def test_the_prompt_fingerprint_changes_when_a_prompt_changes(monkeypatch):
    before = rm.prompt_fingerprint()
    assert before["hash"] and "scope_gate._SYSTEM_PROMPT" in before["parts"]
    import src.generation.scope_gate as sg
    monkeypatch.setattr(sg, "_SYSTEM_PROMPT", sg._SYSTEM_PROMPT + " changed")
    after = rm.prompt_fingerprint()
    assert after["hash"] != before["hash"]
    assert [k for k in after["parts"] if after["parts"][k] != before["parts"][k]] == ["scope_gate._SYSTEM_PROMPT"]


def test_git_state_is_read_from_the_repository_files(tmp_path):
    git = tmp_path / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/main\n")
    (git / "refs" / "heads" / "main").write_text("4faa0ecd4fc205c298a2d533b29a871098c62c86\n")
    state = rm.git_state(tmp_path)
    assert state["commit"].startswith("4faa0ec") and state["short"] == "4faa0ec" and state["branch"] == "main"
    assert rm.git_state(tmp_path / "nowhere")["commit"] is None            # no repository: unknown, never an error


def test_a_run_records_what_it_ran_against_and_never_a_secret(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyFAKEFAKEFAKEFAKEFAKEFAKEFAKE12345")
    monkeypatch.setenv("DB_PASS", "hunter2-hunter2")
    lib = type("Lib", (), {"describe": staticmethod(lambda: {"documents": 93, "chunks": 738})})()
    meta = rm.collect(GOLD, lib, "scratch/lib.py", {"repeat": 2})
    for key in ("timestamp_utc", "application_revision", "git", "prompts", "generation_model", "embedding_model", "settings",
                "knowledge_base", "evaluation_set", "repeat"):
        assert key in meta, key
    assert meta["knowledge_base"]["documents"] == 93 and meta["evaluation_set"]["sha256"]
    dumped = json.dumps(meta)
    assert "AIzaSy" not in dumped and "hunter2" not in dumped


def test_an_unreadable_knowledge_base_is_reported_as_unknown_not_as_a_failure(monkeypatch):
    import src.ingestion.qdrant_indexer as qi
    monkeypatch.setattr(qi, "get_shared_qdrant_client", lambda: (_ for _ in ()).throw(RuntimeError("locked")))
    info = rm.knowledge_base()
    assert info["source"] == "unknown" and "locked" in info["reason"]
