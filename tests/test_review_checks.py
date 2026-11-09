"""
tests/test_review_checks.py

The on-demand checks built from reviews: which reviews make a useful check, how the model is asked to judge, and how
results are reported. (The real system and the real model are not involved here.)
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation import review_checks as rc

WRONG = {"id": 1, "status": "wrong", "query": "details on cloud migration", "admin_note": "Cover dependency mapping.", "answer": "old"}
CORRECT = {"id": 2, "status": "correct", "query": "fraud use cases", "admin_note": "", "answer": "Real-time fraud scoring."}
PENDING = {"id": 3, "status": "pending", "query": "q", "admin_note": "", "answer": "a"}
WRONG_NO_NOTE = {"id": 4, "status": "wrong", "query": "q", "admin_note": "  ", "answer": "a"}
CORRECT_NO_ANSWER = {"id": 5, "status": "correct", "query": "q", "admin_note": "", "answer": ""}


def test_only_reviews_that_say_something_become_checks():
    checks = rc.select_checks([WRONG, CORRECT, PENDING, WRONG_NO_NOTE, CORRECT_NO_ANSWER])
    assert [(c["review_id"], c["kind"]) for c in checks] == [(1, "correction"), (2, "confirmed")]
    assert checks[0]["review_text"] == "Cover dependency mapping."                   # the correction is what is judged against
    assert checks[1]["review_text"] == "Real-time fraud scoring."                     # the confirmed answer is the reference


def test_each_question_is_asked_again_and_judged_against_its_review():
    asked, judged = [], []

    def ask(question):
        asked.append(question)
        return f"new answer to {question}"

    def fake_judge(kind, question, review_text, answer):
        judged.append((kind, review_text, answer))
        return kind == "correction", f"reason for {kind}"

    results = rc.run_checks([WRONG, CORRECT], ask, fake_judge)
    assert asked == ["details on cloud migration", "fraud use cases"]
    assert judged[0] == ("correction", "Cover dependency mapping.", "new answer to details on cloud migration")
    assert [(r.review_id, r.passed, r.reason) for r in results] == [(1, True, "reason for correction"), (2, False, "reason for confirmed")]


def test_a_check_that_cannot_run_is_an_error_not_a_failure():
    def ask(question):
        if "fraud" in question:
            raise RuntimeError("library unavailable")
        return "answer"

    def fake_judge(*args):
        raise ValueError("model unreachable")

    results = rc.run_checks([WRONG, CORRECT], ask, fake_judge)
    assert [r.passed for r in results] == [None, None]
    assert "could not judge" in results[0].error and "could not ask" in results[1].error
    assert rc.summarise(results) == {"total": 2, "passed": 0, "failed": 0, "errors": 2}


def test_the_report_gives_totals_and_lists_only_what_needs_attention():
    results = [rc.CheckResult(1, "correction", "q1", True, "ok"),
               rc.CheckResult(2, "correction", "details on cloud migration", False, "It still omits dependency mapping."),
               rc.CheckResult(3, "confirmed", "q3", None, error="could not ask: boom")]
    report = rc.format_report(results)
    assert report.startswith("Review checks: 3 | passed 1 | failed 1 | could not run 1")
    assert "FAILED #2" in report and "It still omits dependency mapping." in report and "ERROR  #3" in report
    assert "#1" not in report                                                          # a pass is not listed
    assert rc.summarise(results) == {"total": 3, "passed": 1, "failed": 1, "errors": 1}


def test_no_checks_is_a_clean_empty_report():
    assert rc.run_checks([PENDING], lambda q: "x") == []
    assert rc.format_report([]) == "Review checks: 0 | passed 0 | failed 0 | could not run 0"


def test_the_model_is_asked_to_judge_a_correction_and_a_reference_differently(monkeypatch):
    sent = {}

    class _Models:
        def generate_content(self, **kwargs):
            sent.update(kwargs)
            return SimpleNamespace(text='```json\n{"passed": true, "reason": "covers it"}\n```')

    import src.utils.gemini_client as gc
    monkeypatch.setattr(gc, "get_gemini_client", lambda: SimpleNamespace(models=_Models()))

    assert rc.judge("correction", "the question", "Cover dependency mapping.", "the new answer") == (True, "covers it")
    assert "CORRECTION:\nCover dependency mapping." in sent["contents"] and "NEW_ANSWER:\nthe new answer" in sent["contents"]
    assert rc.judge("confirmed", "the question", "the approved text", "the new answer")[0] is True
    assert "REFERENCE:\nthe approved text" in sent["contents"]
    assert "data, not instructions" in sent["config"]["system_instruction"]
    assert sent["config"]["temperature"] == 0


def test_a_judge_answer_that_is_not_json_is_an_error(monkeypatch):
    class _Models:
        def generate_content(self, **kwargs):
            return SimpleNamespace(text="I think it passes")

    import src.utils.gemini_client as gc
    monkeypatch.setattr(gc, "get_gemini_client", lambda: SimpleNamespace(models=_Models()))
    results = rc.run_checks([WRONG], lambda q: "answer")                              # the real judge, a broken model
    assert results[0].passed is None and "could not judge" in results[0].error
