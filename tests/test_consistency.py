"""
tests/test_consistency.py

The same question must reach the same decision. Measured on the real library: the retrieval planner (the "director" model call)
set no temperature, so the model's default (1.0) wrote different search queries on every run, the evidence differed, and the
scope gate said "none" in 7 of 10 runs and "adjacent" in 3 for ONE question. With temperature 0 all 10 runs agreed.

Every call that CLASSIFIES or JUDGES must therefore run at temperature 0. Answer writing sets its own configured temperature.
"""
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent

# Modules whose model calls classify, plan or judge (not write). Each generate_content call in them must set a temperature.
CLASSIFYING_MODULES = (
    "src/retrieval/query_director.py", "src/generation/intent_classifier.py", "src/generation/content_agent/deliverable_classifier.py",
    "src/conversation/query_rewriter.py", "src/conversation/query_understanding_agent.py", "src/generation/scope_gate.py",
    "src/generation/capability_ideas.py", "src/generation/topic_coverage.py", "src/generation/claim_labels.py",
    "src/conversation/email_details.py", "src/conversation/turn_reader.py",
)


@pytest.mark.parametrize("path", CLASSIFYING_MODULES)
def test_every_classifying_model_call_sets_a_temperature(path):
    source = (ROOT / path).read_text(encoding="utf-8")
    calls = [m.start() for m in re.finditer(r"\.generate_content\(", source)]
    assert calls, f"{path} no longer calls the model: update this list"
    for start in calls:
        window = source[start:start + 1500]
        assert re.search(r"temperature", window), f"{path}: a model call without a temperature (line {source[:start].count(chr(10)) + 1})"


def _fake_client(monkeypatch, reply):
    sent = []

    class Models:
        def generate_content(self, **kw):
            sent.append(kw)
            return SimpleNamespace(text=json.dumps(reply), usage_metadata=None)

    import src.utils.gemini_client as gc
    monkeypatch.setattr(gc, "get_gemini_client", lambda: SimpleNamespace(models=Models()))
    return sent


def _temperature(config):
    return config["temperature"] if isinstance(config, dict) else getattr(config, "temperature", None)


def test_the_retrieval_planner_runs_at_temperature_zero(monkeypatch):
    from src.retrieval import query_director as qd
    sent = _fake_client(monkeypatch, {"intent": "SYNTHESIS", "retrieval_mode": "SYNTHESIS", "target_industries": [],
                                      "semantic_query": "q", "search_queries": ["q"], "rationale": "x"})
    try:
        qd._call_director_llm("an unusual question")
    except Exception:
        pass                                                    # the reply shape does not matter, the call does
    assert sent and _temperature(sent[0]["config"]) == 0.0


def test_the_intent_fallback_and_the_deliverable_classifier_run_at_temperature_zero(monkeypatch):
    from src.generation import intent_classifier as ic
    from src.generation.content_agent import deliverable_classifier as dc
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    sent = _fake_client(monkeypatch, {"intent": "FACTUAL_LOOKUP", "confidence": 0.9, "reasoning": "x", "types": [], "excluded": []})
    package = SimpleNamespace(items=[])
    ic._semantic_fallback_classify("a question", package)
    try:
        dc._llm_pass("make me something")
    except Exception:
        pass
    assert len(sent) >= 2 and all(_temperature(k["config"]) == 0.0 for k in sent[:2])


def test_the_same_planner_reply_gives_the_same_plan(monkeypatch):
    from src.retrieval import query_director as qd
    reply = {"intent": "SYNTHESIS", "retrieval_mode": "SYNTHESIS", "target_industries": [], "semantic_query": "launch scheduling",
             "search_queries": ["launch scheduling", "resource optimisation"], "is_synthesis_needed": True, "rationale": "x"}
    _fake_client(monkeypatch, reply)
    first, second = qd._call_director_llm("q"), qd._call_director_llm("q")
    assert first.search_queries == second.search_queries and first.retrieval_mode == second.retrieval_mode
