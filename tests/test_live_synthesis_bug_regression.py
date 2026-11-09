"""
tests/test_live_synthesis_bug_regression.py

Regression tests for the critical bug where innovation/synthesis queries
were falling through or failing to execute the synthesis pipeline and echoing FIN-001.
"""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generation.classifier import classify_intent_full, extract_company_name
from src.retrieval.searcher import is_boilerplate_chunk
from src.generation.pipeline import extract_requested_vertical, run_pipeline


def test_classifier_all_three_queries_produce_synthesis():
    """Verify all 3 user queries are classified as SYNTHESIS with output_type='synthesis'."""
    q1 = "Adapt Econz's existing anomaly detection capabilities to create a new use case for ICU patient monitoring in hospitals."
    q2 = "What new healthcare application could be built using Econz capabilities demonstrated in its fintech anomaly detection solutions?"
    q3 = "Create a genuinely new healthcare use case using Econz's existing capabilities. Do not return the existing fintech fraud case as the solution."

    for q in [q1, q2, q3]:
        res = classify_intent_full(q)
        assert res.intent_type == "SYNTHESIS", f"Failed for query: {q}"
        assert res.output_type == "synthesis", f"Failed for query: {q}"


def test_company_name_not_confused_with_target_domain():
    """Verify functional phrases like 'ICU patient monitoring' are not captured as company names."""
    q = "Adapt Econz's existing anomaly detection capabilities to create a new use case for ICU patient monitoring in hospitals."
    company = extract_company_name(q)
    assert company != "ICU patient monitoring in hospitals"


def test_is_boilerplate_chunk_filters_disclaimer():
    """Verify that boilerplate validation/evidence requirement disclaimers are flagged."""
    disclaimer = (
        "20. Validation and Evidence Requirements\n"
        "This document is a candidate solution concept. It does not establish that a specific client, "
        "outcome, metric or technology stack has been delivered."
    )
    assert is_boilerplate_chunk(disclaimer) is True

    real_content = (
        "Build a layered fraud-intelligence capability combining transaction features, "
        "behavioral signals, rules and machine-learning scores."
    )
    assert is_boilerplate_chunk(real_content) is False


def test_extract_requested_vertical_healthcare_precedence():
    """Verify target vertical extraction detects healthcare over majority fintech chunks."""
    user_query = "Create a genuinely new healthcare use case using Econz's existing capabilities."
    mock_chunks = [{"industry": "fintech"}, {"industry": "fintech"}, {"industry": "fintech"}]
    
    vertical = extract_requested_vertical(user_query, mock_chunks)
    assert vertical == "healthcare"


# Reaches the real model although its docstring says offline (found when real model calls became an error in tests).
@pytest.mark.allow_real_model
@pytest.mark.skipif(not os.environ.get("GEMINI_API_KEY"), reason="reaches the real model: GEMINI_API_KEY not set")
def test_end_to_end_synthesis_pipeline_produces_healthcare_not_fintech():
    """
    Verify full deterministic/offline synthesis path produces a healthcare application
    grounded in Econz capabilities, and does not return the existing fintech fraud case as the solution.
    """
    q = "Create a genuinely new healthcare use case using Econz's existing capabilities. Do not return the existing fintech fraud case as the solution."
    
    # Run deterministic pipeline (no GEMINI_API_KEY required)
    result = run_pipeline(q)

    assert result.output_type == "synthesis"
    output = result.output

    # Verify idea_title is healthcare-oriented or creative, not verbatim FIN-001 title
    idea_title = output.get("idea_title", "")
    assert idea_title != "AI-Powered Real-Time Fraud Detection for Fintechs"

    # Verify one_slide_summary exists and is populated
    summary = output.get("one_slide_summary")
    assert summary is not None
    assert "title" in summary
    assert "body" in summary
    assert summary["title"] != "AI-Powered Real-Time Fraud Detection for Fintechs"
