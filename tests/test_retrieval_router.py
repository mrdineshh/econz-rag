"""
tests/test_retrieval_router.py

Unit tests for the three-tier retrieval router:
- MATCH: high-confidence doc match
- TOPIC_COVERED: >= 3 docs in cluster, low single-doc score
- NO_MATCH: < 3 docs in cluster, low single-doc score
- Heuristic fallback and vertical inference
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generation.retrieval_router import (
    RetrievalVerdict,
    _heuristic_verdict,
    _keyword_topic_overlap,
    infer_vertical,
)


def test_heuristic_match():
    # Doc text must contain fraud/detection terms so _keyword_topic_overlap returns True.
    docs = [{
        "doc_id": "FIN-001",
        "score": 0.85,
        "doc_type": "case_study",
        "doc_vertical": "retail_banking",
        "text": "Real-time fraud detection system for retail banking institutions.",
    }]
    verdict = _heuristic_verdict(
        user_request="fraud detection for a retail bank",
        retrieved_docs=docs,
        topic_cluster_count=5,
        topic_cluster_doc_ids=["FIN-001"],
    )
    assert verdict.verdict == "MATCH"
    assert verdict.best_doc_id == "FIN-001"
    assert verdict.confidence >= 0.60
    assert verdict.vertical_mismatch_detected is False


def test_heuristic_vertical_mismatch_downgrade():
    # Vertical mismatch hard gate: user asks for credit union, doc is for fintech startup
    docs = [{"doc_id": "FIN-001", "score": 0.90, "doc_type": "case_study", "doc_vertical": "fintech_startup"}]
    verdict = _heuristic_verdict(
        user_request="fraud detection for a credit union",
        retrieved_docs=docs,
        topic_cluster_count=4,
        topic_cluster_doc_ids=["FIN-001", "FIN-002", "FIN-003", "FIN-004"],
    )
    # High score must NOT compensate for vertical mismatch -> TOPIC_COVERED
    assert verdict.verdict == "TOPIC_COVERED"
    assert verdict.vertical_mismatch_detected is True
    assert verdict.requested_vertical == "credit_union"


def test_heuristic_topic_covered():
    docs = [{"doc_id": "FIN-001", "score": 0.40, "doc_type": "case_study"}]
    verdict = _heuristic_verdict(
        user_request="general fintech query",
        retrieved_docs=docs,
        topic_cluster_count=4,
        topic_cluster_doc_ids=["FIN-001", "FIN-002", "FIN-003", "FIN-004"],
    )
    assert verdict.verdict == "TOPIC_COVERED"
    assert verdict.topic_cluster_count == 4
    assert len(verdict.topic_cluster_doc_ids) == 4


def test_heuristic_no_match():
    docs = [{"doc_id": "GEN-001", "score": 0.30, "doc_type": "case_study"}]
    verdict = _heuristic_verdict(
        user_request="hospital equipment tracking",
        retrieved_docs=docs,
        topic_cluster_count=1,
        topic_cluster_doc_ids=["GEN-001"],
    )
    assert verdict.verdict == "NO_MATCH"
    assert verdict.topic_cluster_count == 1


def test_heuristic_template_downgrade():
    # Even with high score, an outreach template should not produce a MATCH
    docs = [{"doc_id": "TMPL-001", "score": 0.90, "doc_type": "email_template"}]
    verdict = _heuristic_verdict(
        user_request="fintech outreach email",
        retrieved_docs=docs,
        topic_cluster_count=3,
        topic_cluster_doc_ids=["TMPL-001", "FIN-001", "FIN-002"],
    )
    assert verdict.verdict == "TOPIC_COVERED"


def test_infer_vertical_by_keywords():
    v = infer_vertical("fraud detection in banking", [])
    assert v == "fintech"

    v_ai = infer_vertical("genai automated customer service chatbot", [])
    assert v_ai == "ai_genai"

    v_cloud = infer_vertical("cloud kubernetes modernization", [])
    assert v_cloud == "cloud"


def test_infer_vertical_by_docs():
    docs = [
        {"industry": "fintech"},
        {"industry": "fintech"},
        {"industry": "healthcare"},
    ]
    v = infer_vertical("arbitrary query without keywords", docs)
    assert v == "fintech"


def test_heuristic_no_topic_overlap():
    """
    Regression test for the production bug:
    High retrieval score + correct vertical, but the query and doc address
    completely different subjects (data governance vs. fraud detection).
    Before v3, this would have returned MATCH. After v3, it must NOT.
    """
    docs = [{
        "doc_id": "FIN-001",
        "score": 0.75,
        "doc_type": "case_study",
        "doc_vertical": "retail_banking",
        # Doc is about fraud scoring — no terms overlap with the data-governance query.
        "text": "Real-time fraud detection and transaction scoring for financial institutions.",
    }]
    verdict = _heuristic_verdict(
        user_request="how should banks handle the data more wisely",
        retrieved_docs=docs,
        topic_cluster_count=5,
        topic_cluster_doc_ids=["FIN-001", "FIN-002", "FIN-003", "FIN-004", "FIN-005"],
    )
    # High score + matching vertical must NOT be enough without topic overlap.
    assert verdict.verdict != "MATCH", (
        f"Expected NO_MATCH or TOPIC_COVERED, got {verdict.verdict} — "
        "topic-overlap guard failed to prevent false MATCH"
    )


def test_keyword_topic_overlap():
    """Unit test for the _keyword_topic_overlap helper."""
    fraud_doc = {"text": "Real-time fraud detection and transaction risk scoring system."}
    governance_doc = {"text": "Data governance and quality management practices for enterprises."}

    # Fraud query vs fraud doc: should overlap
    assert _keyword_topic_overlap("fraud detection system for banks", fraud_doc) is True

    # Governance query vs governance doc: should overlap
    assert _keyword_topic_overlap("data governance quality management", governance_doc) is True

    # Fraud query vs governance doc: the production bug case — must NOT overlap
    assert _keyword_topic_overlap("fraud detection system for banks", governance_doc) is False

    # Generic banking query vs fraud doc: should NOT meet the 2-term threshold
    assert _keyword_topic_overlap("how should banks handle data", fraud_doc) is False

    # Empty doc text: should always return False
    assert _keyword_topic_overlap("fraud detection", {"text": ""}) is False


if __name__ == "__main__":
    test_heuristic_match()
    test_heuristic_vertical_mismatch_downgrade()
    test_heuristic_topic_covered()
    test_heuristic_no_match()
    test_heuristic_template_downgrade()
    test_infer_vertical_by_keywords()
    test_infer_vertical_by_docs()
    test_heuristic_no_topic_overlap()
    test_keyword_topic_overlap()
    print("All unit tests in test_retrieval_router.py PASSED!")
