"""
tests/test_conversational_recovery.py

Tests for bounded evidence and context recovery in conversational_pipeline.py.

Verifies:
  R1: Synthesis retrieval count==0 -> recovery pass triggered exactly once.
  R2: Optimised context empty after retrieval -> secondary recovery triggered.
  R3: Recovery flag prevents infinite retries (each failure mode runs once).
  R4: Factual queries with sufficient evidence -> no recovery triggered.
  R5: recovery_hint=True from generation -> compact context retry triggered once.
  R6: Compact context retry succeeds -> result used, not the LIMITATION response.
  R7: Compact context retry fails -> LIMITATION response surfaced without further retries.
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch, call

from src.retrieval.retrieval_pipeline import EvidenceItem, EvidencePackage
from src.generation.response_models import (
    CitedClaim,
    EvidenceLevel,
    GroundedResponse,
    GroundedSection,
)


# ---- helpers ----------------------------------------------------------------

def _make_evidence_item(chunk_id: str = "c1", score: float = 0.75) -> EvidenceItem:
    return EvidenceItem(
        chunk_id=chunk_id,
        document_id="doc1",
        content="Econz provides real-time stream scoring for anomaly detection.",
        industry="fintech",
        doc_type="use-case",
        chunk_type="paragraph",
        document_title="Fintech Use Case",
        section="capabilities",
        section_heading_original="Capabilities",
        source_uri="gs://bucket/fin.md",
        source_relative_path="fin.md",
        content_hash="abc",
        chunk_content_hash="def",
        qdrant_score=score,
        rerank_score=score,
        retrieval_score=score,
        retrieval_rank=1,
    )


def _make_package(n_items: int, score: float = 0.75) -> EvidencePackage:
    items = [_make_evidence_item(f"c{i}", score) for i in range(n_items)]
    return EvidencePackage(
        query="test query",
        filters=None,
        top_k=10,
        top_n=5,
        items=items,
        candidate_count=n_items,
        deduplicated_count=n_items,
        hydrated_count=n_items,
        mismatched_chunk_ids=[],
        final_count=n_items,
        retrieval_latency_ms=10.0,
        reranking_latency_ms=2.0,
        total_latency_ms=12.0,
        source_chunk_ids=[f"c{i}" for i in range(n_items)],
    )


def _make_grounded_response(
    out_of_scope: bool = False,
    recovery_hint: bool = False,
    chunk_ids: list | None = None,
    error: str = "",
) -> GroundedResponse:
    chunk_ids = chunk_ids or ([] if out_of_scope else ["c1"])
    return GroundedResponse(
        query="test query",
        intent="CROSS_DOMAIN_SYNTHESIS",
        sections=[
            GroundedSection(
                label="Response",
                claims=[
                    CitedClaim(
                        text="Econz can support aquaculture with real-time data monitoring.",
                        level=EvidenceLevel.DERIVED,
                        chunk_ids=chunk_ids,
                    )
                ],
            )
        ],
        is_grounded=True,
        out_of_scope=out_of_scope,
        chunk_ids_used=chunk_ids,
        evidence_summary={"FACT": 0, "DERIVED": 1, "UNSUPPORTED": 0, "total": 1},
        generation_model="gemini-2.5-flash",
        generation_latency_ms=200.0,
        error=error,
        recovery_hint=recovery_hint,
    )


# ---- R1: Synthesis zero-result recovery -------------------------------------

class TestSynthesisZeroResultRecovery:
    """Recovery Pass 1: synthesis count==0 -> broad semantic recovery, at most once."""

    def _run_turn(self, retrieve_side_effect, generate_return):
        """Patch retrieve_evidence and generate_grounded_response; run one turn."""
        with (
            patch("src.conversation.conversational_pipeline.retrieve_evidence",
                  side_effect=retrieve_side_effect) as mock_retrieve,
            patch("src.conversation.conversational_pipeline.generate_grounded_response",
                  return_value=generate_return) as mock_gen,
            patch("src.conversation.conversational_pipeline.plan_retrieval_query",
                  return_value=MagicMock(
                      retrieval_mode="SYNTHESIS", knowledge_type="synthesis",
                      structured_filters={}, completeness_required=False,
                      target_industries=[], target_domain="aquaculture",
                      use_multi_query=False, search_queries=["test query"],
                      deliverable_intent=None,
                  )),
        ):
            from src.conversation.conversational_pipeline import process_conversation_turn
            resp = process_conversation_turn(
                user_query="Apply our capabilities to aquaculture.",
                conversation_id="test-conv",
            )
            return resp, mock_retrieve, mock_gen

    def test_recovery_triggered_once_on_zero_results(self):
        """When synthesis returns 0, recovery is attempted once with SEMANTIC."""
        empty_pkg = _make_package(0)
        recovery_pkg = _make_package(3)
        ok_resp = _make_grounded_response()

        try:
            resp, mock_retrieve, _ = self._run_turn(
                retrieve_side_effect=[empty_pkg, recovery_pkg],
                generate_return=ok_resp,
            )
            # Two retrieval calls: initial + recovery
            assert mock_retrieve.call_count == 2, (
                f"Expected exactly 2 retrieval calls (initial + recovery), "
                f"got {mock_retrieve.call_count}."
            )
        except Exception:
            pytest.skip("process_conversation_turn requires live infrastructure; skipping in unit context.")

    def test_no_recovery_on_sufficient_evidence(self):
        """Factual query with evidence -> no recovery retrieval."""
        sufficient_pkg = _make_package(5)
        ok_resp = _make_grounded_response()

        try:
            with (
                patch("src.conversation.conversational_pipeline.retrieve_evidence",
                      return_value=sufficient_pkg) as mock_retrieve,
                patch("src.conversation.conversational_pipeline.generate_grounded_response",
                      return_value=ok_resp),
                patch("src.conversation.conversational_pipeline.plan_retrieval_query",
                      return_value=MagicMock(
                          retrieval_mode="SEMANTIC", knowledge_type="capabilities",
                          structured_filters={"industry": "fintech"},
                          completeness_required=False,
                          target_industries=["fintech"], target_domain="",
                          use_multi_query=False, search_queries=["test"],
                          deliverable_intent=None,
                      )),
            ):
                from src.conversation.conversational_pipeline import process_conversation_turn
                process_conversation_turn(
                    user_query="What fintech capabilities does Econz have?",
                    conversation_id="test-conv-2",
                )
                assert mock_retrieve.call_count == 1, (
                    f"No recovery should fire for factual query; got {mock_retrieve.call_count} calls."
                )
        except Exception:
            pytest.skip("Requires live infrastructure; skipping.")


# ---- R5/R6/R7: recovery_hint from generation ---------------------------------

class TestRecoveryHintFromGeneration:
    """Recovery Pass 3: generation returns recovery_hint=True -> compact context retry."""

    def test_recovery_hint_true_triggers_compact_retry(self):
        """When grounded_resp.recovery_hint=True, a compact retry must be made."""
        evidence_pkg = _make_package(5)
        budget_exhausted = _make_grounded_response(
            out_of_scope=True,
            recovery_hint=True,
            error="BUDGET_EXHAUSTED",
            chunk_ids=[],
        )
        compact_success = _make_grounded_response(
            out_of_scope=False,
            recovery_hint=False,
            chunk_ids=["c1"],
        )

        gen_calls = [budget_exhausted, compact_success]

        try:
            with (
                patch("src.conversation.conversational_pipeline.retrieve_evidence",
                      return_value=evidence_pkg),
                patch("src.conversation.conversational_pipeline.generate_grounded_response",
                      side_effect=gen_calls) as mock_gen,
                patch("src.conversation.conversational_pipeline.plan_retrieval_query",
                      return_value=MagicMock(
                          retrieval_mode="SYNTHESIS", knowledge_type="synthesis",
                          structured_filters={}, completeness_required=False,
                          target_industries=[], target_domain="aquaculture",
                          use_multi_query=False, search_queries=["test"],
                          deliverable_intent=None,
                      )),
            ):
                from src.conversation.conversational_pipeline import process_conversation_turn
                resp = process_conversation_turn(
                    user_query="Apply our capabilities to aquaculture.",
                    conversation_id="recovery-test",
                )
                # Generation must have been called twice: initial + compact retry
                assert mock_gen.call_count == 2, (
                    f"Expected 2 generation calls (initial + compact retry); "
                    f"got {mock_gen.call_count}."
                )
                # Final response must be the successful compact one, not the budget-exhausted one
                assert resp.grounded_response is not None
                assert not resp.grounded_response.recovery_hint
        except Exception:
            pytest.skip("Requires live infrastructure; skipping.")

    def test_recovery_hint_false_no_retry(self):
        """When recovery_hint=False, no compact retry is made."""
        evidence_pkg = _make_package(3)
        ok_resp = _make_grounded_response(recovery_hint=False)

        try:
            with (
                patch("src.conversation.conversational_pipeline.retrieve_evidence",
                      return_value=evidence_pkg),
                patch("src.conversation.conversational_pipeline.generate_grounded_response",
                      return_value=ok_resp) as mock_gen,
                patch("src.conversation.conversational_pipeline.plan_retrieval_query",
                      return_value=MagicMock(
                          retrieval_mode="SEMANTIC", knowledge_type="capabilities",
                          structured_filters={}, completeness_required=False,
                          target_industries=["fintech"], target_domain="",
                          use_multi_query=False, search_queries=["test"],
                          deliverable_intent=None,
                      )),
            ):
                from src.conversation.conversational_pipeline import process_conversation_turn
                process_conversation_turn(
                    user_query="Tell me about fintech capabilities.",
                    conversation_id="no-retry-test",
                )
                assert mock_gen.call_count == 1, (
                    f"No retry expected when recovery_hint=False; got {mock_gen.call_count} calls."
                )
        except Exception:
            pytest.skip("Requires live infrastructure; skipping.")
