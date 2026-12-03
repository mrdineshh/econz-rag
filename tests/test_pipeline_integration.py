"""
Integration controls for the redesigned pipeline: the one-switch profile (RAG_PROFILE) and its rollback, the earlier claim validator kept behind
CLAIM_VERIFY_MODE=legacy, the scripted discovery question that the natural style no longer adds, and the per-turn decision trace that makes a
silent override visible.
"""
from types import SimpleNamespace

import pytest

from src.config import cfg
from src.generation.response_models import EvidenceLevel, GeminiClaimOutput, GeminiResponseDraft, GeminiSectionOutput
from src.generation.response_validator import validate_response
from src.utils import stage_timing

PROFILED = ("SMART_RETRIEVAL", "ANSWER_STYLE", "CONTEXT_PACKING", "RELEVANCE_DIVERSITY", "CLAIM_VERIFY_SEMANTIC", "CLAIM_VERIFY_JUDGE", "CLAIM_VERIFY_MODE",
            "EXPANSION_FOR_ADJACENT", "EXPANSION_FOR_DELIVERABLES", "EXPANSION_MAX_ROUNDS", "MODEL_RETRIES")


@pytest.fixture
def clean_env(monkeypatch):
    for key in PROFILED + ("RAG_PROFILE", "ANSWER_DISCOVERY_QUESTION"):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


# ── the profile ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_legacy_profile_restores_the_earlier_behaviour_in_one_step(clean_env):
    clean_env.setenv("RAG_PROFILE", "legacy")
    assert cfg.RAG_PROFILE == "legacy"
    assert cfg.ANSWER_STYLE == "legacy" and cfg.CLAIM_VERIFY_MODE == "legacy"
    assert cfg.CONTEXT_PACKING == "legacy" and cfg.RELEVANCE_DIVERSITY == 0.0
    assert cfg.SMART_RETRIEVAL is False and cfg.EXPANSION_FOR_ADJACENT is False and cfg.EXPANSION_FOR_DELIVERABLES is False
    assert cfg.MODEL_RETRIES == 0 and cfg.ANSWER_DISCOVERY_QUESTION is True


def test_v2_profile_turns_the_whole_redesign_on_smart_retrieval_included(clean_env):
    clean_env.setenv("RAG_PROFILE", "v2")
    assert cfg.RAG_PROFILE == "v2" and cfg.SMART_RETRIEVAL is True
    assert cfg.ANSWER_STYLE == "natural" and cfg.CLAIM_VERIFY_MODE == "full" and cfg.CONTEXT_PACKING == "adaptive"
    assert cfg.ANSWER_DISCOVERY_QUESTION is False


def test_unset_profile_keeps_each_settings_own_default(clean_env):
    assert cfg.RAG_PROFILE == ""
    assert cfg.ANSWER_STYLE == "natural" and cfg.CLAIM_VERIFY_MODE == "full" and cfg.SMART_RETRIEVAL is False


def test_an_unknown_profile_is_ignored(clean_env):
    clean_env.setenv("RAG_PROFILE", "fastest")
    assert cfg.RAG_PROFILE == "" and cfg.ANSWER_STYLE == "natural"


def test_a_setting_named_explicitly_wins_over_the_profile(clean_env):
    clean_env.setenv("RAG_PROFILE", "legacy")
    clean_env.setenv("ANSWER_STYLE", "natural")
    clean_env.setenv("CLAIM_VERIFY_MODE", "full")
    clean_env.setenv("SMART_RETRIEVAL", "true")
    assert cfg.ANSWER_STYLE == "natural" and cfg.CLAIM_VERIFY_MODE == "full" and cfg.SMART_RETRIEVAL is True
    assert cfg.CONTEXT_PACKING == "legacy"             # the rest of the profile still applies


def test_the_flag_report_lists_the_active_profile_and_every_switch(clean_env):
    clean_env.setenv("RAG_PROFILE", "v2")
    flags = cfg.rag_flags()
    assert flags["RAG_PROFILE"] == "v2" and flags["ANSWER_STYLE"] == "natural"
    for name in ("SMART_RETRIEVAL", "CLAIM_VERIFY_MODE", "CONTEXT_PACKING", "ANSWER_DISCOVERY_QUESTION"):
        assert name in flags


# ── the scripted discovery question ──────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_scripted_discovery_question_follows_the_answer_style(clean_env):
    assert cfg.ANSWER_DISCOVERY_QUESTION is False
    clean_env.setenv("ANSWER_STYLE", "legacy")
    assert cfg.ANSWER_DISCOVERY_QUESTION is True


def test_the_discovery_question_can_be_switched_on_or_off_by_name(clean_env):
    clean_env.setenv("ANSWER_DISCOVERY_QUESTION", "true")
    assert cfg.ANSWER_DISCOVERY_QUESTION is True
    clean_env.setenv("ANSWER_STYLE", "legacy")
    clean_env.setenv("ANSWER_DISCOVERY_QUESTION", "false")
    assert cfg.ANSWER_DISCOVERY_QUESTION is False


def test_the_natural_prompt_never_offers_a_sales_next_step():
    from src.generation import prompt_builder_v2 as pb
    source = open(pb.__file__, encoding="utf-8-sig").read()
    assert "Never offer a meeting, demo, discovery session" in source


# ── the earlier validator, kept for rollback ─────────────────────────────────────────────────────────────────────────────────────────

def _chunk(cid, content):
    return SimpleNamespace(chunk_id=cid, content=content, document_title="", industry="", section="")


def _draft(text, level="FACT", ids=("M1",)):
    return GeminiResponseDraft(intent="FACTUAL_LOOKUP", sections=[GeminiSectionOutput(label="x", claims=[
        GeminiClaimOutput(text=text, level=EvidenceLevel(level), chunk_ids=list(ids))])])


MAINT = _chunk("M1", "Predictive maintenance sends an alert when equipment shows signs of failure. Teams monitor every machine on dashboards.")
PARAPHRASE = "Operators get a warning before a machine breaks down."


def test_the_legacy_validator_judges_a_fact_by_wording_so_a_paraphrase_is_demoted(clean_env):
    clean_env.setenv("CLAIM_VERIFY_MODE", "legacy")
    sections, result = validate_response(_draft(PARAPHRASE), SimpleNamespace(items=[MAINT]))
    assert sections[0].claims[0].level == EvidenceLevel.DERIVED and result.is_valid


def test_the_legacy_validator_keeps_a_fact_that_shares_its_words(clean_env):
    clean_env.setenv("CLAIM_VERIFY_MODE", "legacy")
    sections, _ = validate_response(_draft("Predictive maintenance sends an alert when equipment shows signs of failure."), SimpleNamespace(items=[MAINT]))
    assert sections[0].claims[0].level == EvidenceLevel.FACT


def test_the_legacy_validator_still_blocks_a_claim_that_cites_nothing_real(clean_env):
    clean_env.setenv("CLAIM_VERIFY_MODE", "legacy")
    sections, result = validate_response(_draft("It guarantees results.", ids=("ZZ",)), SimpleNamespace(items=[MAINT]))
    assert sections[0].claims[0].level == EvidenceLevel.UNSUPPORTED and not result.is_valid


# ── the decision trace ───────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_note_outside_a_turn_is_a_no_op():
    stage_timing.finish_trace()
    stage_timing.note("route", "grounded")             # must not raise


def test_decisions_are_recorded_for_the_turn_and_reported_in_its_summary():
    stage_timing.start_trace()
    stage_timing.note("route", "grounded")
    stage_timing.note("scope_gate", {"verdict": "DIRECT"})
    stage_timing.note("route", "retrieval")             # a later note for the same key replaces the earlier one
    summary = stage_timing.finish_trace()
    assert summary["decisions"] == {"route": "retrieval", "scope_gate": {"verdict": "DIRECT"}}


def test_the_summary_breaks_tokens_down_by_model_and_leaves_embeddings_out():
    stage_timing.start_trace()
    stage_timing.record_call("generate", 100, "model-a", "answer", tokens={"in": 1000, "out": 200, "cached": 50})
    stage_timing.record_call("generate", 40, "model-b", "judge", tokens={"in": 300, "out": 20})
    stage_timing.record_call("generate", 60, "model-a", "answer", tokens={"in": 500, "out": 100})
    stage_timing.record_call("embed", 10, "embed-model", "retrieve", tokens={"in": 99})
    summary = stage_timing.finish_trace()
    assert summary["by_model"]["model-a"] == {"n": 2, "tokens_in": 1500, "tokens_out": 300, "tokens_cached": 50}
    assert summary["by_model"]["model-b"]["n"] == 1 and "embed-model" not in summary["by_model"]
    assert summary["llm_calls"] == 3 and summary["embed_calls"] == 1


def test_a_new_turn_starts_with_no_decisions_of_the_last_one():
    stage_timing.start_trace(); stage_timing.note("route", "x"); stage_timing.finish_trace()
    stage_timing.start_trace()
    assert stage_timing.finish_trace()["decisions"] == {}
