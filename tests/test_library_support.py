"""
tests/test_library_support.py

The guard against inventing use cases must not depend on the model's own DERIVED labels: they move from run to run, and the same real list of
healthcare use cases was refused as "composed" in about 3 runs in 10 (measured on the real library). It judges by how well the answer's claims
are backed by the library text they cite: real library lists measured 0.66 - 0.73, an invented use case 0.14 - 0.15.
"""
from types import SimpleNamespace

import pytest

from src.config import cfg
from src.generation.library_support import answer_support, claim_support
from src.generation.render_markdown import is_generated_use_case
from src.generation.scope_gate import ScopeVerdict
from tests.test_capability_ideas import _library_answer, _turn
from tests.test_no_use_case_creation import ScopeVerdict as _SV  # noqa: F401  (the fixtures' own import)

CHUNK = SimpleNamespace(chunk_id="C1", content=(
    "Clinical documentation: the assistant processes visit transcripts and structured encounter data to generate draft clinical notes, reducing "
    "the time clinicians spend on documentation. Claims processing: extracts and validates claims data, flagging exceptions for human review."))
OTHER = SimpleNamespace(chunk_id="C2", content="Cloud data platform for retail demand forecasting and inventory optimisation.")


def _answer(*lines, levels=None):
    """lines: (text, chunk_ids) pairs, as one section."""
    claims = [SimpleNamespace(text=t, chunk_ids=ids, level=SimpleNamespace(value=(levels or {}).get(t, "FACT"))) for t, ids in lines]
    return [SimpleNamespace(label="Use case", claims=claims)]


# ── the measurement ───────────────────────────────────────────────────────────

def test_a_claim_that_says_what_its_source_says_is_well_supported():
    paraphrase = "Generates draft clinical notes from visit transcripts, reducing the time clinicians spend on documentation."
    assert claim_support(paraphrase, CHUNK.content) >= 0.7


def test_a_claim_about_something_else_is_not_supported_by_that_source():
    invented = "Chatbots answer common emergency department questions, cutting waiting times."
    assert claim_support(invented, CHUNK.content) < 0.3


def test_a_claim_that_cites_nothing_counts_as_zero():
    assert claim_support("Generates draft clinical notes.", "") == 0.0
    assert answer_support(_answer(("Generates draft clinical notes from visit transcripts.", [])), [CHUNK]) == 0.0


def test_the_label_is_not_counted_as_a_word():
    assert claim_support("Solution: Generates draft clinical notes", CHUNK.content) == claim_support("Generates draft clinical notes", CHUNK.content)


def test_next_steps_and_notes_are_not_part_of_the_measurement():
    only_a_next_step = _answer(("Next step: pilot it with one clinic.", []))
    assert answer_support(only_a_next_step, [CHUNK]) is None
    mixed = _answer(("Generates draft clinical notes from visit transcripts.", ["C1"]), ("Next step: pilot it with one clinic.", []))
    assert answer_support(mixed, [CHUNK]) >= 0.7                                  # the next step did not drag it down


def test_support_is_the_average_over_the_claims():
    good = "Generates draft clinical notes from visit transcripts."
    bad = "Quantum blockchain drones deliver pizza."
    avg = answer_support(_answer((good, ["C1"]), (bad, ["C1"])), [CHUNK])
    assert 0.3 < avg < 0.7


def test_a_claim_is_measured_against_the_chunks_it_cites_not_every_chunk():
    line = "Generates draft clinical notes from visit transcripts."
    assert answer_support(_answer((line, ["C2"])), [CHUNK, OTHER]) < 0.2          # cites the retail chunk: not backed by it
    assert answer_support(_answer((line, ["C1"])), [CHUNK, OTHER]) >= 0.7
    assert answer_support(_answer((line, ["unknown-id"])), [CHUNK]) == 0.0
    assert answer_support([], [CHUNK]) is None


# ── what counts as composed ───────────────────────────────────────────────────

def _g(intent, support=None, levels=("FACT",)):
    claims = [SimpleNamespace(text="x", chunk_ids=["C1"], level=SimpleNamespace(value=v)) for v in levels]
    return SimpleNamespace(intent=intent, out_of_scope=False, generated=None, library_support=support, sections=[SimpleNamespace(claims=claims)])


def test_the_exact_failure_a_real_list_the_model_labelled_mostly_derived_is_not_composed():
    # measured: 8 claims, 4 labelled DERIVED, but 0.73 of their words are in the library text they cite
    assert not is_generated_use_case(_g("USE_CASE_DISCOVERY", support=0.73, levels=("DERIVED",) * 4 + ("FACT",) * 4))
    assert not is_generated_use_case(_g("USE_CASE_DISCOVERY", support=0.66, levels=("DERIVED",) * 7 + ("FACT",)))


def test_an_invented_use_case_is_composed_however_the_model_labelled_it():
    assert is_generated_use_case(_g("FACTUAL_LOOKUP", support=0.15, levels=("FACT",) * 8))             # labelled FACT, but not backed by the library
    assert is_generated_use_case(_g("USE_CASE_DISCOVERY", support=0.14, levels=("DERIVED", "FACT")))


def test_the_threshold_sits_between_the_two_measured_groups(legacy_style, monkeypatch):
    assert 0.15 < cfg.LIBRARY_SUPPORT_MIN < 0.66
    assert is_generated_use_case(_g("FACTUAL_LOOKUP", support=0.39)) and not is_generated_use_case(_g("FACTUAL_LOOKUP", support=0.41))
    monkeypatch.setenv("LIBRARY_SUPPORT_MIN", "0.8")
    assert is_generated_use_case(_g("FACTUAL_LOOKUP", support=0.7))                                    # tunable
    monkeypatch.setenv("LIBRARY_SUPPORT_MIN", "oops")
    assert cfg.LIBRARY_SUPPORT_MIN == 0.4


@pytest.mark.parametrize("intent", ["CROSS_DOMAIN_SYNTHESIS", "CAPABILITY_COMBINATION", "CAPABILITY_IDEAS"])
def test_a_synthesis_or_ideas_intent_is_still_composed_even_when_well_supported(intent):
    assert is_generated_use_case(_g(intent, support=0.9))


def test_an_answer_with_no_measurement_falls_back_to_the_old_rule():
    assert is_generated_use_case(_g("FACTUAL_LOOKUP", support=None, levels=("DERIVED", "DERIVED", "FACT")))
    assert not is_generated_use_case(_g("FACTUAL_LOOKUP", support=None, levels=("FACT", "FACT", "DERIVED")))


def test_a_rework_keeps_the_status_of_the_answer_it_reworks():
    g = _g("FACTUAL_LOOKUP", support=0.1)
    g.generated = False
    assert not is_generated_use_case(g)


# ── in the pipeline ───────────────────────────────────────────────────────────

def test_a_real_list_with_many_derived_labels_is_shown_not_refused(monkeypatch):
    answer = _library_answer(["CLD-1"], levels=("DERIVED", "DERIVED", "DERIVED", "FACT")).model_copy(update={"library_support": 0.72})
    resp, _, _ = _turn(monkeypatch, ScopeVerdict("COVERED", relevant_doc_ids=["CLD-002"]), None, answer=answer)
    g = resp.grounded_response
    assert not g.out_of_scope and g.intent == "USE_CASE_DISCOVERY"             # before: refused as "mostly reasoned"


def test_an_unsupported_answer_is_refused_even_when_every_claim_is_labelled_fact(monkeypatch):
    answer = _library_answer(["CLD-1"], levels=("FACT", "FACT", "FACT", "FACT")).model_copy(update={"library_support": 0.12})
    resp, _, _ = _turn(monkeypatch, ScopeVerdict("COVERED", relevant_doc_ids=["CLD-002"]), None, answer=answer)
    assert resp.grounded_response.out_of_scope


def test_the_support_is_measured_in_the_real_generation_path():
    """generate_grounded_response measures it before the lines are reworded, and stores it on the answer."""
    import inspect
    from src.generation import grounded_generation_pipeline as gp
    source = inspect.getsource(gp.generate_grounded_response)
    assert source.index("answer_support(") < source.index("plain_language_pass(") and "library_support=_library_support" in source


# ── one more try before a refusal ─────────────────────────────────────────────

def _turn_with_answers(monkeypatch, answers, message="show me cloud migration use cases"):
    """One turn where the writer gives these answers in turn. Returns (response, how many times the answer was written)."""
    from unittest.mock import patch
    from src.conversation import query_understanding_agent as qua
    from src.conversation.conversation_store import InMemoryConversationStore
    from tests.test_capability_ideas import _item, _package
    library = _package([_item("CLD-1", "CLD-002", "Cloud migration")])
    given = list(answers)
    calls = []

    def understand(q, history=None, prior=""):
        return qua.QueryUnderstandingResult(
            category=qua.QueryCategory.RAG_QUERY, standalone_query=q, deliverable_type="", deliverable_types=[],
            chat_response="", active_industries=[], resolved_reference="", confidence=0.5, source="test", rationale="")

    def generate(query, evidence_package, **kw):
        calls.append(1)
        return given.pop(0)

    with (
        patch("src.conversation.conversational_pipeline.understand_query", understand),
        patch("src.conversation.conversational_pipeline.retrieve_evidence", return_value=library),
        patch("src.conversation.conversational_pipeline.retrieve_evidence_multi_query", return_value=library),
        patch("src.conversation.conversational_pipeline.generate_grounded_response", side_effect=generate),
        patch("src.conversation.conversational_pipeline.check_scope", return_value=ScopeVerdict("COVERED", relevant_doc_ids=["CLD-002"])),
    ):
        from src.conversation.conversational_pipeline import process_conversation_turn
        resp = process_conversation_turn(message, "conv-retry", store=InMemoryConversationStore())
    return resp, len(calls)


def _weak():
    return _library_answer(["CLD-1"], levels=("DERIVED",) * 4).model_copy(update={"library_support": 0.12})


def _strong():
    return _library_answer(["CLD-1"], levels=("FACT", "FACT")).model_copy(update={"library_support": 0.72})


def test_a_bad_first_sample_is_written_again_and_the_good_one_is_shown(monkeypatch, legacy_style):
    """Seen live: the welcome-card question was refused once as 'composed' while the same question passed every time locally."""
    resp, written = _turn_with_answers(monkeypatch, [_weak(), _strong()])
    assert written == 2 and not resp.grounded_response.out_of_scope


def test_an_answer_that_is_composed_both_times_is_still_refused(monkeypatch, legacy_style):
    resp, written = _turn_with_answers(monkeypatch, [_weak(), _weak()])
    assert written == 2 and resp.grounded_response.out_of_scope                       # invented use cases still stop


def test_a_good_answer_is_written_once(monkeypatch):
    resp, written = _turn_with_answers(monkeypatch, [_strong()])
    assert written == 1 and not resp.grounded_response.out_of_scope


def test_a_request_that_is_composed_by_its_kind_is_not_retried(monkeypatch):
    weak_synthesis = _weak().model_copy(update={"intent": "CROSS_DOMAIN_SYNTHESIS"})
    resp, written = _turn_with_answers(monkeypatch, [weak_synthesis])
    assert written == 1 and resp.grounded_response.out_of_scope                       # a second sample would be composed again


def test_a_failed_second_try_keeps_the_refusal_and_never_breaks_the_turn(monkeypatch, legacy_style):
    from unittest.mock import patch
    calls = []

    def boom(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            return _weak()
        raise RuntimeError("model down")
    from src.conversation import query_understanding_agent as qua
    from src.conversation.conversation_store import InMemoryConversationStore
    from tests.test_capability_ideas import _item, _package
    with (
        patch("src.conversation.conversational_pipeline.understand_query", lambda q, history=None, prior="": qua.QueryUnderstandingResult(
            category=qua.QueryCategory.RAG_QUERY, standalone_query=q, deliverable_type="", deliverable_types=[], chat_response="",
            active_industries=[], resolved_reference="", confidence=0.5, source="test", rationale="")),
        patch("src.conversation.conversational_pipeline.retrieve_evidence", return_value=_package([_item("CLD-1", "CLD-002", "Cloud migration")])),
        patch("src.conversation.conversational_pipeline.retrieve_evidence_multi_query", return_value=_package([_item("CLD-1", "CLD-002", "Cloud migration")])),
        patch("src.conversation.conversational_pipeline.generate_grounded_response", side_effect=boom),
        patch("src.conversation.conversational_pipeline.check_scope", return_value=ScopeVerdict("COVERED", relevant_doc_ids=["CLD-002"])),
    ):
        from src.conversation.conversational_pipeline import process_conversation_turn
        resp = process_conversation_turn("show me cloud migration use cases", "c", store=InMemoryConversationStore())
    assert len(calls) == 2 and resp.grounded_response.out_of_scope
