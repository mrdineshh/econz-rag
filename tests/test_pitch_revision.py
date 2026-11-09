"""
tests/test_pitch_revision.py

Pitch revision / regeneration, the unsupported-figure guard, optional pitch sections, and
genuine model streaming for CHAT replies. Deterministic: the LLM call (`_gemini_json`) and the
Gemini streaming client are replaced with fakes; no network, DB or vector store is used.
"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from src.generation.content_agent import agent as agent_mod
from src.generation.content_agent.models import DeliverableType, GenerationView
from src.generation.content_agent.revision import (
    RevisionError,
    execute_revision,
    rebuild_generation_context,
)
from src.generation.content_agent.template_resolver import ResolvedTemplate
from src.generation.content_agent.validator import (
    DeliverableValidator,
    extract_figures,
    find_unsupported_figures,
)

CONTEXT_TEXT = (
    "Computer-vision inspection flags surface defects on the production line. "
    "Automated inspection gives consistent results between shifts. "
    "Rework and scrap are tracked in a quality dashboard."
)
GEN_VIEW = [GenerationView(text=CONTEXT_TEXT, knowledge_category="capabilities", doc_type="use-cases")]

CURRENT_PITCH = {
    "opening": "Quality escapes are costing your plant rework every week.",
    "positioning": "Econz can add computer-vision inspection to your line.",
    "discovery_questions": ["How are surface defects caught today?"],
    "value_proposition": "Consistent inspection between shifts and clearer quality reporting.",
    "objection_handling": ["We already inspect by hand - understood, vision adds a consistent second pair of eyes."],
    "differentiation": "Google Cloud Premier Partner.",
    "close": "Could we book a 30-minute discovery call?",
}


def _loader(chunk_ids, query):
    return GEN_VIEW, [], "Manufacturing"


@pytest.fixture(autouse=True)
def _no_template_lookup(monkeypatch):
    monkeypatch.setattr(
        "src.generation.content_agent.revision.TemplateResolver.resolve",
        lambda dtype, industry="": ResolvedTemplate(is_available=False),
    )


class FakeLLM:
    """Records every prompt and replays queued responses (dict -> JSON, Exception -> raised)."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, system_prompt, user_prompt):
        self.calls.append({"system": system_prompt, "user": user_prompt})
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return copy.deepcopy(nxt)


def _revise(instruction="Make it more persuasive", current=None, **kw):
    return execute_revision(
        action="revise", deliverable_type="PITCH", original_query="Prepare a pitch for plant managers",
        chunk_ids=["c1"], instruction=instruction, current_content=current or CURRENT_PITCH,
        context_loader=_loader, **kw,
    )


# ── 13: revision uses BOTH the current pitch and the instruction ──────────────

def test_revision_prompt_contains_current_pitch_and_instruction(monkeypatch):
    revised = {**CURRENT_PITCH, "opening": "A missed defect today is scrap tomorrow."}
    llm = FakeLLM(revised)
    monkeypatch.setattr(agent_mod, "_gemini_json", llm)

    out = _revise("Make the opening more engaging")

    prompt = llm.calls[0]["user"]
    assert "Make the opening more engaging" in prompt
    assert CURRENT_PITCH["opening"] in prompt and CURRENT_PITCH["close"] in prompt
    assert "Prepare a pitch for plant managers" in prompt            # original request is context
    assert CONTEXT_TEXT in prompt                                     # same grounded evidence
    assert out["content"]["opening"] == "A missed defect today is scrap tomorrow."
    assert out["content"] != CURRENT_PITCH                            # a genuine change was returned
    assert out["validation"]["status"] == "PASS"


# ── 16: duration / tone / audience / emphasis instructions all flow through ───

@pytest.mark.parametrize(
    "instruction",
    [
        "Shorten this to a 60-second pitch",
        "Make this pitch more persuasive and conversational",
        "Rewrite it for a manufacturing plant manager",
        "Focus on quality inspection rather than predictive maintenance",
        "Remove the objection-handling section",
    ],
)
def test_revision_instruction_types_reach_model_and_result_replaces_draft(monkeypatch, instruction):
    revised = {**CURRENT_PITCH, "close": f"Revised per: {instruction[:20]}"}
    if "objection" in instruction:
        revised["objection_handling"] = []
    llm = FakeLLM(revised)
    monkeypatch.setattr(agent_mod, "_gemini_json", llm)

    out = _revise(instruction)

    assert f"REVISION_INSTRUCTION: {instruction}" in llm.calls[0]["user"]
    assert "instruction wins" in llm.calls[0]["system"]               # instruction overrides the original request
    assert out["content"]["close"].startswith("Revised per")
    if "objection" in instruction:
        assert out["content"]["objection_handling"] == []             # optional section may be removed


# ── 14: failed revision raises and never yields content; input draft untouched ─

def test_failed_revision_keeps_previous_pitch(monkeypatch):
    before = copy.deepcopy(CURRENT_PITCH)
    monkeypatch.setattr(agent_mod, "_gemini_json", FakeLLM(RuntimeError("503"), RuntimeError("503")))
    with pytest.raises(RevisionError) as exc:
        _revise("Shorten this")
    assert "current draft was kept" in str(exc.value)
    assert CURRENT_PITCH == before


def test_invalid_revision_output_is_rejected_after_one_retry(monkeypatch):
    broken = {"opening": "Only an opening"}                            # fails the structure guard
    llm = FakeLLM(broken, broken)
    monkeypatch.setattr(agent_mod, "_gemini_json", llm)
    with pytest.raises(RevisionError) as exc:
        _revise("Shorten this")
    assert len(llm.calls) == 2                                         # exactly one retry
    assert exc.value.issues                                            # reasons are surfaced
    assert "CORRECTION REQUIRED" in llm.calls[1]["user"]


# ── 17: fabricated metrics / unsupported claims are not introduced ────────────

def test_fabricated_metric_is_caught_and_retried(monkeypatch):
    fabricated = {**CURRENT_PITCH, "value_proposition": "Cuts scrap by 45% in the first quarter."}
    clean = {**CURRENT_PITCH, "value_proposition": "Helps reduce scrap, to be quantified in a pilot."}
    llm = FakeLLM(fabricated, clean)
    monkeypatch.setattr(agent_mod, "_gemini_json", llm)

    out = _revise("Emphasise the savings")

    assert len(llm.calls) == 2
    assert "45%" in llm.calls[1]["user"]                               # retry tells the model what to remove
    assert "45%" not in json.dumps(out["content"])


def test_persistent_fabrication_fails_closed(monkeypatch):
    fabricated = {**CURRENT_PITCH, "value_proposition": "Delivers 3x ROI and $2M savings."}
    monkeypatch.setattr(agent_mod, "_gemini_json", FakeLLM(fabricated, fabricated))
    with pytest.raises(RevisionError) as exc:
        _revise("Add ROI numbers")
    assert any("Unsupported figure" in i for i in exc.value.issues)


def test_figures_already_in_evidence_or_current_pitch_are_allowed(monkeypatch):
    view = [GenerationView(text="Defect escapes fell 30% at one site.", knowledge_category="use_cases")]
    pitch = {**CURRENT_PITCH, "value_proposition": "Fell 30% at one site; plan for a 2x faster review."}
    llm = FakeLLM({**pitch, "close": "Shall we talk next week?"})
    monkeypatch.setattr(agent_mod, "_gemini_json", llm)
    out = execute_revision(
        action="revise", deliverable_type="PITCH", original_query="q", chunk_ids=["c"],
        instruction="Keep it, but change the close", current_content=pitch,
        context_loader=lambda ids, q: (view, [], "Manufacturing"),
    )
    assert out["content"]["close"] == "Shall we talk next week?"


def test_figure_extraction_and_guard():
    assert extract_figures("up to 40 % less, $1,200 and 3x, 99.9 percent") == ["40%", "$1200", "3x", "99.9%"]
    assert extract_figures("24x7 support and 5 sites") == []
    content = {"a": "cuts cost 40%", "b": ["saves $5M"]}
    assert find_unsupported_figures(content, "baseline 40% noted") == ["$5m"]


def test_pitch_validator_figure_check_is_opt_in():
    content = {**CURRENT_PITCH, "value_proposition": "Cuts waste by 60%."}
    assert DeliverableValidator.validate(DeliverableType.PITCH, content).passed       # existing behaviour
    res = DeliverableValidator.validate(DeliverableType.PITCH, content, grounding_text="no numbers here")
    assert not res.passed and "60%" in " ".join(res.issues)


# ── Fix C: optional sections, other deliverable types unaffected ──────────────

def test_pitch_without_objection_handling_is_valid_but_core_sections_are_required():
    no_obj = {k: v for k, v in CURRENT_PITCH.items() if k != "objection_handling"}
    assert DeliverableValidator.validate(DeliverableType.PITCH, no_obj).passed
    assert DeliverableValidator.validate(DeliverableType.PITCH, {**CURRENT_PITCH, "objection_handling": []}).passed
    no_close = {k: v for k, v in CURRENT_PITCH.items() if k != "close"}
    assert not DeliverableValidator.validate(DeliverableType.PITCH, no_close).passed
    assert not DeliverableValidator.validate(DeliverableType.PITCH, {**CURRENT_PITCH, "discovery_questions": []}).passed


def test_pitch_prompt_is_not_tied_to_one_industry_and_forbids_invention():
    prompt = agent_mod._PITCH_SYSTEM.lower()
    for token in ("manufactur", "predictive maintenance", "healthcare", "bfsi"):
        assert token not in prompt
    assert "never invent" in prompt and "pilot" in prompt
    assert "similar client" not in prompt                              # the old fabrication-inviting line


def test_unsupported_deliverable_types_are_rejected_not_broken():
    for dtype in ("TABLE", "NONE", "", "SPREADSHEET"):       # email / document / presentation are supported now
        with pytest.raises(RevisionError):
            execute_revision(action="revise", deliverable_type=dtype, original_query="q", chunk_ids=["c"],
                             instruction="x", current_content={"a": 1}, context_loader=_loader)
    # and the generic EMAIL validation path is untouched
    email = {"subject": "S", "greeting": "Hi", "body": "B", "cta": "C", "sign_off": "Bye"}
    assert DeliverableValidator.validate(DeliverableType.EMAIL, email).passed


def test_revise_requires_instruction_and_current_draft():
    with pytest.raises(RevisionError):
        _revise("   ")
    with pytest.raises(RevisionError):
        execute_revision(action="revise", deliverable_type="PITCH", original_query="q", chunk_ids=["c"],
                         instruction="x", current_content={}, context_loader=_loader)


def test_missing_evidence_blocks_revision_instead_of_ungrounded_output():
    with pytest.raises(RevisionError) as exc:
        execute_revision(action="revise", deliverable_type="PITCH", original_query="q", chunk_ids=[],
                         instruction="x", current_content=CURRENT_PITCH,
                         context_loader=lambda ids, q: ([], [], ""))
    assert "no longer available" in str(exc.value)


# ── 15: regeneration uses the ORIGINAL request, not the generated answer ──────

def test_regeneration_uses_original_request_not_previous_output(monkeypatch):
    fresh = {**CURRENT_PITCH, "opening": "A brand new opening for plant leaders."}
    llm = FakeLLM(fresh)
    monkeypatch.setattr(agent_mod, "_gemini_json", llm)

    out = execute_revision(
        action="regenerate", deliverable_type="PITCH",
        original_query="Prepare a 60-second sales pitch for quality inspection",
        chunk_ids=["c1"], context_loader=_loader,
        # a stale draft and instruction must be ignored by regenerate
        instruction="IGNORED INSTRUCTION", current_content=CURRENT_PITCH,
    )

    prompt = llm.calls[0]["user"]
    assert "Write a sales pitch for: Prepare a 60-second sales pitch for quality inspection" in prompt
    assert CURRENT_PITCH["opening"] not in prompt and "IGNORED INSTRUCTION" not in prompt
    assert out["content"]["opening"] == "A brand new opening for plant leaders."


# ── rebuild_generation_context: ids in, authoritative text out ────────────────

def test_rebuild_context_hydrates_by_chunk_id_in_order(monkeypatch):
    texts = {
        "a": "Vision cameras inspect each unit for surface scratches.",
        "b": "Quality dashboards report scrap and rework by shift.",
    }
    rows = {
        cid: {"chunk_id": cid, "document_id": f"d_{cid}", "content": text,
              "industry": "Manufacturing", "doc_type": "use-cases", "section": "Outcomes",
              "section_heading_original": "Outcomes", "document_title": f"T {cid}"}
        for cid, text in texts.items()
    }
    seen = {}

    def fake_hydrate(conn, ids):
        seen["ids"] = list(ids)
        return rows

    monkeypatch.setattr("src.retrieval.postgres_retriever.hydrate_chunks_from_postgres", fake_hydrate)
    monkeypatch.setattr("src.utils.db.get_db_connection", lambda: SimpleNamespace(close=lambda: None))

    gen, lineage, industry = rebuild_generation_context(["a", "b", "a", ""], "q")

    assert seen["ids"] == ["a", "b"]                                   # de-duplicated, order kept
    assert [l.chunk_id for l in lineage] == ["a", "b"]
    assert {g.text for g in gen} == set(texts.values())                # text comes from the store
    assert industry == "Manufacturing"


# ── CHAT replies stream from the model, token by token ────────────────────────

class _FakeModels:
    def __init__(self, chunks, fail_after=None):
        self.chunks, self.fail_after = chunks, fail_after

    def generate_content_stream(self, **kwargs):
        for i, c in enumerate(self.chunks):
            if self.fail_after is not None and i == self.fail_after:
                raise ConnectionError("stream dropped")
            yield SimpleNamespace(text=c)

    def generate_content(self, **kwargs):          # must not be used when streaming
        raise AssertionError("blocking call used while streaming")


def _patch_genai(monkeypatch, models):
    # the pipeline now reuses the process-wide cached client, so that is what gets replaced
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: SimpleNamespace(models=models))
    monkeypatch.setenv("GEMINI_API_KEY", "test")


def test_chat_response_forwards_each_fragment_in_order(monkeypatch):
    from src.generation.grounded_generation_pipeline import _chat_response

    _patch_genai(monkeypatch, _FakeModels(["Hel", "lo ", "wor", "ld!"]))
    got = []
    resp = _chat_response("hi", "m", on_delta=got.append)
    assert got == ["Hel", "lo ", "wor", "ld!"]
    assert resp.sections[0].claims[0].text == "Hello world!"           # nothing lost / duplicated


def test_chat_stream_cancellation_stops_generation(monkeypatch):
    import threading
    from src.generation.grounded_generation_pipeline import GenerationCancelled, _chat_response

    _patch_genai(monkeypatch, _FakeModels(["a ", "b ", "c "]))
    cancel, got = threading.Event(), []

    def on_delta(t):
        got.append(t)
        cancel.set()

    with pytest.raises(GenerationCancelled):
        _chat_response("hi", "m", on_delta=on_delta, cancel_event=cancel)
    assert got == ["a "]


def test_chat_stream_failure_after_partial_text_is_not_masked(monkeypatch):
    from src.generation.grounded_generation_pipeline import _chat_response

    _patch_genai(monkeypatch, _FakeModels(["Partial ", "reply"], fail_after=1))
    got = []
    with pytest.raises(ConnectionError):
        _chat_response("hi", "m", on_delta=got.append)
    assert got == ["Partial "]


def test_chat_without_stream_callback_still_uses_blocking_call(monkeypatch):
    from src.generation.grounded_generation_pipeline import _chat_response

    class Blocking:
        def generate_content(self, **kw):
            return SimpleNamespace(text="  plain reply ")

        def generate_content_stream(self, **kw):
            raise AssertionError("stream used without a callback")

    _patch_genai(monkeypatch, Blocking())
    assert _chat_response("hi", "m").sections[0].claims[0].text == "plain reply"

def test_rebuild_context_fails_when_any_evidence_is_missing(monkeypatch):
    """A revision must not quietly continue on a subset of the original evidence."""
    row = {"chunk_id": "a", "document_id": "d", "content": "Vision cameras inspect each unit.",
           "industry": "Manufacturing", "doc_type": "use-cases", "section": "S",
           "section_heading_original": "S", "document_title": "T"}
    monkeypatch.setattr("src.retrieval.postgres_retriever.hydrate_chunks_from_postgres", lambda conn, ids: {"a": row})
    monkeypatch.setattr("src.utils.db.get_db_connection", lambda: SimpleNamespace(close=lambda: None))
    with pytest.raises(RevisionError) as exc:
        rebuild_generation_context(["a", "gone"], "q")
    assert "no longer available" in str(exc.value)


def test_cancel_stops_revision_before_any_model_call(monkeypatch):
    import threading
    from src.generation.grounded_generation_pipeline import GenerationCancelled
    llm = FakeLLM(CURRENT_PITCH)
    monkeypatch.setattr(agent_mod, "_gemini_json", llm)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(GenerationCancelled):
        _revise("Shorten this", cancel_event=cancel)
    assert llm.calls == []


@pytest.mark.parametrize("dtype", ["EMAIL", "ONE_PAGER", "DOCUMENT", "PRESENTATION"])
def test_figure_guard_runs_for_every_generated_deliverable_type(monkeypatch, dtype):
    """Invented numbers are rejected for all types, not just pitches."""
    from src.generation.content_agent.agent import ContentAgent
    seen = {}

    def fake_retry(deliverable_type, fn, args, industry, **kw):
        seen["grounding"] = kw.get("grounding_text")
        return {}, SimpleNamespace(status="FAIL", issues=["x"])

    monkeypatch.setattr(agent_mod, "_generate_with_retry", fake_retry)
    dt = getattr(DeliverableType, dtype)
    ContentAgent.generate(dt, GEN_VIEW, [], ResolvedTemplate(is_available=False), "q", "Manufacturing")
    assert seen["grounding"] is not None and "q" in seen["grounding"]


def test_presentation_prompt_has_no_copyable_sample_metrics():
    prompt = agent_mod._build_presentation_system_prompt(ResolvedTemplate(is_available=False), 5)
    for sample in ("99.4%", "50%", "HIPAA", "Inpatient", "2026"):
        assert sample not in prompt
    assert "ONLY if it appears in the knowledge context" in prompt