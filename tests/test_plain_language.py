"""
tests/test_plain_language.py

Sales people read the answers. A "Solution" must say what the customer's people get, not which cloud services do what. The guard
rewrites a Solution-type line that names tools; it never changes evidence levels or citations, never adds a fact, and stays out of
the way when the user asked how it works technically.
"""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.generation import plain_language as pl
from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedSection

TOOLY = "Solution: Econz proposes using Pub/Sub and Dataflow to ingest device telemetry at scale. Vertex AI models flag anomalous readings. BigQuery retains longitudinal data."
PLAIN = "Solution: Care teams are alerted early to unusual patient readings and can see each patient's trend over time."


def _sections(*texts, level=EvidenceLevel.FACT):
    return [GroundedSection(label="Remote monitoring", claims=[CitedClaim(text=t, level=level, chunk_ids=["c1", "c2"]) for t in texts])]


def _fake(lines):
    return SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: SimpleNamespace(text=json.dumps({"lines": lines}))))


def _run(sections, lines, query="tell me about remote patient monitoring"):
    with patch("src.utils.gemini_client.get_gemini_client", return_value=_fake(lines)):
        return pl.plain_language_pass(sections, query)


# ── what is flagged ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    TOOLY,
    "Solution: Device telemetry is ingested at scale using Pub/Sub, with Vertex AI models identifying anomalous readings.",
    "Capability: Document AI reads each invoice and BigQuery stores the results.",
    "How it works: Data is ingested through a streaming pipeline into the warehouse.",
    "What it takes: A Cloud Run service and Pub/Sub topics.",
    "Solution: An LLM and a vector database answer questions from your documents."])
def test_a_line_that_names_tools_or_describes_the_plumbing_is_flagged(text):
    assert pl.needs_plain_language(text)


@pytest.mark.parametrize("text", [
    "Solution: Device telemetry is ingested at scale and unusual readings are flagged for care teams.",      # one plumbing word is enough
    "Predictive models are built on Vertex AI, using de-identified clinical data from BigQuery.",            # an unlabelled bullet too
    "Data is ingested continuously from the devices."])
def test_one_plumbing_word_or_an_unlabelled_bullet_is_also_flagged(text):
    assert pl.needs_plain_language(text)


@pytest.mark.parametrize("text", [
    "Solution: Econz has built an assistant that answers claims questions.",
    "Solution: We offer a fraud alert triage service for banks.",
    "Solution: This solution is a monitoring service for patients.",
    "Solution: The platform provides alerts for care teams.",
    "Solution: There is a use case for flagging risky orders.",
    "Econz offers a tool that summarises contracts."])
def test_a_line_that_lists_what_we_have_instead_of_selling_it_is_flagged(text):
    assert pl.needs_plain_language(text)
    assert pl.needs_plain_language(text, tools_only=True)          # also inside a list of one-line use cases


def test_the_selling_voice_is_rewritten_and_an_inventory_rewrite_is_refused():
    original = "Solution: Econz has built an assistant that answers claims questions."
    sections = _sections(original)
    assert _run(sections, ["Solution: Your claims team gets answers to policy questions in seconds, so customers wait less."]) == 1
    assert sections[0].claims[0].text.startswith("Solution: Your claims team")
    sections = _sections(original)
    assert _run(sections, ["Solution: Econz offers an assistant for claims teams."]) == 0 and sections[0].claims[0].text == original


def test_an_outcome_is_flagged_only_for_its_voice_and_rewritten_with_its_label():
    assert pl.needs_plain_language("Outcome: This solution helps fraud analysts understand alerts.")
    assert pl.needs_plain_language("Solution: It helps banks investigate suspicious transactions.")
    assert not pl.needs_plain_language("Outcome: Fraud analysts review the riskiest alerts first.")
    assert not pl.needs_plain_language("Outcome: Earlier intervention for patients at risk, on Vertex AI.")   # tools in an Outcome stay alone
    original = "Outcome: This approach supports earlier intervention for patients at risk."
    sections = _sections(original)
    assert _run(sections, ["Care teams step in earlier for patients at risk."]) == 1               # the label is put back
    assert sections[0].claims[0].text == "Outcome: Care teams step in earlier for patients at risk."
    sections = _sections(original)
    assert _run(sections, ["Outcome: This approach helps care teams step in earlier."]) == 0        # still inventory-style: refused
    assert sections[0].claims[0].text == original


def test_a_customer_focused_line_is_not_flagged():
    assert not pl.needs_plain_language("Solution: Your claims team gets answers to policy questions in seconds.")
    assert not pl.needs_plain_language("Solution: Econz's Gemini Enterprise gives every employee a work assistant.")   # a product name is fine


def test_a_one_line_list_is_flagged_only_for_named_tools():
    ingest = "Supports earlier intervention for at-risk patients by ingesting continuous data streams."
    tools = "Predicts readmission risk with models on Vertex AI."
    assert pl._is_one_line_list(_sections(ingest, tools)) and not pl._is_one_line_list(_sections("Challenge: x.", ingest))
    assert not pl.needs_plain_language(ingest, tools_only=True) and pl.needs_plain_language(tools, tools_only=True)
    assert pl.needs_plain_language(ingest)                                                   # outside a list the plumbing counts


def test_an_unlabelled_bullet_is_rewritten_and_stays_unlabelled():
    original = "Predictive models are built on Vertex AI, using de-identified clinical data from BigQuery."
    sections = _sections(original)
    assert _run(sections, ["Care teams see which patients are most likely to be readmitted."]) == 1
    assert sections[0].claims[0].text == "Care teams see which patients are most likely to be readmitted."
    sections = _sections(original)
    assert _run(sections, ["Solution: Care teams see which patients are most likely to be readmitted."]) == 0       # must not gain a label


@pytest.mark.parametrize("text", [
    PLAIN, "Challenge: Legacy systems struggle to ingest data in near real time.",        # a challenge is not the solution
    "Outcome: Earlier intervention for patients at risk, on Vertex AI.",                  # only Solution-type lines
    "Solution: Gemini Enterprise gives every employee a work assistant.",                 # an Econz/Google offering a salesperson sells
    "Solution: Fraud analysts see why each alert was raised and which to review first.", "", None])
def test_plain_lines_and_other_labels_are_left_alone(text):
    assert not pl.needs_plain_language(text)


@pytest.mark.parametrize("query,technical", [
    ("what is the architecture of the fraud solution", True), ("how does it work", True), ("which services does it use", True),
    ("what is the tech stack", True), ("how is it built on Google Cloud", True), ("explain the data flow", True),
    ("tell me about remote patient monitoring data pipelines", False), ("which agent helps with fraud alert investigation in banks", False),
    ("explain it in more detail", False), ("", False)])
def test_a_technical_question_is_recognised(query, technical):
    assert pl.is_technical_ask(query) is technical


# ── the rewrite ───────────────────────────────────────────────────────────────

def test_a_flagged_line_is_rewritten_and_nothing_else_about_it_changes():
    sections = _sections("Challenge: Data streams overwhelm legacy systems.", TOOLY, "Outcome: Earlier intervention.", level=EvidenceLevel.DERIVED)
    assert _run(sections, [PLAIN]) == 1
    texts = [c.text for c in sections[0].claims]
    assert texts == ["Challenge: Data streams overwhelm legacy systems.", PLAIN, "Outcome: Earlier intervention."]
    assert all(c.level == EvidenceLevel.DERIVED and c.chunk_ids == ["c1", "c2"] for c in sections[0].claims)     # evidence untouched


def test_several_flagged_lines_go_in_one_call():
    calls = []
    fake = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: calls.append(kw) or SimpleNamespace(
        text=json.dumps({"lines": ["Solution: Care teams see alerts early.", "How it works: Nurses get an alert and check on the patient."]}))))
    sections = _sections(TOOLY, "How it works: Data is ingested through a streaming pipeline.")
    with patch("src.utils.gemini_client.get_gemini_client", return_value=fake):
        assert pl.plain_language_pass(sections, "tell me more") == 2
    assert len(calls) == 1


def test_nothing_flagged_means_no_model_call():
    calls = []
    fake = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: calls.append(kw)))
    with patch("src.utils.gemini_client.get_gemini_client", return_value=fake):
        assert pl.plain_language_pass(_sections(PLAIN, "Outcome: Faster work."), "q") == 0
    assert calls == []


# ── a rewrite is accepted only if it is safe ──────────────────────────────────

def test_a_label_the_model_left_off_is_put_back():
    sections = _sections(TOOLY)
    assert _run(sections, ["Care teams are alerted early to unusual patient readings."]) == 1
    assert sections[0].claims[0].text == "Solution: Care teams are alerted early to unusual patient readings."


@pytest.mark.parametrize("bad", [
    "Solution: Care teams are alerted early using Vertex AI.",                              # still names a tool
    "Solution: Care teams are alerted 30% earlier to unusual patient readings.",              # a figure that was not there
    "Solution: " + "Care teams are alerted early. " * 20,                                       # far too long
    "Challenge: Care teams are alerted early."])                                              # a different label
def test_an_unsafe_rewrite_is_dropped_and_the_original_kept(bad):
    sections = _sections(TOOLY)
    assert _run(sections, [bad]) == 0 and sections[0].claims[0].text == TOOLY


def test_a_figure_already_in_the_line_may_stay():
    original = "Solution: Pub/Sub and Dataflow process 10,000 readings per second for care teams."
    sections = _sections(original)
    assert _run(sections, ["Solution: Care teams keep up with 10,000 readings per second."]) == 1


def test_a_wrong_number_of_lines_or_a_bad_reply_changes_nothing():
    sections = _sections(TOOLY)
    assert _run(sections, [PLAIN, PLAIN]) == 0 and sections[0].claims[0].text == TOOLY
    boom = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: (_ for _ in ()).throw(RuntimeError("api down"))))
    with patch("src.utils.gemini_client.get_gemini_client", return_value=boom):
        assert pl.plain_language_pass(sections, "q") == 0
    junk = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: SimpleNamespace(text="not json")))
    with patch("src.utils.gemini_client.get_gemini_client", return_value=junk):
        assert pl.plain_language_pass(sections, "q") == 0
    assert sections[0].claims[0].text == TOOLY


# ── when it stays out of the way ──────────────────────────────────────────────

def test_a_technical_question_keeps_the_technical_answer():
    sections = _sections(TOOLY)
    assert _run(sections, [PLAIN], query="what is the architecture of remote patient monitoring") == 0
    assert sections[0].claims[0].text == TOOLY


def test_it_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("PLAIN_LANGUAGE_GUARD", "false")
    sections = _sections(TOOLY)
    assert _run(sections, [PLAIN]) == 0 and sections[0].claims[0].text == TOOLY
