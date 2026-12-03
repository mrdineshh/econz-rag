"""
Claim-level evidence verification (src/generation/claim_verifier.py) and how the response validator, the library-support measure and the copy
guard use it.

The conflict this removes: the copy guard asks the writer to put the source in its own words, and the checks after it counted the words a
claim shares with its source, so the more faithfully the writer paraphrased, the lower the "support" (a real answer was refused as composed,
a FACT demoted). Support is now judged by meaning against ALL the chunks a claim cites; figures, names, certifications and guarantees are
checked exactly; a claim that says the opposite of its source is blocked.

The embedding service and the judge model are faked here (a synonym-dictionary "embedding" and scripted verdicts), so the tests check the
LOGIC and need no network. How well the real models separate the cases was measured on real library chunks (see the thresholds in src/config.py).
"""
import json
import re
from types import SimpleNamespace

import pytest

from src.config import cfg
from src.generation import claim_verifier as cv
from src.generation import copy_guard
from src.generation import grounded_generation_pipeline as gp
from src.generation.library_support import answer_support, claim_support
from src.generation.render_markdown import is_generated_use_case
from src.generation.response_models import EvidenceLevel, GeminiClaimOutput, GeminiResponseDraft, GeminiSectionOutput
from src.generation.response_validator import validate_response

# ── a stand-in for the embedding model: words that mean the same land on the same topic ─────────────────────────────────────────────

TOPICS = {
    "alerts": "alert warning warn warns notify notification signal",
    "machines": "machine machines equipment asset",
    "failure": "fail failing failure breakdown breaks downtime outage",
    "deals": "deal deals opportunity opportunities pipeline lead",
    "tracking": "track tracks monitor monitors follow oversee visibility",
    "email": "email emails mail message messages",
    "customers": "customer customers client clients buyer",
    "reports": "report reports dashboard dashboards analytics",
    "costs": "cost costs expense spend saving",
    "entry": "entry typing keying",
    "records": "record records",
    "renewals": "renew renewal renewals contract contracts agreement",
    "notes": "note notes writing documentation clinician clinicians",
    "reduce": "cut cuts save saves reduce reduces lower",
    "pizza": "pizza drone drones blockchain quantum",
}
_TOPIC_OF = {w: i for i, words in enumerate(TOPICS.values()) for w in words.split()}


@pytest.fixture(autouse=True)
def judge_reads_every_claim(monkeypatch):
    """These tests are about how the judge's answer is used, so it reads every claim (CLAIM_JUDGE_SCOPE=all); the default scope, which leaves out the claims
    the numbers already settled, is tested in tests/test_advisory_gate.py."""
    monkeypatch.setenv("CLAIM_JUDGE_SCOPE", "all")


def fake_embed(texts):
    out = []
    for text in texts:
        vec = [0.0] * len(TOPICS)
        for token in re.findall(r"[a-z]+", text.lower()):
            if token in _TOPIC_OF:
                vec[_TOPIC_OF[token]] += 1.0
        out.append(vec)
    return out


def chunk(cid, content, title="", industry=""):
    return SimpleNamespace(chunk_id=cid, content=content, document_title=title, industry=industry, section="")


MAINT = chunk("M1", "Predictive maintenance sends an alert when equipment shows signs of failure. Teams monitor every machine on dashboards.")
CRM = chunk("D1", "Musubi tracks every deal from lead to won or lost. Every deal has an owner who is named.")
RETAIL = chunk("R1", "Retail demand forecasting uses sales history to plan stock. Planners review the forecast weekly.")


def verify(text, ids, items, kind="stated", judge=None):
    return cv.verify_claims([(text, ids, kind)], items, embedder=fake_embed, judge=judge)[0]


# ── paraphrased facts ────────────────────────────────────────────────────────────────────────────────────────────────────────────────

PARAPHRASE = "Operators get a warning before a machine breaks down."


def test_a_faithful_paraphrase_is_backed_although_it_shares_almost_no_words():
    v = verify(PARAPHRASE, ["M1"], [MAINT])
    assert v.status == cv.SUPPORTED and v.method == "semantic" and v.support == 1.0 and v.backing == ["M1"]
    # the old measure rated it low: this is the conflict with the copy guard
    assert claim_support(PARAPHRASE, MAINT.content) < 0.4


def test_the_validator_keeps_a_paraphrased_fact_as_a_fact():
    draft = _draft([("Alerts", [(PARAPHRASE, "FACT", ["M1"])])])
    sections, result = validate_response(draft, _pkg([MAINT]), embedder=fake_embed)
    claim = sections[0].claims[0]
    assert claim.level == EvidenceLevel.FACT and result.is_valid and claim.support == 1.0


def test_an_answer_of_paraphrases_counts_as_found_not_composed():
    draft = _draft([("Alerts", [(PARAPHRASE, "FACT", ["M1"]), ("Teams watch each machine on a dashboard.", "FACT", ["M1"])])])
    sections, _ = validate_response(draft, _pkg([MAINT]), embedder=fake_embed)
    support = answer_support(sections, [MAINT])
    assert support >= cfg.LIBRARY_SUPPORT_MIN
    assert not is_generated_use_case(SimpleNamespace(intent="FACTUAL_LOOKUP", out_of_scope=False, generated=None, library_support=support, sections=sections))


def test_the_same_paraphrase_by_wording_alone_was_the_failure_this_replaces():
    # no embedding available: wording overlap is the fallback, a faithful paraphrase is then only "partly backed" (a FACT becomes DERIVED),
    # and it is never blocked on wording alone
    v = cv.verify_claims([(PARAPHRASE, ["M1"])], [MAINT])[0]
    assert v.method == "lexical" and v.status == cv.PARTIAL and not v.blocked


# ── claims that draw on several chunks ───────────────────────────────────────────────────────────────────────────────────────────────

TWO_SOURCES = "Predictive maintenance warns operators of failing machines and Musubi tracks every deal to its outcome."


def test_a_claim_drawing_on_two_chunks_is_backed_when_each_part_is_said_by_one_of_them():
    v = verify(TWO_SOURCES, ["M1", "D1"], [MAINT, CRM])
    assert v.status == cv.SUPPORTED and sorted(v.backing) == ["D1", "M1"]


def test_the_same_claim_citing_only_one_of_them_is_not_backed():
    v = verify(TWO_SOURCES, ["M1"], [MAINT, CRM])
    assert v.status != cv.SUPPORTED and v.support < 1.0


def test_a_claim_with_one_unbacked_part_is_not_passed_as_backed():
    half_invented = "Predictive maintenance warns operators of failing machines and renewal contracts are signed automatically each month."
    v = verify(half_invented, ["M1", "D1"], [MAINT, CRM])
    assert v.status != cv.SUPPORTED


def test_support_is_measured_against_every_chunk_a_claim_cites():
    items = [MAINT, CRM]
    both = SimpleNamespace(label="x", claims=[SimpleNamespace(text=TWO_SOURCES, chunk_ids=["M1", "D1"], level="FACT")])
    one = SimpleNamespace(label="x", claims=[SimpleNamespace(text=TWO_SOURCES, chunk_ids=["M1"], level="FACT")])
    assert answer_support([both], items, embedder=fake_embed) > answer_support([one], items, embedder=fake_embed)


# ── technical terminology and names ──────────────────────────────────────────────────────────────────────────────────────────────────

def test_ordinary_technical_wording_is_not_treated_as_a_figure_or_a_name():
    spec = cv.specifics("Event-driven, real-time pipelines stream telemetry through message queues into a data warehouse.")
    assert spec.numbers == [] and spec.names == [] and spec.acronyms == []


def test_a_name_the_cited_text_has_passes_and_an_invented_one_is_blocked():
    item = chunk("B1", "BigQuery and Vertex AI turn equipment telemetry into early warnings for maintenance teams.")
    ok = verify("Maintenance teams get early warnings from BigQuery equipment telemetry.", ["B1"], [item])
    assert not ok.blocked and ok.missing == []
    bad = verify("Maintenance teams get early warnings from Salesforce equipment telemetry.", ["B1"], [item])
    assert bad.status == cv.UNSUPPORTED and "Salesforce" in bad.missing


def test_an_acronym_is_backed_by_its_expansion():
    item = chunk("A1", "Artificial intelligence reads each visit transcript and drafts the clinical notes for the doctor.")
    assert cv.missing_specifics("AI drafts the clinical notes for the doctor.", item.content) == {"hard": [], "soft": []}
    item2 = chunk("A2", "Teams use continuous integration and continuous delivery to ship every week.")
    assert cv.missing_specifics("The CI/CD pipeline ships every week.", item2.content) == {"hard": [], "soft": []}


def test_an_acronym_found_nowhere_in_the_evidence_is_a_fabrication():
    found = cv.missing_specifics("The platform is HIPAA compliant.", "The platform keeps patient records safe.")
    assert found["hard"] == ["HIPAA"]


def test_a_name_found_elsewhere_in_the_evidence_is_a_citation_to_check_not_a_fabrication():
    # "Google Cloud" for a chunk that only says "BigQuery": the library does use the name, so it is not invented
    found = cv.missing_specifics("Our Google Cloud tools forecast breakdowns.", "BigQuery forecasts breakdowns.",
                                 package_text="Econz is a Google Cloud partner. BigQuery forecasts breakdowns.")
    assert found["hard"] == [] and found["soft"] == ["Google", "Cloud"]
    assert cv.missing_specifics("Our Snowflake forecasts breakdowns.", "BigQuery forecasts breakdowns.", package_text="BigQuery forecasts breakdowns.")["hard"] == ["Snowflake"]


def test_an_ordinary_word_that_starts_a_sentence_is_not_a_name():
    assert cv.specifics("Teams review the forecast weekly. Planners adjust the stock.").names == []


def test_what_is_checked_at_the_start_of_a_sentence():
    # a plain capitalised word there cannot be told from an ordinary one (the judge reads such a claim against its source); an acronym, a
    # CamelCase name, an identifier and a figure are checked wherever they stand
    assert cv.missing_specifics("HIPAA keeps records safe.", "The platform keeps records safe.")["hard"] == ["HIPAA"]
    assert cv.missing_specifics("BigQuery keeps records safe.", "The platform keeps records safe.")["hard"] == ["BigQuery"]
    assert cv.missing_specifics("K8s keeps records safe.", "The platform keeps records safe.")["hard"] == ["K8s"]
    assert cv.missing_specifics("40% of records stay safe.", "The platform keeps records safe.")["hard"] == ["40%"]


# ── figures, certifications, guarantees ──────────────────────────────────────────────────────────────────────────────────────────────

def test_a_figure_must_be_in_the_cited_text():
    item = chunk("F1", "The assistant cuts note-writing time by 40% for clinicians.")
    assert not verify("Clinicians save 40 percent of their note-writing time.", ["F1"], [item]).blocked      # same figure, written differently
    invented = verify("Clinicians save 60% of their note-writing time.", ["F1"], [item])
    assert invented.status == cv.UNSUPPORTED and invented.missing == ["60%"]


def test_a_figure_that_only_another_chunk_has_does_not_back_the_claim_that_cites_this_one():
    other = chunk("F2", "Planners cut stock-outs by 25% with the forecast.")
    item = chunk("F1", "The assistant cuts note-writing time for clinicians.")
    assert verify("Clinicians save 25% of their note-writing time.", ["F1"], [item, other]).status == cv.UNSUPPORTED


def test_a_certification_or_guarantee_is_blocked_unless_the_evidence_states_it():
    base = chunk("S1", "The platform keeps patient records safe with encryption.")
    sections, result = validate_response(_draft([("Safety", [("The platform is SOC 2 certified.", "FACT", ["S1"])])]), _pkg([base]), embedder=fake_embed)
    assert sections[0].claims[0].level == EvidenceLevel.UNSUPPORTED and not result.is_valid
    stated = chunk("S2", "The platform is SOC 2 certified and keeps patient records safe.")
    sections, result = validate_response(_draft([("Safety", [("The platform is SOC 2 certified.", "FACT", ["S2"])])]), _pkg([stated]))
    assert sections[0].claims[0].level != EvidenceLevel.UNSUPPORTED and result.forbidden_phrases_found == []
    sections, _ = validate_response(_draft([("Uptime", [("The vendor guarantees 100% uptime.", "FACT", ["S1"])])]), _pkg([base]))
    assert sections[0].claims[0].level == EvidenceLevel.UNSUPPORTED


# ── unsupported claims ───────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_claim_about_something_else_is_blocked_whatever_label_the_writer_gave_it():
    off_topic = "Quantum blockchain drones deliver pizza."
    for label in ("FACT", "DERIVED"):
        sections, result = validate_response(_draft([("x", [(off_topic, label, ["M1"])])]), _pkg([MAINT]), embedder=fake_embed)
        assert sections[0].claims[0].level == EvidenceLevel.UNSUPPORTED and not result.is_valid


def test_a_derived_inference_stays_derived_but_may_not_bring_in_a_figure():
    related = "Early warnings could lower the cost of machine downtime."
    sections, _ = validate_response(_draft([("x", [(related, "DERIVED", ["M1"])])]), _pkg([MAINT]), embedder=fake_embed)
    assert sections[0].claims[0].level == EvidenceLevel.DERIVED
    sections, _ = validate_response(_draft([("x", [("Early warnings could cut machine downtime costs by 30%.", "DERIVED", ["M1"])])]), _pkg([MAINT]), embedder=fake_embed)
    assert sections[0].claims[0].level == EvidenceLevel.UNSUPPORTED


def test_a_claim_that_cites_nothing_or_something_unknown_is_unsupported():
    assert verify("Operators get a warning.", [], [MAINT]).status == cv.UNSUPPORTED
    assert verify("Operators get a warning.", ["nope"], [MAINT]).status == cv.UNSUPPORTED
    sections, result = validate_response(_draft([("x", [("Operators get a warning.", "FACT", ["nope"])])]), _pkg([MAINT]), embedder=fake_embed)
    assert sections[0].claims[0].level == EvidenceLevel.UNSUPPORTED and not result.is_valid


def test_the_judge_decides_whether_close_wording_is_really_said():
    same_topic = "Operators get a warning before a machine breaks down, and a report names the supplier at fault."
    reads = []

    def judge(requests):
        reads.append(requests)
        return ["unsupported"]
    v = verify(same_topic, ["M1"], [MAINT], judge=judge)
    assert v.status == cv.UNSUPPORTED and v.method == "judge"
    assert reads[0][0]["kind"] == "stated" and reads[0][0]["evidence"]                 # it was shown the passages, and the kind of claim
    assert verify(PARAPHRASE, ["M1"], [MAINT], judge=lambda r: ["entailed"]).status == cv.SUPPORTED
    assert verify(PARAPHRASE, ["M1"], [MAINT], judge=lambda r: ["partial"]).status == cv.PARTIAL


def test_an_inference_is_judged_as_an_inference():
    seen = []
    verify("Early warnings could lower machine downtime costs.", ["M1"], [MAINT], kind="inference", judge=lambda r: (seen.append(r), ["entailed"])[1])
    assert seen[0][0]["kind"] == "inference"


def test_a_judge_that_fails_never_passes_a_claim_as_backed_and_never_raises():
    def broken(requests):
        raise RuntimeError("model overloaded")
    v = verify("Early warnings could lower machine downtime costs.", ["M1"], [MAINT], judge=broken)
    assert v.status in (cv.SUPPORTED, cv.PARTIAL) and v.method == "semantic"           # the thresholds decide, nothing was settled by the judge
    assert verify("Quantum blockchain drones deliver pizza.", ["M1"], [MAINT], judge=broken).status == cv.UNSUPPORTED


def test_when_meaning_cannot_be_measured_the_exact_checks_still_run():
    def down(texts):
        raise ConnectionError("embedding service down")
    out = cv.verify_claims([("Operators of failing machines are warned by Salesforce.", ["M1"]), ("Operators get a warning.", ["M1"])], [MAINT], embedder=down)
    assert out[0].status == cv.UNSUPPORTED and out[0].missing == ["Salesforce"]       # a fabricated name is blocked without any model
    assert out[1].method == "lexical" and not out[1].blocked                          # and nothing is blocked on wording alone


# ── contradictory evidence ───────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_claim_that_says_the_opposite_of_its_source_is_blocked():
    v = verify("Equipment does not send an alert when it shows signs of failure.", ["M1"], [MAINT])
    assert v.status == cv.CONTRADICTED and v.blocked and "opposite" in v.note


def test_a_paraphrase_that_negates_differently_is_not_mistaken_for_a_contradiction():
    item = chunk("N1", "The tool automates data entry for customer records.")
    claim = "Customer records are kept without anyone doing manual data entry."
    v = verify(claim, ["N1"], [item])
    assert v.status != cv.CONTRADICTED                                  # too loose a match to block on negation alone: not backed until settled
    assert verify(claim, ["N1"], [item], judge=lambda r: ["entailed"]).status == cv.SUPPORTED
    assert verify(claim, ["N1"], [item], judge=lambda r: ["contradicted"]).status == cv.CONTRADICTED


def test_sources_that_disagree_leave_a_claim_unsettled_instead_of_a_fact():
    yes = chunk("Y1", "Predictive maintenance sends an alert when equipment shows signs of failure.")
    no = chunk("Y2", "Predictive maintenance does not send an alert when equipment shows signs of failure.")
    v = verify("Predictive maintenance sends an alert when equipment shows signs of failure.", ["Y1", "Y2"], [yes, no])
    assert v.status == cv.PARTIAL and sorted(v.conflicts) == ["Y1", "Y2"] and "disagree" in v.note
    sections, result = validate_response(_draft([("x", [("Predictive maintenance sends an alert when equipment shows signs of failure.", "FACT", ["Y1", "Y2"])])]),
                                         _pkg([yes, no]), embedder=fake_embed)
    claim = sections[0].claims[0]
    assert claim.level == EvidenceLevel.DERIVED and "disagree" in claim.validation_note       # shown as reasoning, never as a plain fact


# ── the copy guard and the verifier no longer pull against each other ────────────────────────────────────────────────────────────────

SOURCE = ("Computer vision models trained on labelled defect imagery inspect every unit on the production line and flag surface defects "
          "before they reach packaging, which reduces rework and scrap.")


def test_names_and_figures_are_not_counted_as_copying():
    claim = "Musubi CRM 360 Gemini Enterprise Workspace plan 2026 edition covers inspection."
    source = "Musubi CRM 360 Gemini Enterprise Workspace plan 2026 edition covers inspection."
    assert copy_guard.find_copied_claims([claim], [source], min_run=8, protect=False) == [claim]       # prose-only reading: it is a copy
    assert copy_guard.find_copied_claims([claim], [source], min_run=8) == []                           # names and figures are kept as written: not copying


def test_ordinary_prose_copied_word_for_word_is_still_caught():
    assert copy_guard.find_copied_claims([SOURCE], [SOURCE], min_run=8) == [SOURCE]


def _gen_draft(text, ids=("c1",)):
    return GeminiResponseDraft(intent="FACTUAL_LOOKUP", sections=[GeminiSectionOutput(label="x", claims=[
        GeminiClaimOutput(text=text, level=EvidenceLevel.FACT, chunk_ids=list(ids))])])


def _gen_pkg(content):
    item = SimpleNamespace(chunk_id="c1", content=content, document_title="", industry="", section="")
    return SimpleNamespace(items=[item])


def test_a_rewrite_that_keeps_the_facts_is_taken():
    source = "Predictive maintenance sends an alert when equipment shows signs of failure and teams monitor every machine on dashboards daily."
    first = "Predictive maintenance sends an alert when equipment shows signs of failure and teams monitor every machine on dashboards daily."
    rewrite = "Operators get a warning before a machine breaks down, and dashboards let teams follow every machine."
    assert gp._is_not_worse_backed(_gen_draft(first), _gen_draft(rewrite), _gen_pkg(source))


def test_a_rewrite_that_invents_a_figure_is_rejected_even_though_it_copies_less():
    source = "Predictive maintenance sends an alert when equipment shows signs of failure and teams monitor every machine on dashboards daily."
    rewrite = "Operators get a warning before a machine breaks down, cutting downtime by 45%."
    assert not gp._is_not_worse_backed(_gen_draft(source), _gen_draft(rewrite), _gen_pkg(source))


def test_a_rewrite_that_drifts_off_topic_is_rejected_when_support_is_measured_by_meaning(monkeypatch):
    original = verify(PARAPHRASE, ["M1"], [MAINT])
    drifted = verify("Quantum blockchain drones deliver pizza.", ["M1"], [MAINT])
    assert drifted.blocked and not original.blocked
    assert cv.summarize([original]) == (0, 1.0, True) and cv.summarize([drifted])[0] == 1


def test_the_rewrite_instruction_no_longer_asks_for_the_impossible():
    text = copy_guard.rewrite_instruction(["a copied claim"], 8)
    assert "names" in text and "figures" in text and "only the wording changes" in text and "ordinary prose" in text


# ── consumers and interfaces ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_validator_keeps_its_signature_and_records_the_support_it_measured():
    sections, result = validate_response(_draft([("x", [(PARAPHRASE, "FACT", ["M1"])])]), _pkg([MAINT]))      # the original three arguments
    assert sections[0].claims[0].support is not None and result.audit_summary["total"] == 1


def test_a_claim_the_validator_measured_is_not_measured_again(monkeypatch):
    sections, _ = validate_response(_draft([("x", [(PARAPHRASE, "FACT", ["M1"])])]), _pkg([MAINT]), embedder=fake_embed)
    calls = []
    monkeypatch.setattr(cv, "verify_claims", lambda *a, **k: calls.append(1) or [])
    assert answer_support(sections, [MAINT]) is not None and calls == []


def test_the_old_measure_is_still_there_for_callers_that_use_it():
    assert claim_support("Generates draft clinical notes.", "") == 0.0
    assert claim_support("Solution: Generates draft clinical notes", "Draft clinical notes are generated.") == claim_support(
        "Generates draft clinical notes", "Draft clinical notes are generated.")


def test_lines_that_recommend_are_not_verified_as_statements():
    assert not cv.is_statement("Next step: pilot it with one clinic.") and cv.is_statement("Pilot it with one clinic.")
    sections, result = validate_response(_draft([("x", [("Next step: pilot it with one clinic.", "DERIVED", ["M1"])])]), _pkg([MAINT]), embedder=fake_embed)
    assert sections[0].claims[0].level == EvidenceLevel.DERIVED and result.is_valid


def test_synthesis_may_go_beyond_its_sources_in_topic_but_never_in_figures():
    draft = _draft([("x", [("Quantum blockchain drones deliver pizza.", "DERIVED", ["M1"]), ("Early warnings cut downtime by 70%.", "DERIVED", ["M1"])])])
    sections, _ = validate_response(draft, _pkg([MAINT]), knowledge_type="synthesis", embedder=fake_embed)
    assert sections[0].claims[0].level == EvidenceLevel.DERIVED
    assert sections[0].claims[1].level == EvidenceLevel.UNSUPPORTED


# ── nothing hardcoded ────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_risky_phrases_and_word_lists_are_data_and_an_edit_applies_at_once(tmp_path, monkeypatch):
    data = json.loads((cv._RULES_PATH).read_text(encoding="utf-8"))
    data["forbidden_phrases"].append("\\bturnkey\\b")
    custom = tmp_path / "rules.json"
    custom.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setenv("CLAIM_RULES_PATH", str(custom))
    assert cv.forbidden_phrases("A turnkey solution.") == ["turnkey"]
    data["forbidden_phrases"].pop()
    custom.write_text(json.dumps(data), encoding="utf-8")
    import os
    os.utime(custom, (1, 1))                                # a different modification time
    assert cv.forbidden_phrases("A turnkey solution.") == []


def test_a_broken_rules_file_stops_loudly_rather_than_guessing(tmp_path, monkeypatch):
    bad = tmp_path / "rules.json"
    bad.write_text("{not json", encoding="utf-8")
    monkeypatch.setenv("CLAIM_RULES_PATH", str(bad))
    with pytest.raises(RuntimeError):
        cv.rules()


def test_the_thresholds_are_settings(monkeypatch):
    assert cfg.CLAIM_SIM_RELATED < cfg.CLAIM_SIM_SUPPORTED
    monkeypatch.setenv("CLAIM_SIM_SUPPORTED", "0.9")
    monkeypatch.setenv("CLAIM_SIM_RELATED", "0.7")
    assert cfg.CLAIM_SIM_SUPPORTED == 0.9 and cfg.CLAIM_SIM_RELATED == 0.7
    assert verify(PARAPHRASE, ["M1"], [MAINT]).status == cv.SUPPORTED          # identical topics: above any threshold
    monkeypatch.setenv("CLAIM_VERIFY_SEMANTIC", "false")
    assert cv.verify_claims([(PARAPHRASE, ["M1"])], [MAINT])[0].method == "lexical"


# ── helpers ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _draft(spec):
    return GeminiResponseDraft(intent="FACTUAL_LOOKUP", sections=[
        GeminiSectionOutput(label=label, claims=[GeminiClaimOutput(text=t, level=EvidenceLevel(lvl), chunk_ids=ids) for t, lvl, ids in claims])
        for label, claims in spec])


def _pkg(items):
    return SimpleNamespace(items=items)

# ── an embellished line must not make a real answer "composed" ───────────────────────────────────────────────────

def _validated(*claims):
    return [SimpleNamespace(label="x", claims=[SimpleNamespace(text=t, chunk_ids=ids, level=SimpleNamespace(value=lvl), support=s) for t, ids, lvl, s in claims])]


def test_one_blocked_line_does_not_pull_a_backed_answer_below_the_threshold():
    sections = _validated(("a", ["M1"], "FACT", 1.0), ("b", ["M1"], "FACT", 1.0), ("c", ["M1"], "UNSUPPORTED", 0.0))
    support = answer_support(sections, [MAINT])
    assert support == 1.0 and support >= cfg.LIBRARY_SUPPORT_MIN         # the blocked line is not shown, so it does not count against the rest


def test_an_answer_that_is_mostly_blocked_still_counts_as_composed():
    sections = _validated(("a", ["M1"], "FACT", 1.0), ("b", ["M1"], "UNSUPPORTED", 0.0), ("c", ["M1"], "UNSUPPORTED", 0.0))
    assert answer_support(sections, [MAINT]) < cfg.LIBRARY_SUPPORT_MIN
    assert answer_support(_validated(("a", ["M1"], "UNSUPPORTED", 0.0)), [MAINT]) == 0.0


def test_the_share_that_counts_as_mostly_blocked_is_a_setting(monkeypatch):
    sections = _validated(("a", ["M1"], "FACT", 1.0), ("b", ["M1"], "UNSUPPORTED", 0.0))
    assert answer_support(sections, [MAINT]) == 0.5                           # half blocked: the blocked line counts as zero
    monkeypatch.setenv("LIBRARY_BLOCKED_SHARE_MAX", "0.9")
    assert answer_support(sections, [MAINT]) == 1.0


# ── the judge reads the whole cited chunks ───────────────────────────────────────────────────────────────────────

def test_the_judge_is_shown_the_whole_cited_chunks_not_only_the_closest_passage():
    chunk_text = "Staff miss customer email when volumes grow. The workflow routes every email so customer email is no longer missed."
    item = chunk("G1", chunk_text)
    seen = []
    verify("Customer email is no longer missed when volumes grow.", ["G1"], [item], judge=lambda r: (seen.append(r), ["entailed"])[1])
    assert seen[0][0]["evidence"] == [chunk_text]


def test_the_judge_prompt_sends_each_source_once_and_tells_it_a_problem_is_not_the_opposite_of_its_fix():
    from src.generation.claim_verifier import _JUDGE_PROMPT
    assert "problem" in _JUDGE_PROMPT and "no longer missed" in _JUDGE_PROMPT

def test_the_judge_alone_does_not_block_a_claim_that_is_as_close_in_meaning_as_a_paraphrase():
    # judge says unsupported, but the claim has the same meaning as its source passage: kept, as reasoning (two independent signals must agree to block)
    close = verify(PARAPHRASE, ["M1"], [MAINT], judge=lambda r: ["unsupported"])
    assert close.status == cv.PARTIAL and not close.blocked and "close in meaning" in close.note
    far = verify("Operators get a warning before a machine breaks down, and a report names the supplier at fault.", ["M1"], [MAINT], judge=lambda r: ["unsupported"])
    assert far.status == cv.UNSUPPORTED                       # not close in meaning (a part is not in the source): the judge's verdict stands
    assert verify(PARAPHRASE, ["M1"], [MAINT], judge=lambda r: ["contradicted"]).status == cv.CONTRADICTED   # a contradiction is always blocked
