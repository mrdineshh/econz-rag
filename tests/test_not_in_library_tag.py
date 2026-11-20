"""
tests/test_not_in_library_tag.py

Ideas built from existing capabilities, and generated use cases, are not in the library. Each now says so with a tag under its
notice ("Not in the library. Please contact the administrator to have it added."), and ideas name the existing library cases the
new need was related to, with each case's industry and the job it would do for the new need.
"""
from types import SimpleNamespace as NS

import pytest

from src.config import cfg
from src.generation.capability_ideas import CapabilityMatch, clean_title, related_cases
from src.generation.render_markdown import generated_use_case_notice

TAG = "**Not in the library.** Please contact the administrator to have it added."


def _item(chunk_id, doc_id, title, industry="BFSI", heading=""):
    return NS(chunk_id=chunk_id, document_id=doc_id, document_title=title, industry=industry,
              section_heading_original=heading, section="", doc_type="use-cases")


# ── the tag ──────────────────────────────────────────────────────────────────

def test_a_generated_use_case_carries_the_tag_and_keeps_its_notice_and_sources():
    items = [_item("c1", "d1", "BFSI use cases", heading="Real-Time Risk Dashboards"), _item("c2", "d2", "NBFC use cases")]
    text = generated_use_case_notice(None, items, {"c1", "c2"}, "Generated use case", "Not an existing use case.")
    assert text.startswith("> **Generated use case.** Not an existing use case.")
    assert "Built from: Real-Time Risk Dashboards; NBFC use cases." in text
    assert text.endswith(f"\n>\n> {TAG}")                                          # its own paragraph in the quote, at the end


def test_ideas_without_a_judged_list_name_the_cases_they_cited_and_never_the_document():
    grounded = NS(intent="CAPABILITY_IDEAS", related_cases=[])
    items = [_item("c1", "d1", "BFSI AI and Cloud Use Cases on Google Cloud", heading="Fraud Detection and Anomaly Analytics"),
             _item("c2", "d2", "Real-time fraud detection", heading="Overview")]               # a generic heading: named by its title
    text = generated_use_case_notice(grounded, items, {"c1", "c2"}, "Ideas from existing capabilities", "Here are ideas.")
    assert "> - **Fraud Detection and Anomaly Analytics** (BFSI)" in text and "> - **Real-time fraud detection** (BFSI)" in text
    assert "BFSI AI and Cloud Use Cases on Google Cloud" not in text and "Based on existing capabilities" not in text
    assert text.endswith(f"> {TAG}")


def test_ideas_name_the_existing_cases_they_were_related_to_with_industry_and_job():
    related = [{"title": "AI Powered Fraud Detection", "industry": "BFSI", "job": "scoring event streams for anomalies could flag unusual patient vitals"},
               {"title": "AML Transaction Monitoring", "industry": "BFSI", "job": ""}]
    grounded = NS(intent="CAPABILITY_IDEAS", related_cases=related)
    text = generated_use_case_notice(grounded, [], set(), "Ideas from existing capabilities", "Here are ideas.")
    assert text.startswith("> **Ideas from existing capabilities.** Here are ideas.\n>\n> **Related existing use cases:**")
    assert "> - **AI Powered Fraud Detection** (BFSI): scoring event streams for anomalies could flag unusual patient vitals" in text
    assert "> - **AML Transaction Monitoring** (BFSI)" in text and "Based on existing capabilities" not in text
    assert text.endswith(f"> {TAG}")


def test_an_attachment_draft_carries_the_tag_too():
    items = [NS(chunk_id="ATT-1-1", document_title="dcgc.pptx", doc_type="user-attachment", section_heading_original="", section="")]
    text = generated_use_case_notice(None, items, {"ATT-1-1"}, "Generated use case", "From the knowledge base.")
    assert "Based on your attachment: dcgc.pptx." in text and text.endswith(f"> {TAG}")


def test_the_tag_wording_is_a_setting_and_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("NOT_IN_LIBRARY_TAG", "Not in the library: ask the solutions team.")
    assert generated_use_case_notice(None, [], set(), "Generated use case", "N.").endswith("> Not in the library: ask the solutions team.")
    monkeypatch.setenv("NOT_IN_LIBRARY_TAG", " ")
    assert "\n>\n>" not in generated_use_case_notice(None, [], set(), "Generated use case", "N.")           # blank: no tag line
    monkeypatch.delenv("NOT_IN_LIBRARY_TAG")
    assert cfg.NOT_IN_LIBRARY_TAG == TAG


def test_the_ideas_notice_no_longer_repeats_the_administrator_sentence_the_tag_now_carries():
    assert "administrator" not in cfg.IDEAS_NOTICE and "proposals rather than delivered work" in cfg.IDEAS_NOTICE


# ── relating a new need to existing cases ───────────────────────────────────────

@pytest.mark.parametrize("heading,name", [
    ("Overview", "Retail demand forecasting"), ("1. Summary", "Retail demand forecasting"), ("Introduction:", "Retail demand forecasting"),
    ("Use Case 2: Predictive Maintenance on Production Equipment", "Use Case 2: Predictive Maintenance on Production Equipment"),
    ("", "Retail demand forecasting"),
])
def test_a_generic_heading_never_names_a_case(heading, name):
    from src.generation.capability_ideas import case_name
    assert case_name(_item("c", "d", "Retail demand forecasting", heading=heading)) == name


@pytest.mark.parametrize("raw,clean", [
    ("FIN-001_AI_Powered_Fraud_Detection.pdf", "AI Powered Fraud Detection"),
    ("AI-007_AI_Sales_Research_Assistant.pdf", "AI Sales Research Assistant"),
    ("BFSI Email Templates for ISR and Sales", "BFSI Email Templates for ISR and Sales"),
    ("Healthcare Cold/Warm Call Pitch Script", "Healthcare Cold/Warm Call Pitch Script"),
    ("", ""),
])
def test_a_file_name_becomes_a_readable_title_and_a_readable_title_is_left_alone(raw, clean):
    assert clean_title(raw) == clean


def test_related_cases_come_from_what_the_judge_said_each_capability_would_do():
    package = NS(items=[_item("c1", "FIN-001", "FIN-001_AI_Powered_Fraud_Detection.pdf", "BFSI"),
                        _item("c2", "FIN-003", "FIN-003_AML_Transaction_Monitoring.pdf", "BFSI"),
                        _item("c3", "RET-001", "Retail demand forecasting", "Retail & E-commerce")])
    match = CapabilityMatch("IDEAS", need="flag unusual patient vitals", relevant_doc_ids=["FIN-001", "RET-001", "GONE"],
                            transfers={"FIN-001": "scoring a stream of events for anomalies", "RET-001": "forecasting arrivals",
                                       "GONE": "a document that is not in the package"})
    assert related_cases(match, package) == [
        {"title": "AI Powered Fraud Detection", "industry": "BFSI", "job": "scoring a stream of events for anomalies"},
        {"title": "Retail demand forecasting", "industry": "Retail & E-commerce", "job": "forecasting arrivals"}]


def test_a_related_case_is_named_by_its_section_and_the_document_it_is_in_is_never_shown():
    package = NS(items=[_item("c1", "MFG-TO", "Manufacturing AI and Cloud Use Cases on Google Cloud", "Manufacturing", heading="Predictive Maintenance"),
                        _item("c2", "MFG-TO", "Manufacturing AI and Cloud Use Cases on Google Cloud", "Manufacturing", heading="Digital Twin")])
    match = CapabilityMatch("IDEAS", transfers={"MFG-TO": "predicting network faults before they occur"})
    related = related_cases(match, package)
    assert related == [{"title": "Predictive Maintenance", "industry": "Manufacturing",
                        "job": "predicting network faults before they occur"}]                               # the best-ranked chunk, one entry
    assert "source" not in related[0]
    text = generated_use_case_notice(NS(intent="CAPABILITY_IDEAS", related_cases=related), [], set(), "Ideas", "N.")
    assert "> - **Predictive Maintenance** (Manufacturing): predicting network faults before they occur" in text
    assert "Manufacturing AI and Cloud Use Cases" not in text                                               # the document is not shown
    assert related_cases(CapabilityMatch(), package) == []                           # nothing judged to fit: nothing claimed
    many = CapabilityMatch("IDEAS", transfers={f"D{n}": "job" for n in range(9)})
    many_package = NS(items=[_item(f"c{n}", f"D{n}", f"Case {n}") for n in range(9)])
    assert len(related_cases(many, many_package)) == 4                               # the notice stays short


# ── it survives a "tell me more" ────────────────────────────────────────────────

def test_a_rework_of_ideas_keeps_the_cases_they_were_related_to(monkeypatch):
    from tests.test_routing_and_context import _answer, _reading, _refine, _state
    related = [{"title": "AI Powered Fraud Detection", "industry": "BFSI", "job": "flag unusual vitals"}]
    ideas = _answer().model_copy(update={"intent": "CAPABILITY_IDEAS", "related_cases": related})
    state = _state(("ideas for hospital monitoring", ideas))
    resp, _ = _refine(monkeypatch, state, "make it shorter", _reading("rework", length="short"))
    assert resp is not None and resp.grounded_response.intent == "CAPABILITY_IDEAS"
    assert resp.grounded_response.related_cases == related
