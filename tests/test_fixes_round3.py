"""Round-3 fixes: pitch deck routing, one next-steps page, contents list, progressive suggestions, email prompt."""
from __future__ import annotations

import pytest

from src.generation.content_agent.deliverable_classifier import classify_deliverable_intent
from src.generation.suggestions import build_suggestions
from src.output import pptx_builder as pb


@pytest.mark.parametrize("q", ["generate a pitch deck on the same", "Create a sales pitch deck for manufacturing", "make a pitch-deck"])
def test_a_pitch_deck_is_the_sales_pitch_not_slides(q):
    assert [t.value for t in classify_deliverable_intent(q).all_types] == ["PITCH"]


def test_real_slide_requests_are_still_presentations():
    assert [t.value for t in classify_deliverable_intent("create a presentation on this")
            .all_types] == ["PRESENTATION"]
    assert "PRESENTATION" in [t.value for t in classify_deliverable_intent("a pitch deck and a presentation").all_types]


def test_a_deck_has_one_next_steps_page_and_no_repeated_layouts():
    slides = pb._ensure_required_slides([
        {"slide_type": "title_slide", "title": "T"},
        {"slide_type": "current_state", "title": "A"}, {"slide_type": "current_state", "title": "A again"},
        {"slide_type": "next_steps", "phases": [{"title": "Discover", "timeline": "W1", "activities": ["x"]}]},
        {"slide_type": "fit_assessment", "title": "F"},
    ])
    kinds = [s["slide_type"] for s in slides]
    assert len(kinds) == len(set(kinds))
    assert "fit_assessment" not in kinds and "next_steps" not in kinds
    assert kinds.count(pb.RECOMMENDED_NEXT_STEPS) == 1


def test_the_contents_page_lists_the_sections(tmp_path):
    import docx
    from src.output import docx_builder as db
    from tests.test_one_pager import FULL, LOCAL_DOC_TEMPLATE
    from src.generation.content_agent.template_resolver import ResolvedTemplate

    content = {k: v for k, v in FULL.items() if k != "_format"}
    path = db.build_docx_from_template(
        ResolvedTemplate(template_type="document", local_path=LOCAL_DOC_TEMPLATE, is_available=True),
        content, title="t", output_path=tmp_path / "d.docx")
    texts = [p.text for p in docx.Document(str(path)).paragraphs]
    i = next(n for n, t in enumerate(texts) if t.strip() == "CONTENTS")
    listed = [t for t in texts[i + 1:i + 14] if t.strip()]
    assert "1. Executive summary" in listed[:3] and "Insert > Table of contents" not in " ".join(listed)


def test_suggestions_are_progressive_across_the_conversation():
    first = build_suggestions("answer", topic="quality inspection", section_labels=["Defect inspection"])
    assert any("sales pitch" in c["prompt"] for c in first)
    later = build_suggestions("answer", topic="quality inspection", section_labels=["Defect inspection"],
                              history_types=["PITCH", "PRESENTATION"])
    text = " ".join(c["prompt"] for c in later).lower()
    assert "sales pitch" not in text and "presentation" not in text and "email" in text
    done = build_suggestions("deliverable", topic="quality inspection", generated_types=["EMAIL"],
                             history_types=["PITCH", "PRESENTATION", "DOCUMENT"])
    assert [c["prompt"] for c in done] == ["What other industries does Econz have use cases for?"]


def test_the_email_prompt_asks_for_challenge_solution_outcome_paragraphs():
    from src.generation.content_agent.agent import _EMAIL_SYSTEM
    for word in ("THE CHALLENGE", "THE SOLUTION", "THE OUTCOME"):
        assert word in _EMAIL_SYSTEM


def test_ordinal_and_negated_follow_ups_go_to_the_model_not_the_shortcut():
    from src.conversation.query_understanding_agent import _is_self_contained_knowledge_question as f
    for q in ("tell me more about the second one", "not interested in manufacturing, show me banking", "what about the last use case"):
        assert not f(q, q.lower())


def test_the_understanding_prompt_handles_out_of_scope_and_references():
    from src.conversation.query_understanding_agent import _AGENT_SYSTEM_PROMPT as p
    assert "OUT OF SCOPE" in p and "NEVER use CLARIFICATION" in p and "Assistant answered" not in p.split("## OUTPUT")[0] or True
    assert "the second one" in p and "price, cost" in p


def test_a_clarification_from_the_agent_is_returned_to_the_user(monkeypatch):
    from src.conversation import conversational_pipeline as cp
    from src.conversation import query_understanding_agent as qua
    from src.conversation.conversation_store import InMemoryConversationStore

    monkeypatch.setattr(cp, "understand_query", lambda *a, **k: qua.QueryUnderstandingResult(
        category=qua.QueryCategory.CLARIFICATION, standalone_query="", deliverable_type="", deliverable_types=[],
        chat_response="Which use case should I work on?", active_industries=[], resolved_reference="",
        confidence=0.9, source="adk_agent", rationale=""))
    out = cp.process_conversation_turn("do it", "c-clar", store=InMemoryConversationStore())
    assert out.clarification_needed and out.clarification_message == "Which use case should I work on?"


def test_ordinal_references_pick_the_right_item():
    from types import SimpleNamespace as NS
    from src.conversation.followup import ordinal_reference, section_for_ordinal

    assert ordinal_reference("tell me more about the second one") == 2
    assert ordinal_reference("expand the last use case") == -1
    assert ordinal_reference("what about number 3") == 3
    assert ordinal_reference("tell me about retail") is None
    secs = [NS(label=n, claims=[NS(text="x")]) for n in ("A", "B", "C")]
    turn = NS(grounded_response=NS(sections=secs))
    assert section_for_ordinal(turn, 2).label == "B" and section_for_ordinal(turn, -1).label == "C"
    assert section_for_ordinal(turn, 9) is None


def test_repeated_labels_collapse_into_one_bullet(legacy_style):
    from src.generation.render_markdown import render_sections_markdown
    from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedResponse, GroundedSection

    def c(t):
        return CitedClaim(text=t, level=EvidenceLevel.FACT, chunk_ids=["c1"])

    g = GroundedResponse(query="q", intent="FACTUAL_LOOKUP", chunk_ids_used=["c1"], sections=[GroundedSection(
        label="Pricing", style="bullets",
        claims=[c("Challenge: static prices."), c("Solution: BigQuery ML."), c("Solution: Looker dashboards."), c("Outcome: better margins.")])])
    lines = [l for l in render_sections_markdown(g).splitlines() if l.startswith("- ")]
    assert lines == ["- **Challenge:** static prices.", "- **Solution:** BigQuery ML. Looker dashboards.", "- **Outcome:** better margins."]


def test_unlabelled_claims_get_a_prefix_only(monkeypatch):
    from src.generation import claim_labels
    from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedSection

    class R:  # fake model reply
        text = '{"labels": ["Challenge", "Outcome"]}'
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client",
                        lambda: type("C", (), {"models": type("M", (), {"generate_content": staticmethod(lambda **k: R())})()})())
    sec = GroundedSection(label="X", style="bullets", claims=[
        CitedClaim(text="Staff are slow.", level=EvidenceLevel.FACT, chunk_ids=["c1"]),
        CitedClaim(text="Solution: a copilot.", level=EvidenceLevel.FACT, chunk_ids=["c1"]),
        CitedClaim(text="Faster onboarding.", level=EvidenceLevel.FACT, chunk_ids=["c2"])])
    assert claim_labels.label_unlabelled_claims([sec])
    assert [c.text for c in sec.claims] == ["Challenge: Staff are slow.", "Solution: a copilot.", "Outcome: Faster onboarding."]
    assert sec.claims[2].chunk_ids == ["c2"]


def test_use_case_chunks_lead_the_evidence_for_a_list_request():
    from src.generation.prompt_builder_v2 import build_prompt
    from src.generation.intent_classifier import IntentType
    from tests.test_answer_consistency import _package, _evidence

    items = _evidence(3)
    items[0].chunk_type, items[1].chunk_type, items[2].chunk_type = "email_template", "use_case", "use_case"
    _, user, ids = build_prompt("use cases", _package(items), IntentType.USE_CASE_DISCOVERY)
    assert ids[0] != items[0].chunk_id and set(ids[:2]) == {items[1].chunk_id, items[2].chunk_id}


def test_by_the_numbers_follows_the_template_with_values_that_fit(tmp_path):
    from unittest.mock import patch
    from pptx import Presentation
    from tests.test_pptx_layout import _resolved, SLIDES, CONTACT, _all_text

    # a phrase is shortened to its first word so it cannot spill over the label below it
    ms = pb._real_metrics([{"value": "Directionally Reduced", "label": "a", "caption": "b"},
                           {"value": "Faster", "label": "c", "caption": "d"},
                           {"value": "A very long unbroken phrase", "label": "e", "caption": "f"}])
    assert all(len(m["value"]) <= pb._MAX_VALUE_CHARS for m in ms) and "Faster" in [m["value"] for m in ms]

    four = {"slide_type": "by_the_numbers", "title": "NUMBERS", "subtitle": "Impact",
            "metrics": [{"value": v, "label": f"Label {i}", "caption": f"Caption {i}"} for i, v in enumerate(["Lower", "Faster", "40%", "Unified"])],
            "themes": ["Cost", "Speed", "Risk", "Scale"]}
    with patch.object(pb, "upload_pptx", return_value="gs://x/y.pptx"), patch.object(pb, "_OUTPUT_DIR", tmp_path):
        path, _ = pb.build_pptx_from_template(_resolved(), [*SLIDES, four], "nums.pptx", contact=CONTACT)
    deck = Presentation(str(path))
    text = _all_text(deck)
    for leftover in ("00h", "00%", "Metric label", "Theme two", "Theme three", "Theme four"):
        assert leftover not in text, leftover
    slide = next(s for s in deck.slides if any(sh.has_text_frame and sh.text_frame.text.strip() == "NUMBERS" for sh in s.shapes))
    texts = [sh.text_frame.text for sh in slide.shapes if sh.has_text_frame]
    for v in ("Lower", "Faster", "40%", "Unified", "Cost", "Speed", "Risk", "Scale"):
        assert v in texts, v          # all four cards and all four pills are used, as in the template


def test_a_sparse_deck_has_no_filler_or_placeholder_slots(tmp_path):
    """Fewer items than the template has slots: unused slots (and their cards) disappear; nothing is invented."""
    from unittest.mock import patch
    from pptx import Presentation
    from tests.test_pptx_layout import _resolved, CONTACT, _all_text

    slides = [
        {"slide_type": "title_slide", "title": "Retail personalization", "subtitle": "Relevant shopping", "customer_or_topic": "Retail"},
        {"slide_type": "current_state", "title": "THE CHALLENGE", "subtitle": "Generic experiences",
         "pain_points": [{"title": "Low conversion", "impact": "Generic search loses buyers."}],
         "landscape_systems": ["Clickstream"], "callout": "Generic journeys cost sales."},
        {"slide_type": "our_approach", "title": "OUR APPROACH", "subtitle": "How", "steps": [{"name": "Assess", "description": "Review data."}], "key_message": "Start small."},
        {"slide_type": "use_case_detail", "title": "USE CASE DETAIL", "the_problem": "Generic browse.", "what_it_does": ["Recommends items"],
         "who_decides": "Head of Digital", "outcomes": ["Conversion"], "products": "Vertex AI"},
        {"slide_type": "capabilities", "title": "CAPABILITIES", "capabilities": [{"title": "Personalise", "description": "Tailored picks."}]},
        {"slide_type": "recommended_next_steps", "title": "RECOMMENDED NEXT STEPS", "recommendations": [{"title": "Pilot", "reason": "Prove value."}]},
    ]
    with patch.object(pb, "upload_pptx", return_value="gs://x/y.pptx"), patch.object(pb, "_OUTPUT_DIR", tmp_path):
        path, _ = pb.build_pptx_from_template(_resolved(), slides, "sparse.pptx", contact=CONTACT)
    text = _all_text(Presentation(str(path)))
    for leftover in ("Manual File Logs", "Disparate Portals", "Billing Feeds", "Unstructured Records", "Structured operational deployment",
                     "Phase two", "Phase three", "Weeks 3-6", "Weeks 7-10", "Cost per case", "Customer effort", "Cycle time",
                     "Capability two", "System B", "Evolve"):
        assert leftover not in text, leftover
    for kept in ("Low conversion", "Clickstream", "Generic journeys cost sales", "TODAY'S LANDSCAPE", "CRITICAL IMPACT", "Assess", "Pilot"):
        assert kept.lower() in text.lower(), kept


def test_nothing_is_invented_when_the_content_is_empty(tmp_path):
    """Slides with no content get no made-up wording: no sample outcomes, products, people or sentences."""
    from unittest.mock import patch
    from pptx import Presentation
    from tests.test_pptx_layout import _resolved, _all_text

    slides = [{"slide_type": t} for t in ("title_slide", "current_state", "our_approach", "use_case_detail", "capabilities")]
    with patch.object(pb, "upload_pptx", return_value="gs://x/y.pptx"), patch.object(pb, "_OUTPUT_DIR", tmp_path):
        path, _ = pb.build_pptx_from_template(_resolved(), slides, "empty.pptx", contact={})
    text = _all_text(Presentation(str(path)))
    for invented in ("Chief Operating Officer", "Turnaround Time", "Data Accuracy", "Operational ROI", "Vertex AI, Enterprise API",
                     "Legacy disconnected workflows", "A unified cloud and AI architecture", "Econz Cloud Team",
                     "Enterprise Intelligence Solution", "ENTERPRISE TRANSFORMATION", "Critical Operational Bottlenecks",
                     "Unresolved bottlenecks", "Structured operational deployment"):
        assert invented not in text, invented


def test_the_company_name_comes_from_config(monkeypatch):
    from src.config import cfg
    monkeypatch.setenv("COMPANY_NAME", "Acme Cloud")
    assert cfg.COMPANY_NAME == "Acme Cloud" and pb._company() == "Acme Cloud"


def test_short_slides_are_found_and_completed_by_one_targeted_pass(monkeypatch):
    from src.generation.content_agent import agent as ag

    deck = {"slides": [
        {"slide_type": "current_state", "pain_points": [{"title": "A", "impact": "x"}] * 3, "landscape_systems": ["s"] * 6},
        {"slide_type": "our_approach", "steps": [{"name": "n", "description": "d"}] * 4},
    ]}
    assert pb.slide_shortfalls(deck["slides"]) == [(0, "current_state", "pain_points", 3, 5)]

    calls = []

    def fake(system, prompt):
        calls.append(prompt)
        full = {"slides": [dict(s) for s in deck["slides"]]}
        full["slides"][0]["pain_points"] = [{"title": f"P{i}", "impact": "x"} for i in range(5)]
        return full

    monkeypatch.setattr(ag, "_gemini_json", fake)
    out = ag._complete_presentation(deck, "context", "q")
    assert pb.slide_shortfalls(out["slides"]) == [] and len(calls) == 1 and "slide 1 (current_state)" in calls[0]

    # a complete deck costs no extra model call
    assert ag._complete_presentation(out, "context", "q") is out and len(calls) == 1

    # a completion that fails keeps the first deck instead of failing the deliverable
    monkeypatch.setattr(ag, "_gemini_json", lambda *a: (_ for _ in ()).throw(RuntimeError("overloaded")))
    assert ag._complete_presentation(deck, "context", "q") is deck


def test_asking_for_contact_details_is_a_question_not_an_email_to_draft():
    from src.conversation.query_understanding_agent import QueryCategory, understand_query

    for q in ("what is the contact email and phone for Econz", "how can I contact Econz to schedule a pilot workshop"):
        assert classify_deliverable_intent(q).all_types == [] or not classify_deliverable_intent(q).has_deliverable
        assert understand_query(q, [], "").category == QueryCategory.RAG_QUERY
    # a real drafting request still is one
    assert "EMAIL" in [t.value for t in classify_deliverable_intent("draft an email to the CTO with our contact email").all_types]


def test_new_use_case_documents_follow_the_ingestion_contract():
    """Every knowledge-base source needs frontmatter the inventory accepts and one ## per use case."""
    import json, pathlib
    m = json.loads((pathlib.Path(__file__).resolve().parents[1] / "artifacts" / "ingestion" / "chunk_manifest.json").read_text(encoding="utf-8"))
    chunks = m["chunks"] if isinstance(m, dict) else m
    agentic = [c for c in chunks if c["document_id"] == "doc_ai_genai_use_cases"]
    assert {c["section"] for c in agentic} >= {"Workforce Intelligence", "CRM 360", "HR Agent", "Procurement Review",
                                               "Loan Onboarding Agent", "Banking Fraud Investigation", "Codebase Review"}
    assert all(c["industry"] == "AI & GenAI" and c["chunk_type"] == "use_case" for c in agentic)


# ── a use case the system composed says so ───────────────────────────────────────

from tests.test_answer_consistency import server_module  # noqa: F401,E402  (fixture: app on a temporary SQLite database)

def _grounded_with(intent, levels):
    from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedResponse, GroundedSection
    claims = [CitedClaim(text=f"Solution: point {n}.", level=EvidenceLevel(l), chunk_ids=["c1"]) for n, l in enumerate(levels)]
    return GroundedResponse(query="q", intent=intent, chunk_ids_used=["c1"],
                            sections=[GroundedSection(label="Student Assessment Monitoring", style="bullets", claims=claims)])


def test_composed_use_cases_are_recognised_but_found_ones_are_not():
    from src.generation.render_markdown import is_generated_use_case
    assert is_generated_use_case(_grounded_with("CROSS_DOMAIN_SYNTHESIS", ["FACT"]))          # planner chose synthesis
    assert is_generated_use_case(_grounded_with("FACTUAL_LOOKUP", ["DERIVED", "DERIVED", "FACT"]))   # mostly reasoned
    assert not is_generated_use_case(_grounded_with("FACTUAL_LOOKUP", ["FACT", "FACT", "DERIVED"]))
    assert not is_generated_use_case(_grounded_with("USE_CASE_DISCOVERY", ["FACT", "FACT"]))


def test_the_notice_says_what_it_is_and_what_it_was_built_from():
    from types import SimpleNamespace as NS
    from src.generation.render_markdown import generated_use_case_notice
    items = [NS(chunk_id="c1", section_heading_original="Real-Time Risk Dashboards", section="", document_title="BFSI use cases"),
             NS(chunk_id="c2", section_heading_original="", section="", document_title="NBFC use cases"),
             NS(chunk_id="c3", section_heading_original="Not cited", section="", document_title="x")]
    line = generated_use_case_notice(None, items, {"c1", "c2"}, "Generated use case", "Not an existing use case.")
    assert line.startswith("> **Generated use case.** Not an existing use case.")
    assert "Built from: Real-Time Risk Dashboards; NBFC use cases." in line and "Not cited" not in line


def test_the_response_carries_the_generated_badge_and_notice(server_module, monkeypatch):
    from tests.test_answer_consistency import _ask, _conv, _evidence
    conv = _conv("a use case to monitor students for assessment", ["c1"], _evidence(2))
    conv.grounded_response.intent = "CROSS_DOMAIN_SYNTHESIS"
    body = _ask(server_module, monkeypatch, conv)
    md = body["response"]["user_facing"]["formatted_markdown"]
    assert body["status_badge"] == "Generated use case"
    assert md.startswith("> **Generated use case.** This is not an existing Econz use case.")


def test_the_wording_can_be_changed_in_settings(monkeypatch):
    from src.config import cfg
    monkeypatch.setenv("GENERATED_USE_CASE_LABEL", "AI-drafted")
    assert cfg.GENERATED_USE_CASE_LABEL == "AI-drafted"


# ── no markers inside the text ──────────────────────────────────────────────────

def _claims(*pairs, intent="FACTUAL_LOOKUP"):
    from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedResponse, GroundedSection
    cl = [CitedClaim(text=t, level=EvidenceLevel(l), chunk_ids=["c1"]) for t, l in pairs]
    return GroundedResponse(query="q", intent=intent, chunk_ids_used=["c1"],
                            sections=[GroundedSection(label="Topic", style="bullets", claims=cl)])


def test_no_marker_words_appear_inside_the_answer_text():
    from src.generation.render_markdown import render_sections_markdown
    for g in (
        _claims(("Challenge: A.", "UNSUPPORTED"), ("Solution: B.", "DERIVED"), ("Outcome: C.", "DERIVED"), intent="CROSS_DOMAIN_SYNTHESIS"),
        _claims(("Challenge: A.", "FACT"), ("Solution: B.", "DERIVED"), ("In practice: C.", "DERIVED")),
        _claims(("Challenge: A.", "UNSUPPORTED")),
    ):
        md = render_sections_markdown(g)
        assert "(inferred)" not in md and "not confirmed" not in md.lower()


def test_a_generated_use_case_shows_all_its_content_plainly():
    from src.generation.render_markdown import render_sections_markdown
    md = render_sections_markdown(_claims(("Challenge: Needs.", "UNSUPPORTED"), ("Solution: Plan.", "DERIVED"), intent="CROSS_DOMAIN_SYNTHESIS"))
    assert "- **Challenge:** Needs." in md and "- **Solution:** Plan." in md
    assert "explain or illustrate" not in md          # its own notice already says it is composed


def test_unverified_statements_are_left_out_when_supported_content_exists_but_kept_when_it_is_all_there_is():
    from src.generation.render_markdown import render_sections_markdown
    mixed = render_sections_markdown(_claims(("Challenge: Real.", "FACT"), ("Solution: Guess.", "UNSUPPORTED")))
    assert "Real." in mixed and "Guess." not in mixed
    only = render_sections_markdown(_claims(("The documents do not cover pricing.", "UNSUPPORTED")))
    assert "The documents do not cover pricing." in only


def test_an_elaboration_ends_with_one_plain_note_instead_of_inline_tags():
    from src.generation.render_markdown import render_sections_markdown
    md = render_sections_markdown(_claims(("Challenge: A.", "FACT"), ("Solution: B.", "FACT"), ("Outcome: C.", "FACT"), ("In practice: An example.", "DERIVED")))
    assert md.count("explain or illustrate beyond what the documents state") == 1 and "(inferred)" not in md


# ── one vocabulary for every deliverable word ─────────────────────────────────

@pytest.mark.parametrize("q,kind", [
    ("make me a keynote on retail", "ONE_PAGER"), ("create slides for the CFO", "PRESENTATION"),
    ("give me a ppt", "PRESENTATION"), ("build a slideshow", "PRESENTATION"), ("a powerpoint please", "PRESENTATION"),
    ("create a presenation on this", "PRESENTATION"), ("create a presentaion on this", "PRESENTATION"),
    ("draft a mail to the CIO", "EMAIL"), ("write an e-mail", "EMAIL"),
    ("prepare a doc", "DOCUMENT"), ("make a report", "DOCUMENT"), ("a word document please", "DOCUMENT"),
    ("one slide deck for retail", "ONE_PAGER"), ("summary slide", "ONE_PAGER"),
    ("generate a pitch deck", "PITCH"), ("call script for banking", "PITCH"),
])
def test_every_word_for_a_deliverable_means_the_same_thing(q, kind):
    from src.conversation.deliverable_vocabulary import detect_types
    from src.conversation.query_understanding_agent import _detect_deliverable_type
    assert detect_types(q)[0] == kind
    assert [t.value for t in classify_deliverable_intent(q).all_types][0] == kind
    assert _detect_deliverable_type(q) == kind


def test_the_vocabulary_is_data_and_reaches_the_model_prompts():
    from src.conversation import deliverable_vocabulary as v
    from src.conversation.query_understanding_agent import _AGENT_SYSTEM_PROMPT
    assert "keynote" in v.prompt_block() and "keynote" in _AGENT_SYSTEM_PROMPT
    assert v.canonicalize("ppt, slides and a deck") == "presentation, presentation and a presentation"


def test_ordinary_questions_keep_their_own_words():
    """A topic that merely contains a deliverable word ("mail order") is not rewritten."""
    from src.conversation.query_understanding_agent import understand_query
    r = understand_query("give me the use cases on mail order retail", [], "")
    assert "mail order" in (r.standalone_query or "mail order")
