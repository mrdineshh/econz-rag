"""
tests/test_pptx_layout.py

Presentation layout: text fits its boxes, one type scale across slides, the footer reads "Econz",
the architecture and recommended-next-steps slides are present, and the closing slide carries the
signed-in user's name and email. Uses the local copy of the deck template; no network.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from pptx import Presentation

from src.generation.content_agent.template_resolver import ResolvedTemplate
from src.output import pptx_builder as pb

TEMPLATE = Path(__file__).resolve().parents[1] / "templates" / "presentations" / "econz_use_case_deck_master_template.pptx"

LONG = (
    "Disconnected field systems force manual reconciliation of timesheets, job logs and payroll feeds, "
    "which delays reporting, hides overtime leakage and leaves supervisors without a single trusted view "
    "of where hours are going across hundreds of sites."
)

SLIDES = [
    {"slide_type": "title_slide", "title": "Workforce Intelligence for Field Operations", "subtitle": "Unified, AI-assisted visibility",
     "customer_or_topic": "Construction"},
    {"slide_type": "current_state", "title": "THE CHALLENGE", "subtitle": "Manual reconciliation slows every decision",
     "pain_points": [{"title": f"Pain {i} " + "very long title " * 3, "impact": LONG} for i in range(5)],
     "landscape_systems": ["ERP", "Payroll", "GPS", "Timesheets"], "callout": LONG},
    {"slide_type": "our_approach", "title": "OUR APPROACH", "subtitle": "Four steps from data to decisions",
     "steps": [{"name": n, "description": LONG} for n in ("Assess", "Architect", "Deliver", "Evolve")], "key_message": LONG},
    {"slide_type": "use_case_detail", "title": "USE CASE DETAIL", "subtitle": "Workforce analytics", "the_problem": LONG,
     "what_it_does": [LONG, LONG, LONG], "who_decides": "COO", "outcomes": ["Cycle time", "Accuracy", "Cost", "Effort"],
     "products": "BigQuery, Vertex AI"},
    {"slide_type": "architecture_glance", "title": "ARCHITECTURE AT A GLANCE", "subtitle": "How the data flows",
     "flow": [{"name": n, "tech": t, "description": LONG} for n, t in
              (("Capture", "Pub/Sub"), ("Ingest", "Dataflow"), ("Analyse", "BigQuery"), ("Reason", "Vertex AI"), ("Act", "Looker"))],
     "caption": "Every stage is event driven and auditable."},
    {"slide_type": "next_steps", "title": "NEXT STEPS", "subtitle": "Engagement plan",
     "phases": [{"title": f"Phase {i}", "timeline": "Weeks 1-2", "activities": [LONG, LONG]} for i in range(3)]},
    {"slide_type": "recommended_next_steps", "title": "RECOMMENDED NEXT STEPS", "subtitle": "What we suggest",
     "recommendations": [{"title": "Run a discovery", "reason": LONG}, {"title": "Pilot one site", "reason": "Prove value."},
                         {"title": "Plan the rollout", "reason": "Sequence the remaining sites."}]},
]
CONTACT = {"name": "Asha Rao", "email": "asha.rao@example.com"}


def _resolved():
    layouts = [{"layout_key": k, "source_slide_index": v, "slot_metadata": {}} for k, v in pb._LAYOUT_DEFAULT_SLIDE_INDICES.items()]
    return ResolvedTemplate(template_id="t", template_type="presentation", local_path=TEMPLATE, layouts=layouts, is_available=True)


@pytest.fixture(scope="module")
def deck(tmp_path_factory):
    with patch.object(pb, "upload_pptx", return_value="gs://x/y.pptx"), patch.object(pb, "_OUTPUT_DIR", tmp_path_factory.mktemp("out")):
        path, _ = pb.build_pptx_from_template(_resolved(), SLIDES, "layout_test.pptx", contact=CONTACT)
    return Presentation(str(path))


def _texts(slide):
    return [s.text_frame.text for s in slide.shapes if s.has_text_frame]


def _all_text(prs):
    return "\n".join(t for s in prs.slides for t in _texts(s))


def test_text_helpers_fit_and_trim():
    lines, size = pb._fit_text([LONG], "body", 150, 40)
    assert size >= pb.TYPE_SCALE["body"]["floor"]
    assert pb._fits(lines, size, 150, 40)
    assert lines[0].endswith("…")
    # a heading never shrinks
    assert pb._fit_text(["Short title"], "heading", 400, 60)[1] == pb.TYPE_SCALE["heading"]["size"]


def test_footer_reads_econz_only(deck):
    text = _all_text(deck).lower()
    assert "standard template" not in text
    assert any(t.strip() == "Econz" for s in deck.slides for t in _texts(s))


def test_new_slides_present_in_order(deck):
    blob = [" ".join(_texts(s)).upper() for s in deck.slides]
    arch = next(i for i, b in enumerate(blob) if "ARCHITECTURE AT A GLANCE" in b)
    recs = next(i for i, b in enumerate(blob) if "RECOMMENDED NEXT STEPS" in b)
    detail = next(i for i, b in enumerate(blob) if "USE CASE DETAIL" in b)
    assert detail < arch < recs
    assert "CAPTURE" in blob[arch] and "ACT" in blob[arch] and "PUB/SUB" in blob[arch]
    assert "RUN A DISCOVERY" in blob[recs].upper()
    assert recs < len(blob) - 1          # the closing slide follows


def test_closing_slide_has_logged_in_contact(deck):
    last = " ".join(_texts(deck.slides[len(deck.slides) - 1]))
    assert "Asha Rao" in last and "asha.rao@example.com" in last
    assert "[" not in last


def test_no_template_placeholders_left(deck):
    text = _all_text(deck)
    for bad in ("Pain point one", "System A", "Capability one", "Activity or deliverable", "Phase one", "[Name]", "[email]"):
        assert bad.lower() not in text.lower(), bad


def test_page_numbers_follow_final_order(deck):
    for number, slide in enumerate(deck.slides, start=1):
        nums = [s.text_frame.text.strip() for s in slide.shapes
                if s.has_text_frame and s.text_frame.text.strip().isdigit() and s.top >= 4_700_000 and s.left > 8_000_000]
        assert nums in ([], [str(number)]), (number, nums)


def test_every_text_box_fits_and_uses_the_type_scale(deck):
    sizes = {float(v["size"]) for v in pb.TYPE_SCALE.values()} | {
        s / 2 for s in range(2 * 9, 2 * 33)   # fitted body/display sizes in 0.5pt steps
    }
    for n, slide in enumerate(deck.slides, start=1):
        for shp in slide.shapes:
            if not shp.has_text_frame or not shp.text_frame.text.strip():
                continue
            width_pt, height_pt = pb._frame_metrics(shp)
            for p in shp.text_frame.paragraphs:
                for r in p.runs:
                    if r.font.size is not None:
                        assert r.font.size.pt in sizes, (n, shp.name, r.font.size.pt)
            runs = [r for p in shp.text_frame.paragraphs for r in p.runs if r.font.size]
            if runs:
                size = runs[0].font.size.pt
                lines = [p.text for p in shp.text_frame.paragraphs if p.text.strip()]
                assert pb._fits(lines, size, width_pt, height_pt), (n, shp.name, size, lines[:1])


def test_heading_and_subheading_sizes_are_consistent_across_slides(deck):
    heading_sizes = set()
    for slide in list(deck.slides)[1:-1]:
        for shp in slide.shapes:
            if shp.has_text_frame and shp.top == 502920 and shp.text_frame.text.strip():
                runs = [r for p in shp.text_frame.paragraphs for r in p.runs if r.font.size]
                heading_sizes.add(runs[0].font.size.pt)
    assert heading_sizes == {float(pb.TYPE_SCALE["heading"]["size"])}


def test_required_slides_are_derived_when_the_model_omits_them():
    slides = pb._ensure_required_slides([
        {"slide_type": "our_approach", "steps": [{"name": "Assess", "description": "Look at current state."}]},
        {"slide_type": "next_steps", "phases": [{"title": "Discovery", "timeline": "Weeks 1-2", "activities": ["Workshop"]}]},
    ])
    kinds = [s["slide_type"] for s in slides]
    assert pb.ARCHITECTURE_GLANCE in kinds and pb.RECOMMENDED_NEXT_STEPS in kinds



def test_cards_in_a_row_share_one_size(deck):
    """The five pain-point titles, and the five impact lines, each use a single font size."""
    slide = list(deck.slides)[1]
    def sizes_for(prefix):
        out = set()
        for shp in slide.shapes:
            if shp.has_text_frame and shp.text_frame.text.startswith(prefix):
                out |= {r.font.size.pt for p in shp.text_frame.paragraphs for r in p.runs if r.font.size}
        return out
    assert len(sizes_for("Pain ")) == 1
    assert len(sizes_for("Disconnected field systems")) == 1


def test_a_long_heading_is_kept_whole():
    lines, size = pb._fit_text(["Critical Operational Bottlenecks & Friction Points"], "heading", 533, 62)
    assert lines == ["Critical Operational Bottlenecks & Friction Points"] and size == pb.TYPE_SCALE["heading"]["size"]


def test_fit_assessment_is_never_in_a_deck(tmp_path):
    from unittest.mock import patch

    slides = [*SLIDES, {"slide_type": "fit_assessment", "title": "FIT ASSESSMENT", "subtitle": "Fit matrix"}]
    with patch.object(pb, "upload_pptx", return_value="gs://x/y.pptx"), patch.object(pb, "_OUTPUT_DIR", tmp_path):
        path, _ = pb.build_pptx_from_template(_resolved(), slides, "nofit.pptx", contact=CONTACT)
    text = _all_text(Presentation(str(path))).upper()
    assert "FIT ASSESSMENT" not in text and "FIT MATRIX" not in text


def test_the_deck_prompt_no_longer_offers_a_fit_assessment_slide():
    from src.generation.content_agent.agent import _build_presentation_system_prompt

    prompt = _build_presentation_system_prompt(_resolved(), 7)
    assert "fit_assessment" not in prompt


# ── Chips and pills: labels are centred in their pill ───────────────────────────

CHIP_SLIDES = [
    {"slide_type": "current_state", "title": "THE CHALLENGE", "subtitle": "Fragmented data disrupts operations",
     "pain_points": [{"title": f"Pain {i}", "impact": "Unplanned downtime hurts service."} for i in range(5)],
     "landscape_systems": ["SCADA systems", "Sensors", "PLCs", "Operational Technology", "Maintenance Logs", "Spreadsheets"],
     "callout": "Existing operational data is siloed."},
    {"slide_type": "use_case_detail", "title": "USE CASE DETAIL", "subtitle": "Predictive equipment maintenance",
     "the_problem": "Equipment failures disrupt service.", "what_it_does": ["Connects sensors to cloud", "Models failures"],
     "who_decides": "Operations Director",
     "outcomes": ["Reduced downtime", "Lower repair costs", "Better guest experience", "Faster maintenance"],
     "products": "BigQuery, Vertex AI"},
]


@pytest.fixture(scope="module")
def chip_deck(tmp_path_factory):
    with patch.object(pb, "upload_pptx", return_value="gs://x/y.pptx"), patch.object(pb, "_OUTPUT_DIR", tmp_path_factory.mktemp("chips")):
        path, _ = pb.build_pptx_from_template(_resolved(), CHIP_SLIDES, "chips.pptx", contact=CONTACT)
    return Presentation(str(path))


def _chips(deck, labels):
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN   # noqa: F401  (imported for the assertions below)
    found = {}
    for slide in deck.slides:
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip() in labels:
                found[shape.text_frame.text.strip()] = shape
    return found


def test_landscape_chips_and_outcome_pills_are_centred_in_their_pill(chip_deck):
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    labels = {"SCADA systems", "Sensors", "PLCs", "Operational Technology", "Maintenance Logs", "Spreadsheets",
              "Reduced downtime", "Lower repair costs", "Better guest experience", "Faster maintenance"}
    chips = _chips(chip_deck, labels)
    assert set(chips) == labels
    for label, shape in chips.items():
        tf = shape.text_frame
        assert tf.vertical_anchor == MSO_ANCHOR.MIDDLE, label
        assert all(p.alignment == PP_ALIGN.CENTER for p in tf.paragraphs), label


def test_labels_within_the_pill_limit_are_not_cut(chip_deck):
    text = _all_text(chip_deck)
    for label in ("Better guest experience", "Operational Technology", "Maintenance Logs"):
        assert label in text
    assert "…" not in text


def test_one_font_size_per_row_of_pills(chip_deck):
    labels = {"Reduced downtime", "Lower repair costs", "Better guest experience", "Faster maintenance"}
    sizes = {r.font.size.pt for s in _chips(chip_deck, labels).values() for p in s.text_frame.paragraphs for r in p.runs}
    assert len(sizes) == 1
    labels = {"SCADA systems", "Sensors", "PLCs", "Operational Technology", "Maintenance Logs", "Spreadsheets"}
    sizes = {r.font.size.pt for s in _chips(chip_deck, labels).values() for p in s.text_frame.paragraphs for r in p.runs}
    assert len(sizes) == 1


def test_a_chip_label_never_touches_the_pill_edge(chip_deck):
    shape = _chips(chip_deck, {"Reduced downtime"})["Reduced downtime"]
    assert shape.text_frame.margin_left > 0 and shape.text_frame.margin_right > 0


def test_running_text_keeps_its_top_anchor(deck):
    from pptx.enum.text import MSO_ANCHOR
    body = [s for slide in deck.slides for s in slide.shapes
            if s.has_text_frame and s.text_frame.text.startswith("Disconnected field systems")]
    assert body and all(s.text_frame.vertical_anchor == MSO_ANCHOR.TOP for s in body)
