"""A one-pager is a concise DOCUMENT: same generator, same template, delivered as a document."""
from __future__ import annotations

from src.generation.content_agent import agent as ag
from src.generation.content_agent.models import DeliverableType
from src.generation.content_agent.template_resolver import ResolvedTemplate, TemplateResolver

DOC = {
    "document_title": "Campus assistant brief",
    "customer_name": "A university",
    "executive_summary": "Econz builds a campus assistant that answers student questions on admissions and support.",
    "solution_components": [{"component": "Assistant", "what_it_does": "Answers questions from approved documents.", "products": "Vertex AI"}],
    "implementation_plan": [{"phase": "Discover", "timeline": "Weeks 1-2", "activities": "Map the questions students ask most."}],
    "expected_outcomes": ["Faster answers for students and fewer repeat enquiries for staff."],
}


def _run(monkeypatch, dtype):
    seen = {}

    def fake_json(system, user):
        seen["user"], seen["system"] = user, system
        return dict(DOC)

    monkeypatch.setattr(ag, "_gemini_json", fake_json)
    out = ag.run_content_agent(
        deliverable_type=dtype, generation_view=[], lineage_view=[],
        template=ResolvedTemplate(template_type="document", is_available=True),
        query="one pager for a university", industry="Education",
    )
    return out, seen


def test_one_pager_is_generated_as_a_concise_document(monkeypatch):
    out, seen = _run(monkeypatch, DeliverableType.ONE_PAGER)
    assert out.type == DeliverableType.DOCUMENT          # the UI and the DOCX builder see a document
    assert out.validation_status == "PASS", out.validation_issues
    assert "ONE-PAGE solution brief" in seen["system"]
    assert out.content["_format"] == "one_pager"          # the file builder lays this out on one page


def test_a_normal_document_is_not_condensed(monkeypatch):
    out, seen = _run(monkeypatch, DeliverableType.DOCUMENT)
    assert out.type == DeliverableType.DOCUMENT
    assert "ONE-PAGE solution brief" not in seen["system"]
    assert "_format" not in out.content


def test_one_pager_resolves_the_document_template(monkeypatch):
    asked = {}

    def fake_db(cls, template_type, dt_enum):
        asked["type"] = template_type
        return ResolvedTemplate(template_type=template_type, is_available=True)

    monkeypatch.setattr(TemplateResolver, "_resolve_db_template", classmethod(fake_db))
    TemplateResolver.resolve(DeliverableType.ONE_PAGER)
    assert asked["type"] == "document"
    TemplateResolver.resolve("one_pager")
    assert asked["type"] == "document"


# ── the single-page layout ────────────────────────────────────────────────────

from pathlib import Path

import docx

from src.output import one_pager_builder as op

LOCAL_DOC_TEMPLATE = Path(__file__).resolve().parents[1] / "templates" / "documents" / "econz_standard_doc_template.docx"
LONG = ("Econz designs and deploys a grounded campus assistant on Google Cloud that answers student and staff "
        "questions from the institution's own documents, speeding up every response across admissions and support.")
FULL = {
    "document_title": "AI Campus Assistant for Universities on Google Cloud",
    "document_subtitle": "A grounded conversational assistant for admissions and student support",
    "customer_name": "Higher education",
    "executive_summary": LONG * 3,
    "solution_components": [{"component": f"Component {i}", "what_it_does": LONG, "products": "Vertex AI, BigQuery, Cloud Run, Looker"} for i in range(6)],
    "implementation_plan": [{"phase": f"0{i}  Phase {i}: Discovery", "timeline": "Weeks 1-2", "activities": LONG * 2} for i in range(1, 5)],
    "expected_outcomes": [LONG * 2] * 6,
}


def _resolved():
    return ResolvedTemplate(template_type="document", local_path=LOCAL_DOC_TEMPLATE, is_available=True)


def test_content_is_trimmed_to_a_page_budget():
    c = op.fit_to_page(op.normalise_content(FULL))
    assert op.estimate_height_pt(c) <= op.HEIGHT_BUDGET_PT
    assert len(c["components"]) <= op.MAX_COMPONENTS and len(c["phases"]) <= op.MAX_PHASES and len(c["outcomes"]) <= op.MAX_OUTCOMES
    assert len(c["summary"]) <= op.LIMITS["summary"]


def test_one_pager_docx_has_every_required_block(tmp_path):
    path = op.build_one_pager_docx(FULL, title="x", contact={"name": "Asha Rao", "email": "asha@example.com"},
                                   output_path=tmp_path / "one.docx", resolved=_resolved())
    d = docx.Document(str(path))
    text = "\n".join([p.text for p in d.paragraphs] + [c.text for t in d.tables for r in t.rows for c in r.cells]).upper()
    for needle in ("CORE VALUE PROPOSITION", "SOLUTION COMPONENTS", "DELIVERY PHASES", "OUTCOMES",
                   "ASHA RAO", "ASHA@EXAMPLE.COM", "AI CAMPUS ASSISTANT"):
        assert needle in text, needle
    # the template's multi-page body (cover, contents, 11 sections) is gone: only the brief's own tables remain
    assert len(d.tables) == 3
    assert "w:drawing" not in d.element.body.xml        # no logo in the body: the template header supplies the single logo
    assert "[DOCUMENT TITLE]" not in "\n".join(p.text for p in d.sections[0].footer.paragraphs).upper()
    assert not any(p.runs and "page_break" in p._p.xml.lower() for p in d.paragraphs)


def test_one_pager_without_a_signed_in_user_still_builds(tmp_path):
    path = op.build_one_pager_docx(FULL, output_path=tmp_path / "anon.docx", resolved=_resolved())
    assert path.exists()


def test_the_page_does_not_end_with_a_default_sized_empty_paragraph(tmp_path):
    """A body ending in a table gets an 11 pt paragraph from Word / Google Docs, which pushed a blank page 2."""
    path = op.build_one_pager_docx(FULL, output_path=tmp_path / "end.docx", resolved=_resolved())
    body = docx.Document(str(path)).element.body
    blocks = [c for c in body if not c.tag.endswith("}sectPr")]
    last, before = blocks[-1], blocks[-2]
    assert before.tag.endswith("}tbl")                      # the contact band
    assert last.tag.endswith("}p") and not "".join(last.itertext()).strip()
    spacing = last.find(".//{*}spacing")
    assert spacing.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}lineRule") == "exact"
    assert int(spacing.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}line")) <= 40   # <= 2 pt
    assert body[-1].tag.endswith("}sectPr")                 # the section settings stay last


def test_no_other_empty_paragraph_trails_the_content(tmp_path):
    path = op.build_one_pager_docx(FULL, output_path=tmp_path / "empties.docx", resolved=_resolved())
    body = docx.Document(str(path)).element.body
    blocks = [c for c in body if not c.tag.endswith("}sectPr")]
    trailing_empty = 0
    for c in reversed(blocks):
        if c.tag.endswith("}p") and not "".join(c.itertext()).strip():
            trailing_empty += 1
        else:
            break
    assert trailing_empty == 1                              # only the 1 pt closing paragraph
