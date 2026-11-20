"""
tests/test_attachment_visuals.py

Charts, diagrams and pictures INSIDE an attached PDF, Word or PowerPoint file carry information the text does not. A PowerPoint chart is
read exactly from its own data (no model call); pictures and charts in a PDF or Word file are described by the model and added after the
text, labelled as visual content. It is an enrichment only: if it cannot run, the file is used with its text exactly as before.
"""
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.attachments import extract as ex

BODY = "Quarterly review of the claims team. " * 12                       # enough text to count as a text document


def _png(size=(400, 300), color=(30, 90, 160)):
    from PIL import Image, ImageDraw
    import random
    rnd = random.Random(1)
    img = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(img)
    for _ in range(2500):                                                 # noise, so the picture is a real size and not an icon
        x, y = rnd.randrange(size[0]), rnd.randrange(size[1])
        draw.rectangle([x, y, x + 6, y + 6], fill=(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256)))
    out = io.BytesIO()
    img.save(out, "PNG")
    return out.getvalue()


def _docx(body=BODY, picture=None):
    from docx import Document
    from docx.shared import Inches
    doc = Document()
    doc.add_paragraph(body)
    if picture:
        doc.add_picture(io.BytesIO(picture), width=Inches(4))
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def _pptx_with_chart():
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE
    from pptx.util import Inches
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "Claims cost"
    data = CategoryChartData()
    data.categories = ["Q1", "Q2", "Q3"]
    data.add_series("Cost per claim", (120.5, 98, 74))
    data.add_series("Claims handled", (1000, 1200, 1500))
    slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(1), Inches(1.5), Inches(6), Inches(4), data)
    out = io.BytesIO()
    prs.save(out)
    return out.getvalue()


def _pdf(text):
    """A tiny valid one-page PDF holding `text` (there is no PDF writer in the test environment)."""
    stream = f"BT /F1 12 Tf 40 700 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = b"%PDF-1.4\n", []
    for n, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % n + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return out + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, xref)


class _Model:
    """A stand-in for Gemini that records what it was sent."""

    def __init__(self, reply="Page 2: bar chart, claims cost per quarter: Q1 120, Q2 98, Q3 74 (falling).", fail=False):
        self.reply, self.fail, self.calls = reply, fail, []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, **kw):
        self.calls.append(kw)
        if self.fail:
            raise RuntimeError("model down")
        return SimpleNamespace(text=self.reply)


@pytest.fixture()
def model(monkeypatch):
    fake = _Model()
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: fake)
    return fake


# ── PowerPoint charts: exact, no model ────────────────────────────────────────

def test_a_powerpoint_chart_is_read_from_its_own_numbers_with_no_model_call(model):
    att = ex.extract_attachment("claims.pptx", _pptx_with_chart())
    assert "Categories: Q1, Q2, Q3" in att.text
    assert "Series Cost per claim: 120.5, 98, 74" in att.text and "Series Claims handled: 1000, 1200, 1500" in att.text
    assert model.calls == []                                           # the chart data needed no vision call


# ── Word and PDF pictures: described by the model ─────────────────────────────

def test_a_picture_in_a_word_file_is_described_and_added_after_the_text(model):
    att = ex.extract_attachment("review.docx", _docx(picture=_png()))
    assert att.text.startswith("Quarterly review of the claims team.")
    assert "[Visual content in this file" in att.text and "Q1 120, Q2 98, Q3 74" in att.text
    assert len(model.calls) == 1 and len(model.calls[0]["contents"]) == 2          # one picture + the instruction
    assert "ONLY what the text does not carry" in model.calls[0]["contents"][-1]


def test_a_word_file_with_no_picture_costs_no_model_call(model):
    att = ex.extract_attachment("plain.docx", _docx())
    assert "Visual content" not in att.text and model.calls == []


def test_a_small_icon_is_not_sent_to_the_model(model):
    from PIL import Image
    tiny = io.BytesIO()
    Image.new("RGB", (16, 16), (0, 0, 0)).save(tiny, "PNG")
    att = ex.extract_attachment("icons.docx", _docx(picture=tiny.getvalue()))
    assert "Visual content" not in att.text and model.calls == []


def test_a_word_file_that_is_only_a_picture_is_still_read(model):
    att = ex.extract_attachment("scan.docx", _docx(body=" ", picture=_png()))          # no text at all
    assert att.text.startswith("[Visual content") and "Q1 120" in att.text


def test_a_pdf_whose_text_mentions_a_figure_is_read_for_its_charts(model):
    att = ex.extract_attachment("report.pdf", _pdf("Figure 1 shows claims cost per quarter for the whole claims team. " * 5))
    assert "Q1 120" in att.text and "Visual content" in att.text
    assert len(model.calls) == 1


def test_a_text_only_pdf_costs_no_model_call(model):
    att = ex.extract_attachment("memo.pdf", _pdf("The claims team met on Monday and agreed the new staffing plan for the quarter. " * 6))
    assert "Visual content" not in att.text and model.calls == []


# ── it never makes things worse ───────────────────────────────────────────────

def test_if_the_model_cannot_read_the_pictures_the_file_is_used_as_before(monkeypatch):
    fake = _Model(fail=True)
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: fake)
    att = ex.extract_attachment("review.docx", _docx(picture=_png()))
    assert att.text.strip() == BODY.strip() and "Visual content" not in att.text and len(fake.calls) == 1


@pytest.mark.parametrize("reply", ["NONE", "none.", "  ", ""])
def test_nothing_to_describe_adds_nothing(monkeypatch, reply):
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: _Model(reply=reply))
    att = ex.extract_attachment("review.docx", _docx(picture=_png()))
    assert "Visual content" not in att.text


def test_the_picture_descriptions_survive_when_a_long_body_is_cut(monkeypatch, model):
    long_body = "word " * 9000                                         # far over the per-file limit
    att = ex.extract_attachment("long.docx", _docx(body=long_body, picture=_png()))
    assert len(att.text) <= ex.MAX_CHARS_PER_FILE and att.truncated
    assert att.text.rstrip().endswith("(falling).") and "Q1 120" in att.text      # the description is kept, the body is what is cut


def test_a_scanned_pdf_is_not_read_twice(monkeypatch, model):
    monkeypatch.setattr(ex, "_pdf_text", lambda data: "")             # no text layer
    monkeypatch.setattr(ex, "_gemini_read", lambda data, mime: "Page 1 transcribed, with a chart: Q1 120.")
    att = ex.extract_attachment("scan.pdf", b"%PDF-1.4 scanned")
    assert att.text == "Page 1 transcribed, with a chart: Q1 120." and model.calls == []


def test_the_visual_read_is_bounded():
    assert ex._VISUAL_MAX_IMAGES <= 6 and ex._VISUAL_MAX_PDF_PAGES <= 40 and ex._VISUAL_MAX_CHARS <= 6000
