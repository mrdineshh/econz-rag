"""
tests/test_pdf_to_markdown.py

PDF -> a DRAFT Markdown document for an administrator to review. What is checked: the PDF text is read for real (a tiny PDF is built here),
the fidelity check catches an invented number, invented wording, dropped content and a one-letter misreading, a model loop is detected and
retried without tables, and nothing unusable is returned. The model is replaced by a stand-in; its replies are chosen to force each path.
"""
from types import SimpleNamespace

import pytest

from src.ingestion import pdf_to_markdown as p2m

LINES = [
    "RAG Engine Detailed Fintech Use Case",
    "FIN-001 Fintech",
    "AI-Powered Fraud Detection",
    "Executive Summary",
    "Financial institutions process very high transaction volumes and traditional rule based controls create large alert queues.",
    "Build a layered fraud intelligence capability combining transaction features behavioral signals rules and machine learning scores.",
    "The system should prioritize suspicious events explain relevant signals and route cases to investigators.",
    "Potential Business Outcomes",
    "Reduce false positives by 30 percent and shorten investigation time from 45 minutes to 20 minutes.",
]


def make_pdf(lines=LINES) -> bytes:
    """A real, minimal one-page PDF whose text layer is `lines`."""
    stream = "BT /F1 11 Tf 40 760 Td 14 TL " + " ".join(f"({ln}) Tj T*" for ln in lines) + " ET"
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{obj}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode() + b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    return out + f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()


PDF_TEXT = " ".join(LINES)
FAITHFUL = """# RAG Engine Detailed Fintech Use Case

## AI-Powered Fraud Detection

## Executive Summary
Financial institutions process very high transaction volumes and traditional rule based controls create large alert queues.

Build a layered fraud intelligence capability combining transaction features behavioral signals rules and machine learning scores.

The system should prioritize suspicious events explain relevant signals and route cases to investigators.

## Potential Business Outcomes
Reduce false positives by 30 percent and shorten investigation time from 45 minutes to 20 minutes.
"""


class FakeModels:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def generate_content(self, **kw):
        self.calls.append(kw)
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        text, finish = item
        return SimpleNamespace(text=text, candidates=[SimpleNamespace(finish_reason=finish)])


def client(*replies):
    return SimpleNamespace(models=FakeModels(replies))


STOP = "FinishReason.STOP"
CUT = "FinishReason.MAX_TOKENS"


# ── reading the PDF ───────────────────────────────────────────────────────────

def test_the_text_of_a_real_pdf_is_read():
    text, pages = p2m.extract_text(make_pdf())
    assert pages == 1 and "Financial institutions process very high transaction volumes" in text and "45 minutes" in text


@pytest.mark.parametrize("data,why", [(b"", "not a PDF"), (b"hello world", "not a PDF"), (b"%PDF-1.4 garbage that is not a pdf", "could not be read")])
def test_a_file_that_is_not_a_usable_pdf_is_refused_with_a_reason(data, why):
    with pytest.raises(p2m.PdfError, match=why):
        p2m.extract_text(data)


def test_size_and_page_limits_are_enforced(monkeypatch):
    monkeypatch.setattr(p2m, "MAX_PDF_BYTES", 100)
    with pytest.raises(p2m.PdfError, match="limit"):
        p2m.extract_text(make_pdf())
    monkeypatch.setattr(p2m, "MAX_PDF_BYTES", 10_000_000)
    monkeypatch.setattr(p2m, "MAX_PAGES", 0)
    with pytest.raises(p2m.PdfError, match="pages"):
        p2m.extract_text(make_pdf())


# ── the fidelity check ────────────────────────────────────────────────────────

def test_a_faithful_draft_passes():
    f = p2m.fidelity(PDF_TEXT, FAITHFUL)
    # (the draft leaves out the ID line "FIN-001 Fintech" on purpose, so coverage is a little under 100%)
    assert f["status"] == "ok" and f["precision"] >= 0.99 and f["coverage"] >= 0.95 and f["unsupported_numbers"] == [] and f["reasons"] == []


def test_an_invented_number_is_always_flagged():
    f = p2m.fidelity(PDF_TEXT, FAITHFUL.replace("30 percent", "37 percent"))
    assert f["status"] == "review" and "37" in f["unsupported_numbers"] and "30" not in f["unsupported_numbers"]
    assert any("not in the PDF" in r and "37" in r for r in f["reasons"])
    assert p2m.fidelity(PDF_TEXT, FAITHFUL.replace("45 minutes", "1,45 minutes"))["unsupported_numbers"]


def test_a_thousands_separator_is_not_a_different_number():
    assert p2m.fidelity("alpha " * 30 + "revenue of 1,200,000 dollars", "alpha " * 30 + "revenue of 1200000 dollars")["unsupported_numbers"] == []


def test_invented_wording_lowers_precision_and_is_flagged():
    invented = FAITHFUL + "\n## Why Econz\nEconz guarantees industry leading accuracy through patented proprietary blockchain orchestration technology deployed worldwide.\n"
    f = p2m.fidelity(PDF_TEXT, invented)
    assert f["status"] == "review" and f["precision"] < 1.0 and "blockchain" in f["unknown_words"]


def test_dropped_content_lowers_coverage_and_is_flagged():
    f = p2m.fidelity(PDF_TEXT, "# RAG Engine Detailed Fintech Use Case\n\n## AI-Powered Fraud Detection\nFinancial institutions process transactions.\n")
    assert f["status"] == "review" and f["coverage"] < p2m.MIN_COVERAGE and any("dropped" in r for r in f["reasons"])


def test_a_one_letter_misreading_is_shown_to_the_reviewer():
    f = p2m.fidelity(PDF_TEXT + " GenAI platform", FAITHFUL + "\nGenAl platform\n")
    assert "genal" in f["unknown_words"]                                    # a percentage would hide this; the word list does not


def test_ai_read_as_al_is_caught_even_though_it_is_a_short_word():
    pdf = PDF_TEXT + " AI Proposal and Tender Assistant for GenAI teams"
    f = p2m.fidelity(pdf, FAITHFUL + "\nAl Proposal and Tender Assistant for GenAI teams\n")
    assert "Al" in f["unknown_words"]
    assert "AI" not in p2m.fidelity(pdf, FAITHFUL + "\nAI Proposal and Tender Assistant for GenAI teams\n")["unknown_words"]
    assert p2m.fidelity(pdf, FAITHFUL + "\nthe system and the AI Proposal\n")["unknown_words"] == []     # short words the PDF really has are fine


def test_a_pdf_without_a_text_layer_is_unverified_not_ok():
    f = p2m.fidelity("   ", FAITHFUL)
    assert f["status"] == "unverified" and f["precision"] is None and "scan" in f["reasons"][0]


# ── loops, fences, titles ─────────────────────────────────────────────────────

def test_a_cut_off_or_repeating_reply_is_a_loop():
    assert p2m.is_runaway("text", CUT) and p2m.is_runaway("| a |\n" + "-" * 80, STOP)
    assert not p2m.is_runaway("a normal table\n| a | b |\n| --- | --- |", STOP) and not p2m.is_runaway("", None)


def test_a_code_fence_around_the_markdown_is_removed():
    assert p2m.clean_markdown("```markdown\n# T\n\nbody\n```") == "# T\n\nbody\n"
    assert p2m.clean_markdown("# T\n") == "# T\n"


def test_ai_read_as_al_is_repaired_from_the_pdfs_own_text_and_the_repairs_are_listed():
    pdf = "AI and GenAI use AI-based tools. The AI team reviews every Alert and alerts daily for the platform."
    md = "# T\n\nAl and GenAl use Al-based tools. The Al team reviews every Alert and alerts daily. Al.\n"
    fixed, repairs = p2m.repair_misreads(md, pdf)
    assert fixed == "# T\n\nAI and GenAI use AI-based tools. The AI team reviews every Alert and alerts daily. AI.\n"
    assert {(r["from"], r["to"]) for r in repairs} == {("Al", "AI"), ("GenAl", "GenAI"), ("Al-based", "AI-based")}
    assert next(r for r in repairs if r["from"] == "Al")["count"] == 3                  # "Al", "Al team", "Al." (not the one inside "Al-based")


def test_real_words_and_ambiguous_cases_are_never_touched():
    pdf = "Alert policy and a lion. Al Capone visited. The platform is live and Ill."
    md = "Alert policy and a lion. Al Capone visited. The platform is live.\n"
    assert p2m.repair_misreads(md, pdf) == (md, [])                                      # every word is in the PDF: nothing to repair
    both = "oil and oii"                                                                 # 'oil' and 'oii' would both be one swap away from each other
    assert p2m.repair_misreads("oil ail", both)[1] == []                                 # not in the PDF and not one clear answer: left alone
    assert p2m.repair_misreads("anything", "")[1] == []


def test_convert_repairs_a_misread_before_the_fidelity_check():
    pdf = make_pdf(LINES + ["The GenAI platform uses AI for fraud detection and AI based scoring models."])
    reply = FAITHFUL + "\nThe GenAl platform uses Al for fraud detection and Al based scoring models.\n"
    out = p2m.convert(pdf, "x.pdf", client=client((reply, STOP)))
    assert "GenAI platform uses AI for fraud detection and AI based scoring" in out["markdown"] and "Al" not in out["markdown"].replace("Alert", "")
    assert {(r["from"], r["to"]) for r in out["repairs"]} == {("GenAl", "GenAI"), ("Al", "AI")}
    assert out["fidelity"]["unknown_words"] == []


def test_an_empty_subtitle_heading_does_not_stop_the_first_real_section_from_being_promoted():
    """The order of the two tidy-up steps (seen on a real PDF): the subtitle was a '## ' with nothing under it, then 'Executive Summary' as '### '."""
    reply = ("# RAG Engine Detailed Fintech Use Case\n\n## AI Customer Support Assistant\n\n### Executive Summary\n"
             "Financial institutions process very high transaction volumes and traditional rule based controls create large alert queues.\n\n"
             "## 1. Scope\nThe system should prioritize suspicious events explain relevant signals and route cases to investigators.\n")
    out = p2m.convert(make_pdf(), "AI-002_x.pdf", client=client((reply, STOP)))
    md = out["markdown"]
    assert "\n## Executive Summary\nFinancial institutions" in md and "### Executive Summary" not in md and "\n## AI Customer Support Assistant" not in md
    assert md.index("## Executive Summary") < md.index("## 1. Scope")


def test_a_first_section_written_as_a_deeper_heading_is_promoted_so_its_text_is_not_orphaned():
    md = "# Title\n\nAI Customer Support Assistant\n\n### Executive Summary\nSupport teams.\n\n## 1. Scope\ntext\n"
    out = p2m.promote_first_section(md)
    assert "\n## Executive Summary\nSupport teams." in out and "### Executive Summary" not in out and "## 1. Scope\ntext" in out
    ok = "# T\n\n## First\ntext\n\n### Sub\nmore\n"
    assert p2m.promote_first_section(ok) == ok                                    # a '## ' already comes first: untouched, sub-headings stay
    assert p2m.promote_first_section("# T\n\nno sections\n") == "# T\n\nno sections\n"


def test_a_heading_with_nothing_under_it_becomes_a_plain_line_and_real_sections_are_untouched():
    md = "# Title\n\n## AI-Powered Fraud Detection\n\n## Executive Summary\nSome text.\n\n## 1. Scope\n- a\n- b\n\n## Empty at the end\n"
    out = p2m.tidy_empty_sections(md)
    assert "\nAI-Powered Fraud Detection\n" in out and "## AI-Powered Fraud Detection" not in out
    assert "## Executive Summary\nSome text." in out and "## 1. Scope\n- a" in out
    assert "\nEmpty at the end\n" in out and "## Empty at the end" not in out
    assert p2m.tidy_empty_sections("# T\n\n## S\ntext\n") == "# T\n\n## S\ntext\n"           # nothing to change: identical, trailing newline kept
    assert not p2m.tidy_empty_sections("# T\n## S\ntext").endswith("\n")


@pytest.mark.parametrize("md,title", [
    ("# RAG Engine - Detailed Fintech Use Case\n\n## AI-Powered Fraud Detection\n\n## Executive Summary\ntext", "AI-Powered Fraud Detection"),
    ("# RAG Engine - Detailed AI / GenAI Use Case\n\nFIN-001 | Fintech\n\nAI Developer Assistant\n\n**Executive Summary**\ntext", "AI Developer Assistant"),
    ("# RAG Engine - Detailed Google Workspace Use Case\n\n**Executive Summary**\n\nGoogle Drive Document Classification\ntext", "Google Drive Document Classification"),
    ("# Healthcare Call Pitch Script\n\n## Opening\ntext", "Healthcare Call Pitch Script"),          # a normal heading is the title as it is
    ("no heading at all\n", "")])
def test_the_suggested_title_is_the_real_name_not_the_generic_heading(md, title):
    assert p2m.suggest_title(md) == title


def test_the_header_is_suggested_by_rules():
    h = p2m.suggest_header(FAITHFUL.replace("Detailed Fintech Use Case", "Detailed Fintech Use Case"), "FIN-001_AI_Powered_Fraud_Detection.pdf", "Fintech")
    assert h["title"] == "AI-Powered Fraud Detection" and h["doc_type"] == "use-cases" and h["primary_audience"] == "Sales" and h["tags"] == []
    assert len(h["last_updated"]) == 10


# ── the conversion ────────────────────────────────────────────────────────────

def test_a_pdf_becomes_a_checked_draft_with_a_suggested_header():
    fake = client((FAITHFUL, STOP))
    out = p2m.convert(make_pdf(), "FIN-001_AI_Powered_Fraud_Detection.pdf", client=fake, industry_label="Fintech")
    assert out["markdown"].startswith("# RAG Engine") and out["pages"] == 1 and out["retried"] is False
    assert out["fidelity"]["status"] == "ok" and out["header"]["doc_type"] == "use-cases" and out["header"]["title"] == "AI-Powered Fraud Detection"
    assert len(fake.models.calls) == 1                                      # one model call: the header needs none
    call = fake.models.calls[0]
    assert call["config"].max_output_tokens == p2m.MAX_OUTPUT_TOKENS        # a loop is cut off at a sane limit, not at the model's
    assert "DATA" in call["config"].system_instruction and "EVERY section heading" in call["config"].system_instruction
    assert "do not use Markdown tables" not in call["config"].system_instruction


def test_the_subtitle_heading_the_model_writes_does_not_become_an_empty_section():
    reply = FAITHFUL.replace("## AI-Powered Fraud Detection\n\n## Executive Summary", "## AI-Powered Fraud Detection\n\n## Executive Summary")
    out = p2m.convert(make_pdf(), "FIN-001_AI_Powered_Fraud_Detection.pdf", client=client((reply, STOP)))
    assert "## AI-Powered Fraud Detection" not in out["markdown"] and "\nAI-Powered Fraud Detection\n" in out["markdown"]
    assert out["header"]["title"] == "AI-Powered Fraud Detection"                                # the title is still found


def test_a_model_loop_is_retried_once_without_tables():
    fake = client(("| a | b |\n|" + "-" * 3000, CUT), (FAITHFUL, STOP))
    out = p2m.convert(make_pdf(), "x.pdf", client=fake)
    assert out["retried"] is True and out["fidelity"]["status"] == "ok" and len(fake.models.calls) == 2
    assert "do not use Markdown tables" in fake.models.calls[1]["config"].system_instruction


def test_two_loops_in_a_row_are_a_clear_error_not_a_bad_draft():
    fake = client((("-" * 500), STOP), (("-" * 500), STOP))
    with pytest.raises(p2m.PdfError, match="did not finish cleanly"):
        p2m.convert(make_pdf(), "x.pdf", client=fake)


def test_a_failing_or_empty_model_never_returns_a_draft():
    with pytest.raises(p2m.PdfError, match="conversion failed"):
        p2m.convert(make_pdf(), "x.pdf", client=client(RuntimeError("api down")))
    with pytest.raises(p2m.PdfError, match="almost nothing"):
        p2m.convert(make_pdf(), "x.pdf", client=client(("# T", STOP)))
    with pytest.raises(p2m.PdfError, match="not a PDF"):
        p2m.convert(b"not a pdf", "x.pdf", client=client())


def test_an_invented_figure_in_a_draft_is_flagged_in_the_result_the_reviewer_sees():
    out = p2m.convert(make_pdf(), "x.pdf", client=client((FAITHFUL.replace("45 minutes", "55 minutes"), STOP)))
    assert out["fidelity"]["status"] == "review" and "55" in out["fidelity"]["unsupported_numbers"]
