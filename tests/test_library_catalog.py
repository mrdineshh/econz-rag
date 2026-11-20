"""
tests/test_library_catalog.py

"What types of emails can be written?" answered by a model summarising a few retrieved chunks named a different handful of types on
every run and left out whole types. The library already says what it holds: every email-template document has the same section
headings, every call-pitch script the same parts. The answer is now built from those headings, in the order the documents use.
"""
import pytest

from src.retrieval import library_catalog as lc


def _rows(doc_id, industry, headings, start=1):
    return [{"document_id": doc_id, "document_title": doc_id, "industry": industry, "section": h, "order": start + n}
            for n, h in enumerate(headings)]


EMAILS = ["Template A: Cold Outreach / Prospecting", "Template B: Follow-Up After Discovery Call or Demo",
          "Template C: Event/Webinar Invite or Re-Engagement Nudge", "Template D: Executive-Level Nurture Email"]


def test_the_answer_names_every_type_once_in_the_order_the_documents_use():
    rows = _rows("d1", "BFSI", EMAILS) + _rows("d2", "Retail", EMAILS) + _rows("d3", "NBFC", EMAILS)
    text = lc.describe("EMAIL", rows)
    names = [line[4:-2] for line in text.splitlines() if line.startswith("- **")]
    assert names == EMAILS
    assert "3 industries (BFSI, NBFC, Retail)" in text and "Each one has these email types" in text
    assert "recipient" not in text.lower() and text.rstrip().endswith("who it is for.")


def test_the_same_answer_every_time_whatever_order_the_rows_arrive_in():
    rows = _rows("d1", "BFSI", EMAILS) + _rows("d2", "Retail", EMAILS)
    assert lc.describe("EMAIL", rows) == lc.describe("EMAIL", list(reversed(rows)))


def test_a_heading_spelt_differently_in_another_document_is_still_one_type():
    other = ["Template A: Cold Outreach / Prospecting ", "Template B: Follow-Up After Discovery Call or Demo",
             "Template C: Event / Webinar Invite or Re-Engagement Nudge", "Template D: Executive-Level Nurture Email"]
    text = lc.describe("EMAIL", _rows("d1", "BFSI", EMAILS) + _rows("d2", "Retail", other))
    assert text.count("- **") == 4


def test_a_heading_only_one_document_has_is_left_out_and_a_parenthetical_is_not_part_of_the_name():
    pitch = ["15-Second Opener", "Discovery Questions (CIO / CTO)", "Closing / Next-Step Ask"]
    rows = (_rows("d1", "BFSI", pitch) + _rows("d2", "Retail", ["15-Second Opener", "Discovery Questions (Store Ops)", "Closing / Next-Step Ask"])
            + _rows("d3", "NBFC", ["15-Second Opener", "Discovery Questions", "A quirk only here", "Closing / Next-Step Ask"]))
    text = lc.describe("PITCH", rows)
    names = [line[4:-2] for line in text.splitlines() if line.startswith("- **")]
    assert names == ["15-Second Opener", "Discovery Questions", "Closing / Next-Step Ask"]


def test_a_part_with_sub_items_is_listed_once_under_its_own_name():
    rows = []
    for doc, industry in (("d1", "BFSI"), ("d2", "Retail")):
        rows += _rows(doc, industry, ["15-Second Opener"] + ["Objection Handling"] * 5 + ["Closing / Next-Step Ask"])
    names = [line[4:-2] for line in lc.describe("PITCH", rows).splitlines() if line.startswith("- **")]
    assert names == ["15-Second Opener", "Objection Handling", "Closing / Next-Step Ask"]


def test_each_kind_has_its_own_wording_and_offer():
    one_pager = lc.describe("ONE_PAGER", _rows("d1", "BFSI", ["Key Pillars", "Why Econz"]) + _rows("d2", "Retail", ["Key Pillars", "Why Econz"]))
    assert "one-pagers" in one_pager and "Each one has these sections" in one_pager and "summarise its one-pager" in one_pager


def test_nothing_to_say_when_the_library_has_nothing():
    assert lc.describe("EMAIL", []) is None
    assert lc.describe("EMAIL", [{"document_id": "d1", "industry": "x", "section": "", "order": 1}]) is None   # documents without headings
    assert lc.describe("TABLE", _rows("d1", "BFSI", EMAILS)) is None                                         # not a kind the library holds
    assert lc.answer_for("TABLE") is None


def test_an_unreadable_library_gives_none_not_an_error(monkeypatch):
    lc.reset_cache()
    monkeypatch.setattr(lc, "sections_of", lambda doc_type: (_ for _ in ()).throw(RuntimeError("index locked")))
    assert lc.answer_for("EMAIL") is None


def test_the_rows_come_from_the_library_payload_and_are_cached(monkeypatch):
    lc.reset_cache()
    calls = []

    def scroll(filters, limit=0):
        calls.append(filters)
        return [{"payload": {"document_id": "d1", "document_title": "T", "industry": "BFSI", "section": "Objection 1",
                             "section_heading_original": "Objection Handling", "chunk_index": 5}}]
    monkeypatch.setattr("src.retrieval.qdrant_retriever.scroll_qdrant_by_metadata", scroll)
    rows = lc.sections_of("call-pitch-script")
    assert rows == [{"document_id": "d1", "document_title": "T", "industry": "BFSI", "section": "Objection Handling", "order": 5}]
    lc.sections_of("call-pitch-script")
    assert calls == [{"doc_type": "call-pitch-script"}]                  # asked once
    lc.reset_cache()
