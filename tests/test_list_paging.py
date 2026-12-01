"""A very long "list all" answer is paged: the first N in full, the rest by title, and it can be continued."""
from __future__ import annotations

import json
import types

import pytest

import src.conversation.query_understanding_agent as qua
from src.conversation.list_paging import document_order, paging_footer, paging_hint, plan_page
from tests.test_answer_consistency import _ask, _conv, _evidence, _package, server_module  # noqa: F401


def pkg(n):
    return _package(_evidence(n))


# ── choosing a page ─────────────────────────────────────────────────────────────

def test_a_short_list_is_shown_whole_and_not_paged():
    page, paging = plan_page(pkg(8), 10)
    assert paging is None and len(page.items) == 8


def test_a_long_list_shows_the_first_page_in_full_and_remembers_the_rest():
    page, paging = plan_page(pkg(23), 10)
    assert [i.document_id for i in page.items] == [f"d{n}" for n in range(1, 11)]
    assert page.final_count == 10 and page.candidate_count == 10
    assert paging["total"] == 23 and paging["shown"] == 10 and paging["offset"] == 0
    assert paging["next_offset"] == 10 and paging["order"][-1] == "d23"


def test_the_next_page_continues_where_the_last_one_stopped():
    _, first = plan_page(pkg(23), 10)
    page, second = plan_page(pkg(23), 10, offset=first["next_offset"], order=first["order"])
    assert [i.document_id for i in page.items] == [f"d{n}" for n in range(11, 21)]
    assert second["offset"] == 10 and second["next_offset"] == 20
    page, third = plan_page(pkg(23), 10, offset=second["next_offset"], order=second["order"])
    assert [i.document_id for i in page.items] == ["d21", "d22", "d23"]
    assert third["next_offset"] is None                         # the last page


def test_the_order_of_the_first_page_is_kept_even_if_retrieval_order_changes():
    _, first = plan_page(pkg(23), 10)
    shuffled = _package(list(reversed(_evidence(23))))
    page, second = plan_page(shuffled, 10, offset=10, order=first["order"])
    assert [i.document_id for i in page.items] == [f"d{n}" for n in range(11, 21)]
    assert not set(second["shown_docs"]) & set(first["shown_docs"])        # nothing is shown twice


def test_asking_past_the_end_starts_again_instead_of_returning_nothing():
    page, paging = plan_page(pkg(23), 10, offset=40, order=document_order(pkg(23).items))
    assert paging["offset"] == 0 and len(page.items) == 10


def test_paging_can_be_switched_off():
    page, paging = plan_page(pkg(40), 0)
    assert paging is None and len(page.items) == 40


def test_several_chunks_of_one_document_count_as_one_use_case():
    items = _evidence(12)
    items += [i.__class__(**{**i.__dict__, "chunk_id": f"x{i.chunk_id}"}) for i in items[:3]]
    page, paging = plan_page(_package(items), 10)
    assert paging["total"] == 12
    assert len({i.document_id for i in page.items}) == 10
    assert len(page.items) == 13                                 # a document keeps all its chunks


def test_the_input_package_is_not_modified():
    original = pkg(23)
    plan_page(original, 10)
    assert len(original.items) == 23


# ── what the user reads ─────────────────────────────────────────────────────────

TITLES = {f"d{n}": f"Use Case {n} Title" for n in range(1, 24)}


def test_the_footer_says_where_we_are_and_names_the_rest():
    _, paging = plan_page(pkg(23), 10)
    md = paging_footer(paging, TITLES, "use cases")
    assert md.startswith("### Showing 1–10 of 23 use cases")
    assert "The other 13 are listed by title" in md and "continue" in md
    assert "- Use Case 11 Title" in md and "- Use Case 23 Title" in md
    assert "- Use Case 1 Title" not in md                        # already written in full


def test_the_last_page_says_the_list_is_complete():
    _, first = plan_page(pkg(23), 10)
    _, second = plan_page(pkg(23), 10, offset=10, order=first["order"])
    page, third = plan_page(pkg(23), 10, offset=second["next_offset"], order=second["order"])
    md = paging_footer(third, TITLES, "use cases")
    assert "Showing 21–23 of 23" in md and "That completes the list of 23 use cases" in md
    assert "- " not in md


def test_a_very_long_remainder_is_summarised_not_dumped():
    items = _evidence(60)
    _, paging = plan_page(_package(items), 10)
    md = paging_footer(paging, {i.document_id: i.document_title for i in items})
    assert md.count("\n- ") == 31 and "…and 20 more" in md


def test_the_model_is_told_how_much_of_the_list_is_on_screen():
    _, paging = plan_page(pkg(23), 10)
    hint = paging_hint(paging)
    assert "items 1-10 of 23" in hint and "13 more not yet shown" in hint
    _, last = plan_page(pkg(23), 10, offset=20, order=paging["order"])
    assert paging_hint(last) == "" and paging_hint(None) == ""        # nothing to continue


# ── the model decides whether a message continues the list ──────────────────────

class _FakeClient:
    def __init__(self, reply):
        self.reply, self.prompt = reply, None
        self.models = types.SimpleNamespace(generate_content=self._gen)

    def _gen(self, model, contents, config):
        self.prompt = contents
        return types.SimpleNamespace(text=json.dumps(self.reply))


def _agent(monkeypatch, reply, history):
    client = _FakeClient(reply)
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: client)
    result = qua._call_adk_agent("show me the next ones", "show me the next ones", history, "retail use cases")
    return result, client


LISTED = [{"user_query": "list the retail use cases", "standalone_query": "retail use cases", "assistant_text": "",
           "assistant_asked": "", "list_shown": 'items 1-10 of 23 of the list "retail use cases"; 13 more not yet shown'}]
REPLY = {"category": "RAG_QUERY", "standalone_query": "retail use cases", "deliverable_type": "", "deliverable_types": [],
         "chat_response": "", "active_industries": [], "resolved_reference": "", "confidence": 0.95, "rationale": "x"}


def test_the_prompt_shows_the_model_the_list_that_is_on_screen(monkeypatch):
    _, client = _agent(monkeypatch, REPLY, LISTED)
    assert 'List shown: items 1-10 of 23 of the list "retail use cases"' in client.prompt


def test_a_continuation_is_read_from_the_models_answer(monkeypatch):
    result, _ = _agent(monkeypatch, {**REPLY, "continues_list": True}, LISTED)
    assert result.continues_list is True and result.standalone_query == "retail use cases"


def test_a_normal_question_is_not_a_continuation(monkeypatch):
    result, _ = _agent(monkeypatch, REPLY, LISTED)
    assert result.continues_list is False


def test_only_a_knowledge_question_can_continue_a_list(monkeypatch):
    result, _ = _agent(monkeypatch, {**REPLY, "category": "DELIVERABLE", "continues_list": True,
                                    "deliverable_type": "PITCH", "deliverable_types": ["PITCH"]}, LISTED)
    assert result.continues_list is False


# ── the answer the user gets ────────────────────────────────────────────────────

def _long_conv(n=23):
    conv = _conv("list all the use cases on manufacturing industry.", ["c1", "c2"], _evidence(n))
    _, paging = plan_page(_package(_evidence(n)), 10)
    return conv.model_copy(update={"list_paging": paging})


def test_a_long_list_answer_is_paged_and_names_what_is_left(server_module, monkeypatch):
    md = _ask(server_module, monkeypatch, _long_conv())["response"]["user_facing"]["formatted_markdown"]
    assert "### Showing 1–10 of 23 use cases" in md
    assert "- Use Case 23 Title" in md and "- Use Case 11 Title" in md
    assert "Also in the knowledge base" not in md               # the paging note replaces the generic appendix


def test_a_short_list_keeps_the_existing_behaviour(server_module, monkeypatch):
    conv = _conv("list all the use cases on manufacturing industry.", ["c1"], _evidence(4))
    md = _ask(server_module, monkeypatch, conv)["response"]["user_facing"]["formatted_markdown"]
    assert "Also in the knowledge base" not in md and "Showing" not in md      # no list of source documents


def test_the_page_size_is_a_setting(monkeypatch):
    from src.config import cfg
    monkeypatch.delenv("LIST_PAGE_SIZE", raising=False)
    assert cfg.LIST_PAGE_SIZE == 10
    monkeypatch.setenv("LIST_PAGE_SIZE", "5")
    assert cfg.LIST_PAGE_SIZE == 5
    monkeypatch.setenv("LIST_PAGE_SIZE", "0")
    assert cfg.LIST_PAGE_SIZE == 0
    monkeypatch.setenv("LIST_PAGE_SIZE", "-3")
    assert cfg.LIST_PAGE_SIZE == 0
