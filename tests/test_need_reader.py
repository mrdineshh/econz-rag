"""Smart retrieval's reading step: only what the message supports may narrow a search or cause something to be written."""
import json
from types import SimpleNamespace

from src.conversation import need_reader

INDUSTRIES = ["BFSI", "Crm", "Healthcare", "Retail & E-commerce"]
CRM_QUESTION = ("i have a client who works in some large scale business and wants to store all his customer and deal "
                "information properly, do we have anything on that")


def _reply(**over):
    data = {"need": "a CRM to keep customer and deal records", "capabilities": ["store customer records", "track deals"],
            "search_queries": ["CRM", "customer relationship management"], "industry_only": "", "industry_words": "",
            "write_request": [], "write_words": ""}
    data.update(over)
    return json.dumps(data)


def _parse(message, history="", **over):
    return need_reader.parse(_reply(**over), message, history, INDUSTRIES)


def test_an_industry_the_person_never_said_does_not_filter():
    found = _parse(CRM_QUESTION, industry_only="Retail & E-commerce", industry_words="retail business")
    assert found.industry_only == ""


def test_an_industry_the_person_set_is_kept():
    found = _parse("show only healthcare use cases", industry_only="healthcare", industry_words="only healthcare")
    assert found.industry_only == "Healthcare"


def test_a_restriction_from_an_earlier_turn_still_counts():
    found = _parse("show me more", history="User: only healthcare please", industry_only="Healthcare",
                   industry_words="only healthcare")
    assert found.industry_only == "Healthcare"


def test_an_unknown_industry_is_ignored():
    assert _parse("for space mining", industry_only="Space Mining", industry_words="space mining").industry_only == ""


def test_a_feature_is_not_a_request_to_write():
    message = "a platform to manage deals and contracts and send mails and invites from it"
    found = _parse(message, write_request=["EMAIL"], write_words="draft an email")
    assert found.write_request == []


def test_a_real_request_to_write_is_kept():
    found = _parse("Draft an email to the client about CRM", write_request=["email"], write_words="draft an email")
    assert found.write_request == ["EMAIL"]


def test_unusable_replies_give_none():
    assert need_reader.parse("not json", "x", "", INDUSTRIES) is None
    assert need_reader.parse("[1]", "x", "", INDUSTRIES) is None
    assert need_reader.parse(_reply(need=""), "x", "", INDUSTRIES) is None


def test_a_failed_call_gives_none():
    def _boom(model, prompt):
        raise TimeoutError("no answer")
    assert need_reader.read_need("anything", industries=INDUSTRIES, generate=_boom) is None


def test_the_plan_searches_every_phrasing_across_all_industries():
    plan = SimpleNamespace(search_queries=["store"], target_industries=["Retail & E-commerce"], structured_filters={"industry": "x"},
                           retrieval_mode="FILTERED_LIST", completeness_required=True, deliverable_intent=object())
    need_reader.apply_to_plan(plan, _parse(CRM_QUESTION))
    assert "customer relationship management" in plan.search_queries and "track deals" in plan.search_queries
    assert plan.target_industries == [] and plan.structured_filters == {}
    assert plan.retrieval_mode == "SEMANTIC" and plan.completeness_required is False
    assert plan.deliverable_intent is None
