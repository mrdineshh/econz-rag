"""Query understanding: layered result, safe normalisation, simple-versus-deep routing, follow-up history, confidence checks."""
import json
from types import SimpleNamespace

import pytest

import src.conversation.query_understanding_agent as qua
from src.conversation import query_vocab as qv
from src.conversation.query_understanding_agent import QueryCategory, QueryUnderstandingResult, understand_query

VOCAB = qv.build_vocabulary(["Healthcare", "Manufacturing", "BFSI"], ["Musubi One Pager", "Procurement Review"], ["Contract Management"])


@pytest.fixture(autouse=True)
def _library_vocabulary(monkeypatch):
    monkeypatch.setattr(qv, "get_vocabulary", lambda: VOCAB)


def _result(category=QueryCategory.RAG_QUERY, source="adk_agent", standalone="topic", **over):
    base = dict(category=category, standalone_query=standalone, deliverable_type="", deliverable_types=[], chat_response="",
                active_industries=[], resolved_reference="", confidence=0.95, source=source, rationale="test")
    base.update(over)
    return QueryUnderstandingResult(**base)


# ── compatibility ────────────────────────────────────────────────────────────────

def test_the_old_ways_of_building_a_result_still_work():
    positional = QueryUnderstandingResult(QueryCategory.CHAT, "", "", [], "hi", [], "", 1.0, "fast_path", "r")
    keyword = QueryUnderstandingResult(category=QueryCategory.RAG_QUERY, standalone_query="q", deliverable_type="", deliverable_types=[],
                                       chat_response="", active_industries=[], resolved_reference="", confidence=0.5, source="s",
                                       rationale="r", continues_list=True)
    for result in (positional, keyword):
        assert result.original_query == "" and result.entities == [] and result.corrections == [] and result.need is None
    assert keyword.continues_list is True


# ── the layers ───────────────────────────────────────────────────────────────────

def test_the_original_corrected_and_normalised_query_are_kept_apart(monkeypatch):
    monkeypatch.setenv("UNDERSTANDING_MODE", "rules")
    result = understand_query("what use cases for helthcare are there", [], "")
    assert result.original_query == "what use cases for helthcare are there"
    assert "Healthcare" in result.corrected_query and "helthcare" not in result.corrected_query
    assert result.normalized_query == result.normalized_query.lower() and "healthcare" in result.normalized_query
    assert result.corrections == [{"original": "helthcare", "suggestion": "Healthcare", "score": result.corrections[0]["score"], "applied": True}]


def test_a_doubtful_correction_is_reported_and_not_applied(monkeypatch):
    monkeypatch.setenv("UNDERSTANDING_MODE", "rules")
    result = understand_query("tell me about a rview tool", [], "")
    assert "rview" in result.corrected_query
    assert [(c["original"], c["applied"]) for c in result.corrections] == [("rview", False)]


def test_a_models_rewrite_is_not_accepted_as_a_spelling_fix():
    assert qua._trusted_corrected("whats the hospitl use cases", "What are the best healthcare solutions available today?", "fallback") == "fallback"
    assert qua._trusted_corrected("whats the hospitl use cases", "whats the hospital use cases", "fallback") == "whats the hospital use cases"
    # tidied into a proper sentence: still not a spelling fix
    assert qua._trusted_corrected("yo got anything for keeping track of leads n deals",
                                  "Do you have anything for keeping track of leads and deals?", "fallback") == "fallback"


# ── safe normalisation ───────────────────────────────────────────────────────────

def test_synonyms_replace_whole_phrases_only():
    assert "riverbanks" in qua._normalize_text("the riverbanks flooded")
    assert qua._normalize_text("banks") == "banking"


def test_a_domain_word_is_found_only_as_a_whole_word():
    assert not qua._has_strong_rag_signal("we are meeting the driver about the implant")
    assert qua._has_strong_rag_signal("we are creating use cases for retail")
    assert qua._has_strong_rag_signal("show me the plant")


def test_ambiguous_short_forms_expand_only_when_clearly_meant():
    assert "point of sale" not in qua._normalize_text("what is the pos for a new hire")
    assert "point of sale" in qua._normalize_text("a POS system for stores")
    assert qua._normalize_text("k") == "okay"


# ── simple stays on the rules, the rest is read deeply ───────────────────────────

def test_a_simple_message_is_decided_by_the_rules_without_the_model(monkeypatch):
    monkeypatch.setenv("UNDERSTANDING_MODE", "rules")
    monkeypatch.setattr(qua, "_call_adk_agent", lambda *a, **k: pytest.fail("the model was consulted for a simple message"))
    assert understand_query("generate a sales pitch for hospitality", [], "").category == QueryCategory.DELIVERABLE


def test_a_compound_message_goes_to_the_deeper_reading(monkeypatch):
    monkeypatch.setenv("UNDERSTANDING_MODE", "rules")
    seen = []
    monkeypatch.setattr(qua, "_call_adk_agent", lambda raw, *a, **k: seen.append(raw) or _result(standalone="deeper"))
    message = "generate a sales pitch for hospitality, and also compare it with the manufacturing one"
    assert understand_query(message, [], "").standalone_query == "deeper" and seen == [message]


def test_if_the_deeper_reading_is_unavailable_the_rule_result_stands(monkeypatch):
    monkeypatch.setenv("UNDERSTANDING_MODE", "rules")
    monkeypatch.setattr(qua, "_call_adk_agent", lambda raw, *a, **k: _result(source="fallback"))
    message = "generate a sales pitch for hospitality, and also compare it with the manufacturing one"
    assert understand_query(message, [], "").source.startswith("fast_path")


@pytest.mark.parametrize("text,simple", [
    ("use cases for retail", True), ("what is predictive maintenance", True),
    ("and what about the second one", False), ("compare banking and retail, and tell me which is faster", False),
    ("make it shorter", False), ("a b c d e f g h i j k l m n o p", False)])
def test_what_counts_as_simple(text, simple):
    assert qua._is_simple_message(text) is simple


# ── follow-ups read the relevant history, not only the last turns ────────────────

def test_an_older_turn_the_message_is_about_is_included():
    turns = [{"user_query": "tell me about the procurement review pipeline", "standalone_query": "procurement review pipeline"}] + \
            [{"user_query": f"unrelated question {i}", "standalone_query": f"topic {i}"} for i in range(6)]
    chosen = qua._select_history(turns, "and what about that procurement review pipeline again")
    assert turns[0] in chosen and chosen[-3:] == turns[-3:] and chosen.index(turns[0]) == 0


def test_an_older_turn_is_found_by_what_the_assistant_answered():
    turns = [{"user_query": "tell me about that one", "standalone_query": "use case", "assistant_text": "Procurement Review analyses contracts and spending."}] + \
            [{"user_query": f"unrelated question {i}", "standalone_query": f"topic {i}", "assistant_text": "other"} for i in range(6)]
    assert turns[0] in qua._select_history(turns, "going back to the contracts and spending one")


def test_the_agent_still_works_if_rapidfuzz_is_missing(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "rapidfuzz", None)          # an import now raises ImportError
    turns = [{"user_query": f"q {i}", "standalone_query": f"t {i}"} for i in range(8)]
    assert qua._select_history(turns, "anything") == turns[-3:]
    assert qua._trusted_corrected("whats the hospitl", "whats the hospital", "fallback") == "whats the hospital"


def test_older_unrelated_turns_are_left_out():
    turns = [{"user_query": f"unrelated question {i}", "standalone_query": f"topic {i}"} for i in range(8)]
    assert qua._select_history(turns, "zzzz qqqq xxxx") == turns[-3:]


# ── the model's structured reading and the confidence check ──────────────────────

def _fake_model(monkeypatch, payload):
    reply = SimpleNamespace(text=json.dumps(payload))
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **k: reply))
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: client)


def _payload(**over):
    data = {"category": "RAG_QUERY", "standalone_query": "CRM for deals and contacts", "confidence": 0.9, "rationale": "r",
            "corrected_query": "a tool for deals and contacts", "intent": "find_solution",
            "entities": [{"text": "deals", "type": "capability"}], "subject": "deal tracking", "answer_type": "single_solution"}
    data.update(over)
    return data


def test_the_structured_reading_is_returned(monkeypatch):
    monkeypatch.setenv("UNDERSTANDING_MODE", "model")
    _fake_model(monkeypatch, _payload())
    result = understand_query("a tol for deals and contacts", [], "")
    assert (result.intent, result.subject, result.answer_type) == ("find_solution", "deal tracking", "single_solution")
    assert result.entities == [{"text": "deals", "type": "capability"}]
    assert result.original_query == "a tol for deals and contacts"


def test_an_unsure_reading_asks_one_question_instead_of_guessing(monkeypatch):
    monkeypatch.setenv("UNDERSTANDING_MODE", "model")
    _fake_model(monkeypatch, _payload(confidence=0.5, confirm_question="Did you mean Procurement Review or Contract Management?"))
    result = understand_query("something for reveiws", [], "")
    assert result.category == QueryCategory.CLARIFICATION and result.chat_response.startswith("Did you mean")


def test_it_never_asks_twice_in_a_row(monkeypatch):
    monkeypatch.setenv("UNDERSTANDING_MODE", "model")
    _fake_model(monkeypatch, _payload(confidence=0.5, confirm_question="Did you mean X or Y?"))
    history = [{"user_query": "earlier", "standalone_query": "t", "assistant_asked": "Which one?"}]
    assert understand_query("the first", history, "t").category != QueryCategory.CLARIFICATION


def test_the_need_is_read_in_the_same_call_when_smart_retrieval_is_on(monkeypatch):
    monkeypatch.setenv("UNDERSTANDING_MODE", "model")
    monkeypatch.setenv("SMART_RETRIEVAL", "true")
    monkeypatch.setattr("src.retrieval.industry_loader.live_industries", lambda: ["Healthcare", "Crm"])
    _fake_model(monkeypatch, _payload(need="a CRM to keep customer and deal records", capabilities=["track deals"],
                                      search_queries=["CRM"], industry_only="", write_request=[]))
    result = understand_query("something to store customer and deal information", [], "")
    assert result.need is not None and result.need.need.startswith("a CRM") and result.need.industry_only == ""


def test_spelling_doubts_reach_the_model_as_hints(monkeypatch):
    monkeypatch.setenv("UNDERSTANDING_MODE", "model")
    prompts = []

    def generate_content(**kwargs):
        prompts.append(kwargs["contents"])
        return SimpleNamespace(text=json.dumps(_payload()))

    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client",
                        lambda: SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    understand_query("a rview tool for the team", [], "")
    assert "SPELLING HINTS" in prompts[0] and '"rview"' in prompts[0] and "Review" in prompts[0]

# ── a model's "this is a follow-up" is checked; "that" inside a complete question does not make it one ──────────

PRIOR = "CRM 360 Sales teams keep separate account and deal data. Musubi tracks every deal from lead to won with an owner. Find solutions that help track sales deals"


@pytest.mark.parametrize("query,new", [
    ("what does the healthcare one pager cover", True), ("what about pharma use cases", True),
    ("tell me more about Musubi", False), ("explain that simply", False), ("give me an example", False)])
def test_a_message_naming_a_new_subject_is_not_a_follow_up(query, new):
    from src.conversation.followup import introduces_new_subject
    assert introduces_new_subject(query, PRIOR) is new


def test_that_inside_a_complete_question_does_not_replace_the_users_words():
    from src.retrieval import query_plan as qp
    q = "is there an app that can send mails to customers automatically"
    assert qp.choose_primary(q, "AI solutions for automated customer email communication", self_contained=True) == q
    assert qp.choose_primary("and for pharma?", "Use cases for pharma", self_contained=False) == "Use cases for pharma"
    # (not said: the older word check still decides)
    assert qp.choose_primary("tell me more about that", "More about Musubi") == "More about Musubi"


def test_self_contained_is_read_from_the_reply():
    from src.conversation import need_reader as nr
    base = {"need": "x", "capabilities": ["x"], "search_queries": []}
    assert nr.from_dict({**base, "self_contained": True}, "a question about x", "", []).self_contained is True
    assert nr.from_dict({**base, "self_contained": False}, "and for pharma?", "", []).self_contained is False
    assert nr.from_dict(base, "a question about x", "", []).self_contained is None
