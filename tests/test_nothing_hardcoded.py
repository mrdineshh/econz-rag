"""
Nothing that tunes query understanding, retrieval planning, relevance selection or answer trimming is fixed in the code.

Each test changes ONE setting (or the language data file, or the library's vocabulary) and shows that the behaviour changes with it, and the
last tests fail if a numeric tunable or a word list is put back into one of those modules.
"""
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import src.conversation.query_understanding_agent as qua
from src.conversation import query_vocab as qv
from src.generation.tighten import tighten_sections
from src.retrieval import query_plan as qp
from src.retrieval import relevance as rel
from src.retrieval import retrieval_pipeline as rp
from src.utils import language_data

SRC = Path(__file__).resolve().parent.parent / "src"
VOCAB = qv.build_vocabulary(["Healthcare", "Manufacturing"], ["Musubi One Pager", "Procurement Review"], [])


@pytest.fixture(autouse=True)
def _library_vocabulary(monkeypatch):
    monkeypatch.setattr(qv, "get_vocabulary", lambda: VOCAB)


# ── spelling ─────────────────────────────────────────────────────────────────────

def test_how_sure_a_spelling_fix_must_be_is_a_setting(monkeypatch):
    assert qv.correct("a procuremnt tool", VOCAB)[0] == "a Procurement tool"
    monkeypatch.setenv("SPELLING_AUTO_MIN_LENGTH", "30")                 # nothing is long enough to correct without asking
    assert qv.correct("a procuremnt tool", VOCAB)[0] == "a procuremnt tool"
    monkeypatch.setenv("SPELLING_AUTO_MIN_LENGTH", "7")
    monkeypatch.setenv("SPELLING_AUTO_MAX_EDITS", "0")
    assert qv.correct("a procuremnt tool", VOCAB)[0] == "a procuremnt tool"


def test_how_alike_a_corrected_question_must_be_is_a_setting(monkeypatch):
    assert qua._trusted_corrected("whats the hospitl use cases", "whats the hospital use cases", "fallback") == "whats the hospital use cases"
    monkeypatch.setenv("SPELLING_TRUSTED_SIMILARITY", "100")
    assert qua._trusted_corrected("whats the hospitl use cases", "whats the hospital use cases", "fallback") == "fallback"


# ── understanding ────────────────────────────────────────────────────────────────

def test_what_counts_as_a_simple_message_is_a_setting(monkeypatch):
    assert qua._is_simple_message("use cases for retail banking clients") is True
    monkeypatch.setenv("UNDERSTANDING_SIMPLE_MAX_WORDS", "3")
    assert qua._is_simple_message("use cases for retail banking clients") is False


def test_how_many_turns_are_read_is_a_setting(monkeypatch):
    turns = [{"user_query": f"q{i}", "standalone_query": f"t{i}"} for i in range(8)]
    assert len(qua._select_history(turns, "zzz")) == 3
    monkeypatch.setenv("UNDERSTANDING_RECENT_TURNS", "5")
    assert len(qua._select_history(turns, "zzz")) == 5


def test_the_acronym_and_phrase_lists_are_the_language_data_file_and_an_edit_applies_at_once(monkeypatch, tmp_path):
    data = json.loads((SRC / "conversation" / "language_data.json").read_text(encoding="utf-8"))
    assert "crm" in data["acronyms"]
    data["acronyms"]["zzq"] = "a brand new expansion"
    data["rag_signal_words"] = data["rag_signal_words"] + ["zorblax"]
    path = tmp_path / "language_data.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert "a brand new expansion" not in qua._normalize_text("what is zzq")
    assert qua._has_strong_rag_signal("tell me about zorblax") is False
    monkeypatch.setenv("LANGUAGE_DATA_PATH", str(path))
    assert "a brand new expansion" in qua._normalize_text("what is zzq")
    assert qua._has_strong_rag_signal("tell me about zorblax") is True


def test_a_broken_language_file_stops_loudly_rather_than_guessing(monkeypatch, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    monkeypatch.setenv("LANGUAGE_DATA_PATH", str(bad))
    with pytest.raises(RuntimeError, match="language data could not be read"):
        language_data.load()


def test_industry_and_product_names_come_from_the_library_not_the_code(monkeypatch):
    assert qua._has_strong_rag_signal("anything for telecommunications operators") is False
    monkeypatch.setattr(qv, "get_vocabulary", lambda: qv.build_vocabulary(["Telecommunications"]))
    assert qua._has_strong_rag_signal("anything for telecommunications operators") is True
    data = json.loads((SRC / "conversation" / "language_data.json").read_text(encoding="utf-8"))
    assert not any("telecommunications" in w.lower() for w in data["rag_signal_words"])


# ── planning the searches ────────────────────────────────────────────────────────

def _need():
    return SimpleNamespace(need="a CRM to keep customer and deal records", capabilities=["track deals", "keep notes", "send invites"],
                           search_queries=["CRM for sales", "customer relationship management"], industry_only="", write_request=[],
                           needs_extra_searches=True)


def test_how_many_searches_run_and_their_weights_are_settings(monkeypatch):
    assert len(qp.build_query_plan("anything for customer deals", "x", _need(), confidence=0.5).queries) == 4
    monkeypatch.setenv("SEARCH_MAX_QUERIES", "2")
    assert len(qp.build_query_plan("anything for customer deals", "x", _need(), confidence=0.5).queries) == 2
    monkeypatch.setenv("SEARCH_WEIGHT_NEED", "0.33")
    assert qp.build_query_plan("anything for customer deals", "x", _need(), confidence=0.5).queries[1].weight == 0.33


def test_when_a_question_counts_as_clear_is_a_setting(monkeypatch):
    clear = SimpleNamespace(need="fraud detection", capabilities=[], search_queries=["bank fraud"], industry_only="", write_request=[],
                            needs_extra_searches=False)
    assert len(qp.build_query_plan("fraud detection for banks", "x", clear, confidence=0.92).queries) == 1
    monkeypatch.setenv("SEARCH_CONFIDENT_ENOUGH", "0.99")
    assert len(qp.build_query_plan("fraud detection for banks", "x", clear, confidence=0.92).queries) > 1


def test_what_makes_a_message_unable_to_stand_alone_is_the_language_data():
    data = json.loads((SRC / "conversation" / "language_data.json").read_text(encoding="utf-8"))
    for word in data["referential_words"] + data["followup_openers"]:
        assert qp.can_be_searched_alone(f"{word} something about contract renewals") is False


# ── relevance ────────────────────────────────────────────────────────────────────

def test_the_relevance_defaults_are_the_configured_values_and_follow_them(monkeypatch):
    assert rel.Settings().min_score == rel.Settings.from_config().min_score
    monkeypatch.setenv("RELEVANCE_MIN_SCORE", "0.77")
    monkeypatch.setenv("RELEVANCE_CANDIDATES", "9")
    settings = rel.Settings()
    assert (settings.min_score, settings.candidates) == (0.77, 9)


def test_which_entity_types_count_is_a_setting(monkeypatch):
    from src.config import cfg
    assert "product" in cfg.RELEVANCE_ENTITY_TYPES
    monkeypatch.setenv("RELEVANCE_ENTITY_TYPES", "capability")
    assert cfg.RELEVANCE_ENTITY_TYPES == ["capability"]


# ── retrieval ────────────────────────────────────────────────────────────────────

def test_when_two_chunks_are_one_text_is_a_setting(monkeypatch):
    a = {"chunk_id": "a", "document_id": "d1", "content": "one two three four five six seven eight nine ten"}
    b = {"chunk_id": "b", "document_id": "d2", "content": "one two three four five six seven eight nine eleven"}
    assert [i["chunk_id"] for i in rp.dedupe_near_duplicates([dict(a), dict(b)])] == ["a", "b"]
    monkeypatch.setenv("NEAR_DUPLICATE_SHARE", "0.5")
    assert [i["chunk_id"] for i in rp.dedupe_near_duplicates([dict(a), dict(b)])] == ["a"]


# ── answer trimming ──────────────────────────────────────────────────────────────

def _section(*lines):
    return SimpleNamespace(label="s", claims=[SimpleNamespace(text=t) for t in lines])


def test_how_much_an_answer_keeps_is_a_setting_and_the_writers_instruction_follows_it(monkeypatch):
    lines = ["Solution: Keeps every company and contact record in one shared history.",
             "Solution: Tracks each deal from the first lead until it is won or lost.",
             "Solution: Sends orders for approval and collects electronic signatures.",
             "Solution: Builds marketing audiences and runs email campaigns.",
             "Solution: Reports recurring revenue to managers every week."]

    def kept():
        section = _section(*lines)
        tighten_sections([section])
        return len(section.claims)

    assert kept() == 3
    monkeypatch.setenv("ANSWER_MAX_SOLUTION", "1")
    assert kept() == 1
    from src.generation.prompt_builder_v2 import _concise_rules
    assert 'at most 1 "Challenge", 1 "Solution"' in _concise_rules()
    monkeypatch.setenv("ANSWER_MAX_SECTIONS", "5")
    assert "At most 5 sections" in _concise_rules()


# ── the guard: no tunable or word list back in the code ──────────────────────────

GUARDED = ["conversation/query_vocab.py", "conversation/need_reader.py", "conversation/query_understanding_agent.py",
           "retrieval/query_plan.py", "retrieval/relevance.py", "generation/tighten.py", "retrieval/retrieval_pipeline.py",
           "generation/claim_verifier.py", "generation/library_support.py", "generation/response_validator.py", "generation/copy_guard.py",
           "retrieval/adaptive.py", "retrieval/lexical.py", "context/context_optimizer.py"]


@pytest.mark.parametrize("relative", GUARDED)
def test_no_numeric_tunable_is_assigned_at_module_level(relative):
    source = (SRC / relative).read_text(encoding="utf-8")
    found = re.findall(r"^([A-Z][A-Z0-9_]*)\s*(?::[^=\n]+)?=\s*-?\d[\d._]*\s*(?:#.*)?$", source, flags=re.M)
    assert found == [], f"{relative} has numeric constants that belong in src/config.py: {found}"


@pytest.mark.parametrize("relative", GUARDED)
def test_no_word_list_is_defined_in_the_code(relative):
    source = (SRC / relative).read_text(encoding="utf-8")
    found = re.findall(r"^(_?[A-Z][A-Z0-9_]*)\s*(?::[^=\n]+)?=\s*(?:frozenset\(\s*\"\"\"|frozenset\(\{|set\(\{|\[\s*\"|\{\s*\")", source, flags=re.M)
    allowed = {"_DELIVERABLE_TYPE_MAP", "_CHAT_PATTERNS", "_GENERIC_WORDS"}           # older routing rules, listed in the report
    assert [f for f in found if f not in allowed] == [], f"{relative} has word lists that belong in language_data.json: {found}"


def test_the_language_data_holds_no_product_names_and_no_misspellings_of_industry_names():
    # product names (and a new industry's name) are read from the library; the data file may not carry a copy that would go stale
    data = json.loads((SRC / "conversation" / "language_data.json").read_text(encoding="utf-8"))
    assert "musubi" not in json.dumps(data).lower()
    misspellings = ["helthcare", "helathcare", "manufaturing", "retial", "pharamceutical", "ecomerce"]
    assert [m for m in misspellings if m in data["typos_everyday"]] == []
