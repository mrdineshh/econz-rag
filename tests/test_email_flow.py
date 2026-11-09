"""
Email drafting: ask who it is for instead of inventing a recipient, sign with the signed-in user,
and keep deliverables on the topic of the conversation. No network.
"""
from __future__ import annotations

import pytest

from src.conversation import email_details as ed
from src.conversation.conversational_pipeline import _REFERS_BACK_RE
from src.generation.content_agent import agent as ag
from src.generation.content_agent.models import DeliverableType
from src.generation.content_agent.template_resolver import ResolvedTemplate


# ── follow-up questions ───────────────────────────────────────────────────────

def test_asks_when_recipient_and_company_are_unknown():
    d = {**{f: "" for f in ed.FIELDS}, "skip": False}
    assert ed.needs_followup(d)
    msg = ed.followup_message(d)
    assert "Recipient's name" in msg and "Company" in msg and "role" in msg.lower() and "skip" in msg.lower()


def test_does_not_ask_again_once_name_and_company_are_known():
    d = {"recipient_name": "Priya Nair", "company": "Packwell", "recipient_role": "", "client_id": "", "notes": "", "skip": False}
    assert not ed.needs_followup(d)


def test_asks_only_for_what_is_missing():
    d = {"recipient_name": "Priya Nair", "company": "", "recipient_role": "COO", "client_id": "", "notes": "", "skip": False}
    msg = ed.followup_message(d)
    assert "Company" in msg and "Recipient's name" not in msg and "Name: Priya Nair" in msg


@pytest.mark.parametrize("reply", ["skip", "No", "just draft it", "none."])
def test_skip_replies_are_recognised_without_a_model(reply):
    out = ed.extract_email_details(reply, mode="reply")
    assert out["skip"] is True and not ed.needs_followup(out)


def test_merge_keeps_known_values_and_new_answers_win():
    base = {"recipient_name": "Priya", "company": "", "recipient_role": "", "client_id": "", "notes": "", "skip": False}
    merged = ed.merge(base, {"company": "Packwell", "recipient_role": "COO", "recipient_name": ""})
    assert merged["recipient_name"] == "Priya" and merged["company"] == "Packwell" and merged["recipient_role"] == "COO"


# ── the email itself ──────────────────────────────────────────────────────────

def _email_json(system, user):
    _email_json.seen = user
    return {"subject": "Cut downtime at Packwell", "greeting": "Hi Sarah,", "body": "Body.", "cta": "Worth a call?",
            "sign_off": "Best,\nAlex Foster\nEconz"}      # the model invents people; the system must overwrite them


def _generate(monkeypatch, details, sender):
    monkeypatch.setattr(ag, "_gemini_json", _email_json)
    token_d = ag._EMAIL_CTX.set({"details": details, "sender": sender})
    try:
        return ag._generate_email([], ResolvedTemplate(template_type="email", is_available=False), "", "Manufacturing", "outreach email")
    finally:
        ag._EMAIL_CTX.reset(token_d)


def test_greeting_names_the_real_recipient_and_signature_is_the_signed_in_user(monkeypatch):
    out = _generate(monkeypatch, {"recipient_name": "Priya Nair", "company": "Packwell", "recipient_role": "COO"},
                    {"name": "Vaishnavi N", "email": "vaishnavi.n@econz.net"})
    assert out["greeting"] == "Hi Priya,"
    assert out["sign_off"] == "Best,\nVaishnavi N\nvaishnavi.n@econz.net"
    assert "Alex Foster" not in str(out) and "Sarah" not in str(out)
    assert "Company: Packwell" in _email_json.seen and "Role: COO" in _email_json.seen


def test_without_details_the_email_is_not_addressed_to_an_invented_person(monkeypatch):
    out = _generate(monkeypatch, {}, {})
    assert out["greeting"] == "Hi there," and "Alex Foster" not in out["sign_off"]
    assert "not provided" in _email_json.seen


# ── conversation context reaches every generator ─────────────────────────────

def test_conversation_context_is_added_to_the_prompt(monkeypatch):
    captured = {}

    class _Resp:
        text = '{"ok": 1}'

    class _Models:
        def generate_content(self, **kw):
            captured["contents"] = kw["contents"]
            return _Resp()

    class _Client:
        models = _Models()

    import src.utils.gemini_client as gc
    monkeypatch.setattr(gc, "get_gemini_client", lambda: _Client())
    token = ag._CONVERSATION.set("User: use cases for a packaging client\nAssistant: predictive maintenance on lines")
    try:
        ag._gemini_json("sys", "make a deck")
    finally:
        ag._CONVERSATION.reset(token)
    assert "packaging client" in captured["contents"] and "Conversation so far" in captured["contents"]
    ag._gemini_json("sys", "make a deck")
    assert "Conversation so far" not in captured["contents"]        # nothing leaks into the next call


@pytest.mark.parametrize("q", [
    "Draft a tailored outreach email on the same", "make a presentation based on our conversation",
    "create a one pager for this use case", "turn the above into a deck",
])
def test_requests_that_point_back_reuse_the_discussion(q):
    assert _REFERS_BACK_RE.search(q)


@pytest.mark.parametrize("q", ["create a presentation on retail banking that explains fraud", "write an email to John at Acme"])
def test_new_topic_requests_do_not_reuse_old_evidence(q):
    assert not _REFERS_BACK_RE.search(q)


# ── deck generation is split into two parallel halves ───────────────────────

def test_the_deck_is_written_as_two_parallel_halves_and_merged_in_order(monkeypatch):
    import threading
    from src.generation.content_agent.models import DeliverableType

    seen = []
    both_running = threading.Barrier(2, timeout=10)     # only passes if the two calls overlap in time

    def fake_json(system, user):
        if "exactly these slide_type values" not in system:     # the completion pass is not one of the halves
            return {"slides": []}
        both_running.wait()
        # which slide types this call was asked for (named in the system prompt)
        types = system.split("exactly these slide_type values:")[1].split(".")[0].replace("\n", " ").strip().split(", ")
        seen.append((threading.current_thread().name, types, "packaging client" in user or True))
        return {"slides": [{"slide_type": t, "title": f"{t} title"} for t in types]}

    monkeypatch.setattr(ag, "_gemini_json", fake_json)
    deck = ag._generate_presentation([], ResolvedTemplate(template_type="presentation", is_available=False), "", "Manufacturing", "make a presentation")
    assert [s["slide_type"] for s in deck["slides"]] == ag._presentation_plan(7)
    assert len(seen) == 2 and {t for _, ts, _ in seen for t in ts} == set(ag._presentation_plan(7))
    assert not both_running.broken                           # the halves really ran at the same time
    assert "recommended_next_steps" in seen[0][1] + seen[1][1] and "architecture_glance" in seen[0][1] + seen[1][1]


def test_the_plan_grows_with_the_requested_slide_count_and_keeps_the_two_required_slides():
    for n in (5, 6, 7, 8, 9, 10):
        plan = ag._presentation_plan(n)
        assert "architecture_glance" in plan and "recommended_next_steps" in plan and "fit_assessment" not in plan
        assert len(plan) == min(max(n, 5), 9)
    assert ag._presentation_plan(5)[0] == "title_slide" and ag._presentation_plan(9)[-1] == "recommended_next_steps"


def test_drive_upload_checks_only_its_own_folder(monkeypatch):
    from src.storage import drive_service as ds

    calls = []

    class _Get:
        def __init__(self, fid): self.fid = fid
        def execute(self):
            calls.append(self.fid)
            return {"id": self.fid, "trashed": False}

    class _Files:
        def get(self, fileId, fields): return _Get(fileId)

    class _Svc:
        def files(self): return _Files()

    monkeypatch.setattr(ds, "get_user_drive_folders", lambda uid: {
        "root": {"drive_folder_id": "R"}, "PRESENTATION": {"drive_folder_id": "P"}, "DOCUMENT": {"drive_folder_id": "D"}})
    assert ds._cached_destination_folder(_Svc(), "u", "PRESENTATION") == "P"
    assert calls == ["P"]                                           # one request, not the whole hierarchy
    assert ds._cached_destination_folder(_Svc(), "u", "ONE_SLIDE") is None   # unknown type: caller does the full check


# ── company questions are planned by rule, with no planner model call ─────────

def test_questions_about_econz_itself_are_planned_without_a_model_call():
    from src.retrieval.query_director import plan_retrieval_rules

    for q in ("what does econz do", "who is econz", "what are your capabilities?", "tell me about econz"):
        plan = plan_retrieval_rules(q)
        assert plan is not None and plan.source == "rules" and plan.knowledge_type == "capabilities", q
    # an industry in the question means it is an industry question, planned the usual way
    plan = plan_retrieval_rules("what does econz do for manufacturing")
    assert plan is None or plan.knowledge_type != "capabilities" or plan.target_industries
