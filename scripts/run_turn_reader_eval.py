"""
scripts/run_turn_reader_eval.py

How well is a message understood? Scores two readers against eval/understanding_gold.json:

  * "today"  - the routing the pipeline uses now (rules + the query-understanding agent)
  * "reader" - the single model-based reading in src/conversation/turn_reader.py

and prints where they agree, where each is wrong, and how long each takes. Routing is not changed by
this script; it is the evidence for deciding whether to switch.

    python scripts/run_turn_reader_eval.py
    python scripts/run_turn_reader_eval.py --only-disagreements
    python scripts/run_turn_reader_eval.py --skip-today        # reader only (faster)
    python scripts/run_turn_reader_eval.py --out eval/runs/reader.json

It calls the real model (a short call per message), so it costs very little and takes about a minute.
It never starts retrieval or generation, so it does not need the Qdrant index.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from src.conversation.conversation_models import ConversationState, ConversationTurn, ResolvedQuery, TurnIntent  # noqa: E402
from src.conversation import followup, turn_reader  # noqa: E402
from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedResponse, GroundedSection  # noqa: E402


def build_state(history, pending):
    """A real ConversationState from the compact fixture (same objects the pipeline keeps)."""
    state = ConversationState(conversation_id="eval")
    for i, h in enumerate(history or [], start=1):
        resolved = ResolvedQuery(original_user_query=h["user"], standalone_query=h["user"],
                                 turn_intent=TurnIntent.NEW_QUERY)
        g = None
        if h.get("assistant") is not None:
            items = h.get("items") or []
            if items:
                sections = [GroundedSection(label=lbl, style="bullets",
                                            claims=[CitedClaim(text=f"{lbl}: {h['assistant'][:80]}", level=EvidenceLevel.FACT, chunk_ids=[f"c{j}"])])
                            for j, lbl in enumerate(items, 1)]
            else:
                sections = [GroundedSection(label="Answer", style="paragraph",
                                            claims=[CitedClaim(text=h["assistant"], level=EvidenceLevel.FACT, chunk_ids=["c1"])])]
            g = GroundedResponse(query=h["user"], intent="FACTUAL_LOOKUP", sections=sections, chunk_ids_used=["c1"])
        state.turns.append(ConversationTurn(turn_id=i, user_query=h["user"], resolved_query=resolved, grounded_response=g))
    if pending:
        state.pending_email = {"request": "draft an email", "details": {}}
    return state


def today_act(state, message):
    """The decision the current pipeline makes for this message, in the reader's vocabulary."""
    if state.pending_email:
        return "answer"
    prev = followup.previous_answer_turn(state)
    if prev is not None:
        blob = f"{followup.assistant_text_of(prev, 3000)} {prev.resolved_query.standalone_query}"
        ordinal = followup.ordinal_reference(message)
        if ordinal is not None and followup.section_for_ordinal(prev, ordinal) is not None:
            return "detail"
        if followup.is_analysis_followup(message, blob):
            return "analysis"
        if followup.is_refinement_request(message, blob):
            return "rework"
    from src.conversation.query_understanding_agent import QueryCategory, understand_query

    history = [{"user_query": t.user_query, "standalone_query": t.resolved_query.standalone_query} for t in state.turns[-4:]]
    prior = state.turns[-1].resolved_query.standalone_query if state.turns else ""
    cat = understand_query(message, history, prior).category
    return {QueryCategory.CHAT: "chat", QueryCategory.DELIVERABLE: "deliverable",
            QueryCategory.DELIVERABLE_FOLLOWUP: "deliverable"}.get(cat, "lookup")


def grade(case, act, reading=None):
    """Right act (a list in the case means any of them) and, for the reader, its extra details."""
    want = case["expect"]["act"]
    wants = want if isinstance(want, list) else [want]
    problems = []
    if act not in wants:
        problems.append(f"act {act!r}, wanted {'/'.join(wants)}")
    if reading is not None and act in wants:
        e = case["expect"]
        if "item_index" in e and reading.item_index != e["item_index"]:
            problems.append(f"item_index {reading.item_index}, wanted {e['item_index']}")
        if "deliverable" in e and e["deliverable"] not in reading.deliverables:
            problems.append(f"deliverables {reading.deliverables}, wanted {e['deliverable']}")
        if "missing" in e:
            if bool(e["missing"]) != bool(reading.missing_info):
                problems.append(f"missing_info {reading.missing_info}, wanted {e['missing'] or 'nothing missing'}")
        if "length" in e and reading.length != e["length"]:
            problems.append(f"length {reading.length}, wanted {e['length']}")
        for term in e.get("standalone_has", []):
            if term.lower() not in (reading.standalone_query or "").lower():
                problems.append(f"standalone query {reading.standalone_query!r} lacks {term!r}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=str(ROOT / "eval" / "understanding_gold.json"))
    ap.add_argument("--only-disagreements", action="store_true")
    ap.add_argument("--skip-today", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cases = json.loads(Path(args.gold).read_text(encoding="utf-8"))["cases"]
    rows, t_today, t_reader = [], [], []
    for case in cases:
        state = build_state(case.get("history"), case.get("pending_email"))
        msg = case["q"]
        off_topic = case["expect"]["act"] == "off_topic"     # today's rules look it up and dead-end later: not comparable

        today = None
        if not args.skip_today and not off_topic:
            t0 = time.perf_counter()
            try:
                today = today_act(state, msg)
            except Exception as exc:
                today = f"error:{type(exc).__name__}"
            t_today.append((time.perf_counter() - t0) * 1000)
        reading = turn_reader.read_turn(msg, turn_reader.conversation_digest(state))
        t_reader.append(reading.latency_ms)

        p_today = grade(case, today) if today is not None else None
        p_reader = grade(case, reading.act, reading) if not reading.error else [f"error {reading.error}"]
        rows.append({"id": case["id"], "q": msg, "today": today, "reader": reading.act,
                     "today_ok": None if p_today is None else not p_today, "reader_ok": not p_reader,
                     "today_problems": p_today, "reader_problems": p_reader, "reading": reading.as_dict()})

    def pct(key):
        scored = [r for r in rows if r[key] is not None]
        return (sum(1 for r in scored if r[key]) / len(scored), len(scored)) if scored else (0.0, 0)

    print(f"{'case':36} {'expected':12} {'today':12} {'reader':12}")
    for r, case in zip(rows, cases):
        exp = case["expect"]["act"]
        exp = "/".join(exp) if isinstance(exp, list) else exp
        if args.only_disagreements and r["today_ok"] == r["reader_ok"]:
            continue
        t = "-" if r["today_ok"] is None else ("ok" if r["today_ok"] else f"X {r['today']}")
        d = "ok" if r["reader_ok"] else f"X {r['reader']}"
        print(f"{r['id']:36} {exp:12} {t:12} {d:12}")
        for p in r["reader_problems"]:
            print(f"      reader: {p}")
        if r["today_problems"]:
            for p in r["today_problems"]:
                print(f"      today:  {p}")
    a_t, n_t = pct("today_ok")
    a_r, n_r = pct("reader_ok")
    print(f"\ntoday  : {a_t:.0%} right on {n_t} comparable messages" + (f", {sum(t_today) / len(t_today):.0f} ms average" if t_today else ""))
    print(f"reader : {a_r:.0%} right on {n_r} messages, {sum(t_reader) / len(t_reader):.0f} ms average")
    only_reader = [r["id"] for r in rows if r["reader_ok"] and r["today_ok"] is False]
    only_today = [r["id"] for r in rows if r["today_ok"] and not r["reader_ok"]]
    print(f"reader right, today wrong: {only_reader or 'none'}")
    print(f"today right, reader wrong: {only_today or 'none'}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"rows": rows, "today_accuracy": a_t, "reader_accuracy": a_r}, indent=2), encoding="utf-8")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
