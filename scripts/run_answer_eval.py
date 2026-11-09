"""
scripts/run_answer_eval.py

End-to-end answer quality: runs every conversation in eval/answer_gold.json through the real pipeline
(retrieval, generation, deliverables) and scores each answer with deterministic checks
(src/evaluation/answer_checks.py), optionally plus a model-based judge.

    python scripts/run_answer_eval.py                       # all cases, current settings
    python scripts/run_answer_eval.py --ids greeting,one_pager --show-text
    python scripts/run_answer_eval.py --thinking 1024       # try the answer model with some thinking
    python scripts/run_answer_eval.py --judge               # add a 1-5 judge score (relevance, helpfulness, naturalness)
    python scripts/run_answer_eval.py --out eval/runs/base.json
    python scripts/run_answer_eval.py --compare eval/runs/base.json eval/runs/thinking.json
    python scripts/run_answer_eval.py --min-pass 0.85       # exit 1 below the bar (use it before a deploy)

It needs the local Qdrant index, so stop the local backend first (the index is single-process).
It calls the real model and Cloud SQL, so it costs a little and takes a few minutes.
"""
import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from src.quality.answer_checks import check_answer, score, words  # noqa: E402

JUDGE_SYSTEM = """You grade an AI sales assistant's answer. Output ONLY JSON:
{"relevance": 1-5, "helpfulness": 1-5, "naturalness": 1-5, "reason": "<one short sentence>"}
- relevance: does it answer what the user asked, staying on the topic of the conversation?
- helpfulness: would a salesperson be able to use it as it is? specific, not generic filler.
- naturalness: reads like a knowledgeable colleague, not a template or a report dump.
Be strict: 5 is rare."""


def summarise(resp):
    """Plain outcome of one assistant turn (what the checks look at)."""
    from src.generation.render_markdown import render_sections_markdown

    g = resp.grounded_response
    text = ""
    intent = ""
    if resp.clarification_needed:
        text = resp.clarification_message or ""
    elif g is not None:
        intent = getattr(g, "intent", "") or ""
        text = render_sections_markdown(g) if intent != "CHAT" else (g.sections[0].claims[0].text if g.sections and g.sections[0].claims else "")
    return {
        "text": text,
        "intent": intent,
        "clarification": bool(resp.clarification_needed),
        "deliverables": [
            {"type": d.type.value, "status": d.validation_status, "content": d.content if d.validation_status == "PASS" else {}}
            for d in (resp.deliverables or [])
        ],
        "latency_ms": resp.total_latency_ms,
    }


def judge(question, answer):
    try:
        from src.config import cfg
        from src.utils.gemini_client import get_gemini_client, thinking_kwargs

        r = get_gemini_client().models.generate_content(
            model=cfg.GENERATION_MODEL,
            contents=f"USER QUESTION:\n{question}\n\nASSISTANT ANSWER:\n{answer[:4000]}",
            config={"system_instruction": JUDGE_SYSTEM, "response_mime_type": "application/json",
                    "temperature": 0.0, **thinking_kwargs()},
        )
        return json.loads(r.text)
    except Exception as exc:
        return {"error": str(exc)[:80]}


def run_case(case, sender):
    from src.conversation.conversational_pipeline import process_conversation_turn

    conv = f"eval_{case['id']}_{uuid.uuid4().hex[:6]}"
    for earlier in case.get("turns", []):
        process_conversation_turn(earlier, conv, sender=sender)
    t0 = time.perf_counter()
    resp = process_conversation_turn(case["q"], conv, sender=sender)
    out = summarise(resp)
    out["wall_ms"] = round((time.perf_counter() - t0) * 1000)
    return out


def compare(a_path, b_path):
    a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a_path, b_path))
    print(f"{'case':34} {'A pass':>7} {'B pass':>7} {'A sec':>7} {'B sec':>7}   (A={a_path}, B={b_path})")
    for cid in a["cases"]:
        if cid not in b["cases"]:
            continue
        ca, cb = a["cases"][cid], b["cases"][cid]
        flag = "  <- B better" if cb["score"] > ca["score"] else ("  <- B worse" if cb["score"] < ca["score"] else "")
        print(f"{cid:34} {ca['score']:7.2f} {cb['score']:7.2f} {ca['wall_ms'] / 1000:7.1f} {cb['wall_ms'] / 1000:7.1f}{flag}")
    print(f"{'MEAN':34} {a['mean_score']:7.2f} {b['mean_score']:7.2f} {a['mean_sec']:7.1f} {b['mean_sec']:7.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=str(ROOT / "eval" / "answer_gold.json"))
    ap.add_argument("--ids", default="", help="comma-separated case ids to run")
    ap.add_argument("--thinking", type=int, default=None, help="LLM_THINKING_BUDGET for this run (-1 = model default)")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--show-text", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--min-pass", type=float, default=0.0)
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = ap.parse_args()

    if args.compare:
        compare(*args.compare)
        return
    if args.thinking is not None:
        os.environ["LLM_THINKING_BUDGET"] = str(args.thinking)

    cases = json.loads(Path(args.gold).read_text(encoding="utf-8"))["cases"]
    if args.ids:
        wanted = set(args.ids.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    sender = {"name": "Eval User", "email": "eval.user@econz.net"}

    report = {}
    for case in cases:
        try:
            outcome = run_case(case, sender)
        except Exception as exc:      # a crash is a failed case, not a stopped run
            outcome = {"text": "", "intent": "", "clarification": False, "deliverables": [], "latency_ms": 0, "wall_ms": 0, "error": f"{type(exc).__name__}: {exc}"}
        results = check_answer(case, outcome)
        if outcome.get("error"):
            results.append(("runs without error", False, outcome["error"]))
        sc = score(results)
        entry = {"score": sc, "wall_ms": outcome["wall_ms"], "failed": [(n, d) for n, ok, d in results if not ok]}
        if args.judge and outcome["text"] and not outcome["deliverables"]:    # a deliverable turn has only a one-line text
            entry["judge"] = judge(case["q"], outcome["text"])
        report[case["id"]] = entry
        mark = "PASS" if sc == 1.0 else "FAIL"
        extra = ""
        if "judge" in entry and "relevance" in entry["judge"]:
            j = entry["judge"]
            extra = f"  judge r{j['relevance']}/h{j['helpfulness']}/n{j['naturalness']}"
        print(f"{mark} {case['id']:34} {sc:4.2f}  {outcome['wall_ms'] / 1000:5.1f}s  {words(outcome['text']):4d} words{extra}")
        for name, detail in entry["failed"]:
            print(f"       x {name}: {detail}")
        if args.show_text:
            print("       " + outcome["text"][:700].replace("\n", "\n       "))
        sys.stdout.flush()

    n = len(report)
    mean = sum(r["score"] for r in report.values()) / n if n else 0.0
    passed = sum(1 for r in report.values() if r["score"] == 1.0)
    mean_sec = sum(r["wall_ms"] for r in report.values()) / n / 1000 if n else 0.0
    print(f"\ncases={n}  fully passing={passed}/{n}  mean score={mean:.3f}  mean time={mean_sec:.1f}s"
          + (f"  thinking={os.environ.get('LLM_THINKING_BUDGET', 'default(0)')}"))
    if args.judge:
        js = [r["judge"] for r in report.values() if "relevance" in r.get("judge", {})]
        if js:
            print("judge means: " + "  ".join(f"{k}={sum(j[k] for j in js) / len(js):.2f}" for k in ("relevance", "helpfulness", "naturalness")))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"cases": report, "mean_score": mean, "mean_sec": mean_sec,
                                              "thinking": os.environ.get("LLM_THINKING_BUDGET")}, indent=2), encoding="utf-8")
    sys.stdout.flush()
    os._exit(1 if mean < args.min_pass else 0)   # the embedded Qdrant client can raise at shutdown; the result is printed


if __name__ == "__main__":
    main()
