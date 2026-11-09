"""
scripts/run_eval.py

Retrieval evaluation: runs every case in eval/retrieval_gold.json through the retrieval layer and
reports recall@k and MRR, so a change to search can be judged by numbers instead of by feel.

    python scripts/run_eval.py                    # current settings
    python scripts/run_eval.py --k 5 --show-misses
    python scripts/run_eval.py --min-recall 0.85  # exit 1 below the bar (use it in CI)

It needs the local Qdrant index, so stop the local backend first (the index is single-process).
Retrieval only: no answer generation, so it is quick and cheap.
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

from src.retrieval.retrieval_pipeline import retrieve_evidence


def matches(item, exp):
    return item.document_id == exp["doc"] and exp["section"].lower() in (item.section or "").lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=str(ROOT / "eval" / "retrieval_gold.json"))
    ap.add_argument("--k", type=int, default=8, help="top-n chunks that count")
    ap.add_argument("--show-misses", action="store_true")
    ap.add_argument("--min-recall", type=float, default=0.0)
    args = ap.parse_args()

    cases = json.loads(Path(args.gold).read_text(encoding="utf-8"))["cases"]
    hits, rr_sum, misses, t0 = 0, 0.0, [], time.perf_counter()
    for case in cases:
        pkg = retrieve_evidence(query=case["q"], filters=None, top_k=max(30, args.k * 3), top_n=args.k)
        rank = next((i for i, it in enumerate(pkg.items, 1) if any(matches(it, e) for e in case["expect"])), None)
        if rank:
            hits += 1
            rr_sum += 1.0 / rank
        else:
            misses.append((case["q"], [f"{it.document_id[4:]}/{(it.section or '')[:28]}" for it in pkg.items[:4]]))
    n = len(cases)
    secs = time.perf_counter() - t0
    print(f"cases={n}  recall@{args.k}={hits / n:.3f}  MRR={rr_sum / n:.3f}  ({secs:.0f}s, {secs / n * 1000:.0f} ms/query)")
    if args.show_misses:
        for q, got in misses:
            print(f"  MISS  {q}\n        got: {got}")
    sys.stdout.flush()
    import os
    code = 1 if hits / n < args.min_recall else 0
    os._exit(code)   # the embedded Qdrant client can raise at interpreter shutdown; the result is already printed


if __name__ == "__main__":
    main()
