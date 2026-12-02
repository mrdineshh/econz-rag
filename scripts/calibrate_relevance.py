"""
scripts/calibrate_relevance.py

Measures how the relevance scorer separates chunks that answer a question from chunks that do not, on the labelled gold set
(eval/retrieval_gold.json), and recommends the thresholds in src/config.py (RELEVANCE_*). Run it again whenever the scorer, its model, the
embedding model or the library changes: thresholds belong to a scorer, not to the code.

    python scripts/calibrate_relevance.py                          # the scorer the settings ask for (RELEVANCE_SCORER / RERANKER)
    python scripts/calibrate_relevance.py --scorer lexical --out report.json

For every gold question it retrieves the first-stage candidates, scores each against the question, and labels it:
  relevant   a chunk of the expected document (and of the expected section when the gold case names one)
  sibling    another chunk of an expected document (neither right nor wrong: left out of the precision figures)
  unrelated  any other chunk
Then it prints, for a range of thresholds, how many relevant chunks are kept (recall) and how many kept chunks are relevant (precision),
and recommends RELEVANCE_MIN_SCORE (the highest threshold that keeps the wanted recall), RELEVANCE_SUPPORT_MIN_SCORE and
RELEVANCE_PART_MIN_SCORE. It reads the library and calls the scorer; it changes nothing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GOLD = ROOT / "eval" / "retrieval_gold.json"


def _label(item, expected) -> str:
    for want in expected:
        if item.document_id != want["doc"]:
            continue
        section = (want.get("section") or "").lower()
        if not section:
            return "relevant"
        if section in f"{item.section} {item.section_heading_original}".lower():
            return "relevant"
    return "sibling" if any(item.document_id == w["doc"] for w in expected) else "unrelated"


def _percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p * len(ordered)))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", default="", help="vertex | cross | lexical (default: from the settings)")
    ap.add_argument("--candidates", type=int, default=0, help="candidates scored per question (default RELEVANCE_CANDIDATES)")
    ap.add_argument("--recall", type=float, default=0.95, help="the share of relevant chunks the minimum score must keep")
    ap.add_argument("--out", default="", help="write the raw scores to this JSON file")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    import os
    if args.scorer:
        os.environ["RELEVANCE_SCORER"] = args.scorer
    from src.config import cfg
    from src.retrieval import relevance
    from src.retrieval.retrieval_pipeline import retrieve_evidence

    scorer = relevance.make_scorer(cfg)
    n_candidates = args.candidates or cfg.RELEVANCE_CANDIDATES
    cases = json.loads(GOLD.read_text(encoding="utf-8"))["cases"]
    rows = []
    for case in cases:
        package = retrieve_evidence(query=case["q"], top_k=max(30, n_candidates), top_n=n_candidates)
        items = [{"chunk_id": i.chunk_id, "document_id": i.document_id, "document_title": i.document_title, "section": i.section,
                  "content": i.content} for i in package.items]
        try:
            scores = scorer.score(case["q"], items)
        except Exception as exc:
            print(f"scoring failed for {case['q']!r}: {type(exc).__name__}: {exc}")
            return 1
        for rank, (item, evidence, score) in enumerate(zip(items, package.items, scores), start=1):
            rows.append({"q": case["q"], "rank": rank, "chunk_id": item["chunk_id"], "doc": item["document_id"], "score": float(score),
                         "label": _label(evidence, case["expect"])})
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")

    by = {k: [r["score"] for r in rows if r["label"] == k] for k in ("relevant", "sibling", "unrelated")}
    print(f"scorer: {scorer.name}   questions: {len(cases)}   chunks scored: {len(rows)}   "
          f"relevant: {len(by['relevant'])}  sibling: {len(by['sibling'])}  unrelated: {len(by['unrelated'])}")
    for label, values in by.items():
        if values:
            print(f"  {label:10} min {min(values):.3f}   p10 {_percentile(values, .10):.3f}   median {_percentile(values, .5):.3f}   "
                  f"p90 {_percentile(values, .9):.3f}   max {max(values):.3f}")

    print("\n  threshold   recall of relevant   precision (relevant / relevant+unrelated)   unrelated kept")
    best = None
    steps = [round(x * 0.05, 2) for x in range(1, 20)]
    for t in steps:
        kept_rel = sum(1 for v in by["relevant"] if v >= t)
        kept_unrel = sum(1 for v in by["unrelated"] if v >= t)
        recall = kept_rel / len(by["relevant"]) if by["relevant"] else 0.0
        precision = kept_rel / (kept_rel + kept_unrel) if (kept_rel + kept_unrel) else 0.0
        print(f"  {t:>8.2f}   {recall:>16.1%}   {precision:>40.1%}   {kept_unrel:>14}")
        if recall >= args.recall:
            best = t
    if best is not None:
        print(f"\nRecommended RELEVANCE_MIN_SCORE={best}  (the highest threshold that keeps {args.recall:.0%} of the relevant chunks)")
    else:
        print(f"\nNo threshold keeps {args.recall:.0%} of the relevant chunks: the scorer does not separate them well enough for an absolute cut-off.")
    if by["relevant"]:
        print(f"Recommended RELEVANCE_SUPPORT_MIN_SCORE={max(0.05, round(_percentile(by['relevant'], .05) * 0.5, 2))}  "
              f"(half the 5th percentile of relevant chunks: supporting evidence worded differently)")
        print(f"Recommended RELEVANCE_PART_MIN_SCORE={max(0.05, round(_percentile(by['relevant'], .10), 2))}  (the 10th percentile of relevant chunks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
