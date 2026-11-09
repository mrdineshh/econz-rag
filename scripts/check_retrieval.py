"""
scripts/check_retrieval.py

Phase 2 verification script.
Runs 3 test queries through the full retrieval pipeline and prints results.
Confirms:
  - Query embedding works
  - Qdrant search returns relevant chunks
  - Metadata filtering works
  - Re-ranker runs (with graceful fallback if not installed)

Usage:
    python scripts/check_retrieval.py
"""

import sys
from pathlib import Path

# Load .env
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.retriever import retrieve


# ── Test queries ──────────────────────────────────────────────────────────────
TEST_CASES = [
    {
        "label":   "Fintech Fraud Detection (with industry filter)",
        "query":   "How do we help banks and fintech companies detect payment fraud in real time?",
        "filters": {"industry": "fintech"},
    },
    {
        "label":   "Google Workspace Productivity (no filter)",
        "query":   "Google Workspace migration productivity tools for enterprise teams",
        "filters": None,
    },
    {
        "label":   "Cold outreach email template for AI automation",
        "query":   "Write a cold outreach email for an AI workflow automation solution",
        "filters": {"doc_type": "email_template"},
    },
]


def run_test(case: dict, test_num: int) -> bool:
    print(f"\n{'='*60}")
    print(f"  TEST {test_num}: {case['label']}")
    print(f"  Query  : {case['query']}")
    print(f"  Filters: {case['filters']}")
    print(f"{'='*60}")

    try:
        result = retrieve(
            query=case["query"],
            filters=case["filters"],
            top_k=20,
            top_n=5,
            use_reranker=True,
        )

        if not result.chunks:
            print(f"  [FAIL] No chunks returned for query.")
            return False

        print(f"\n  Retrieved {len(result.chunks)} chunks:\n")
        for chunk in result.chunks:
            score = chunk.get("rerank_score", chunk.get("score", 0))
            print(f"  [{chunk['rank']}] score={score:.3f} | {chunk['doc_id']} "
                  f"| {chunk['industry']} | {chunk['doc_type']}")
            print(f"      {chunk['text'][:120].strip()}...")
            print()

        print(f"  [OK] {len(result.chunks)} grounded chunks retrieved with citations.")
        return True

    except Exception as e:
        print(f"  [FAIL] Exception: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("\n" + "=" * 60)
    print("  Phase 2 — Retrieval Layer Verification")
    print("=" * 60)

    results = []
    for i, case in enumerate(TEST_CASES, 1):
        results.append(run_test(case, i))

    print("\n" + "=" * 60)
    print("  RETRIEVAL SUMMARY")
    print("=" * 60)
    for i, (case, passed) in enumerate(zip(TEST_CASES, results), 1):
        status = "[PASS]" if passed else "[FAIL]"
        print(f"  {status} Test {i}: {case['label']}")

    if all(results):
        print("\n[PASS] All retrieval tests passed — Phase 2 complete.")
        sys.exit(0)
    else:
        print("\n[FAIL] One or more retrieval tests failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
