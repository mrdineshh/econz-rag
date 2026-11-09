"""
scripts/answer_report.py

A quality review in one screen: how many answers, how many found nothing, thumbs up/down, which
questions went unanswered (content to write next), which were disliked and why, and which were slowest.

    python scripts/answer_report.py            # last 30 days
    python scripts/answer_report.py --days 7
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from src.storage.feedback_store import summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--limit", type=int, default=15)
    a = ap.parse_args()
    s = summary(a.days, a.limit)
    n = max(s["answers"], 1)
    print(f"Last {s['days']} days: {s['answers']} answers | no answer found: {s['no_answer']} ({s['no_answer'] / n:.0%}) "
          f"| thumbs up {s['thumbs_up']} / down {s['thumbs_down']}")
    for title, key, cols in (
        ("Questions with no answer (write this content next)", "unanswered_questions", ("n", "query")),
        ("Disliked answers", "disliked_questions", ("query", "reason")),
        ("Slowest questions (ms)", "slowest_questions", ("latency_ms", "query")),
    ):
        print(f"\n{title}")
        for r in s[key]:
            print("  " + "  |  ".join(str(r[c]) for c in cols))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
