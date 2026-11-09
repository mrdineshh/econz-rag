"""
scripts/run_review_checks.py

Replays the questions the solutions team reviewed and checks whether the system now follows their corrections and
still covers the answers they confirmed. It asks the real system and a model, so it needs the same access the app has
(the database, the library and a Gemini key) and takes a few seconds per check.

    python scripts/run_review_checks.py                 # with the reviewed guidance (the system as it runs)
    python scripts/run_review_checks.py --no-guidance   # the same checks without it: the "before" picture
    python scripts/run_review_checks.py --limit 20

The exit code is 1 when any check failed, so it can be run before a release.
"""
import argparse
import os
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def make_ask():
    """A function that asks the system a question in a fresh conversation and returns the answer's text."""
    from src.conversation.conversation_store import InMemoryConversationStore
    from src.conversation.conversational_pipeline import process_conversation_turn
    from src.generation.render_markdown import render_sections_markdown

    def ask(question: str) -> str:
        response = process_conversation_turn(
            question, f"review-check-{uuid.uuid4().hex[:8]}", store=InMemoryConversationStore())
        grounded = response.grounded_response
        if grounded is None:
            return response.clarification_message or ""
        text = render_sections_markdown(grounded)
        if not text and grounded.sections:
            text = " ".join(c.text for s in grounded.sections for c in s.claims)
        return text
    return ask


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-guidance", action="store_true", help="ask without the reviewed guidance (the baseline)")
    ap.add_argument("--limit", type=int, default=50, help="how many reviewed answers of each kind to check")
    args = ap.parse_args()
    if args.no_guidance:
        os.environ["REVIEW_GUIDANCE"] = "false"

    from src.evaluation.review_checks import format_report, run_checks, summarise
    from src.storage import review_store

    reviews = (review_store.list_reviews("wrong", "any", args.limit)["reviews"]
               + review_store.list_reviews("correct", "any", args.limit)["reviews"])
    results = run_checks(reviews, make_ask())
    print(f"({'without' if args.no_guidance else 'with'} the reviewed guidance)")
    print(format_report(results))
    sys.stdout.flush()
    return 1 if summarise(results)["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
