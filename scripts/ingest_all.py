"""
scripts/ingest_all.py

ONE command for the ingestion pipeline. It runs the four existing phase scripts as they are (nothing in them is changed) and adds
the checks around them.

    python scripts/ingest_all.py                       # CHECK (the default): what would change? Touches nothing but a new run folder.
    python scripts/ingest_all.py --apply               # database + a CANDIDATE copy of the index; the live index is not touched
    python scripts/ingest_all.py --promote-index RUN   # copy a finished candidate over the live index (after a backup)

Exit codes: 0 nothing to do / done | 10 changes found (check) | 1 failed | 2 refused by a guard. They are stable, so a scheduler can use them.

It manages MARKDOWN content only. It never deletes (removals are reported), never forces a re-embed, never writes to the bucket and
never deploys. See src/ingestion/orchestrator.py for the rules and the reasons.
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

from src.ingestion.orchestrator import Paths, run_command  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="One command for the ingestion pipeline (check by default).",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="after the check: write the database and build a candidate index")
    mode.add_argument("--promote-index", metavar="RUN_ID", default="", help="copy that run's candidate index over data/qdrant_db (after a backup)")
    ap.add_argument("--db-url", default="", help="override DATABASE_URL for Phases 3 and 4 (from this machine: the Cloud SQL proxy URL)")
    ap.add_argument("--bucket", default="", help="override GCS_BUCKET for the inventory")
    ap.add_argument("--allow-remote-qdrant", action="store_true", help="QDRANT_URL is set: write to that server directly (no candidate copy)")
    ap.add_argument("--live-index", default="", help="the index folder being served (the candidate is a copy of it); default data/qdrant_db")
    ap.add_argument("--push-baseline", action="store_true",
                    help="ONE-TIME: store the local last-ingested inventory and manifest in the bucket (ingestion/baseline/). Writes to the bucket.")
    args = ap.parse_args()

    paths = Paths(root=PROJECT_ROOT, live_index=Path(args.live_index) if args.live_index else None)
    if args.push_baseline:
        from src.ingestion.web_state import StateStore
        StateStore().push_baseline(paths.baseline_dir)
        print(f"Stored the baseline from {paths.baseline_dir} in the bucket (ingestion/baseline/).")
        sys.exit(0)

    selected = "promote" if args.promote_index else ("apply" if args.apply else "check")
    sys.exit(run_command(selected, paths, db_url=args.db_url, bucket=args.bucket,
                         allow_remote_qdrant=args.allow_remote_qdrant, promote_id=args.promote_index))


if __name__ == "__main__":
    main()
