"""
scripts/run_phase3_postgres.py

CLI execution script for Phase 3: PostgreSQL Persistence.

Usage:
    python scripts/run_phase3_postgres.py
    python scripts/run_phase3_postgres.py --dry-run
    python scripts/run_phase3_postgres.py --manifest artifacts/ingestion/chunk_manifest.json
"""

import argparse
import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.phase3_pipeline import run_phase3, MANIFEST_PATH, REPORT_PATH


def main():
    parser = argparse.ArgumentParser(description="Run Phase 3: PostgreSQL Persistence")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=MANIFEST_PATH,
        help="Path to chunk_manifest.json (default: artifacts/ingestion/chunk_manifest.json)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run persistence in dry-run mode (rolls back transaction without committing)",
    )
    parser.add_argument(
        "--db-url",
        type=str,
        default=None,
        help="Override DATABASE_URL environment variable for execution",
    )

    args = parser.parse_args()

    if args.db_url:
        os.environ["DATABASE_URL"] = args.db_url

    print("=" * 72)
    print("  PHASE 3: POSTGRESQL PERSISTENCE")
    print("=" * 72)
    print(f"  Manifest Path: {args.manifest}")
    print(f"  Dry Run Mode : {args.dry_run}")
    print("-" * 72)

    try:
        result = run_phase3(
            manifest_path=args.manifest,
            dry_run=args.dry_run,
            write_artifacts=True,
        )

        print("\n[RESULT]")
        print(f"  Status            : {result.get('status')}")
        print(f"  Validation Passed : {result.get('validation_passed')}")
        print(f"  Documents Total   : {result['documents']['total']} (Inserted: {result['documents']['inserted']}, Updated: {result['documents']['updated']}, Skipped: {result['documents']['skipped']})")
        print(f"  Sections Total    : {result['sections']['total']} (Inserted: {result['sections']['inserted']}, Updated: {result['sections']['updated']}, Skipped: {result['sections']['skipped']})")
        print(f"  Chunks Total      : {result['chunks']['total']} (Inserted: {result['chunks']['inserted']}, Updated: {result['chunks']['updated']}, Skipped: {result['chunks']['skipped']})")

        if result.get("validation_errors"):
            print("\n[ERRORS]")
            for err in result["validation_errors"]:
                print(f"  - {err}")
            sys.exit(1)

        print(f"\n[OK] Phase 3 persistence completed successfully.")
        print(f"     Report written to: {REPORT_PATH}")
        sys.exit(0)

    except Exception as e:
        print(f"\n[FATAL ERROR] Phase 3 execution failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
