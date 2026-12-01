"""
scripts/run_phase4_qdrant.py

CLI execution script for Phase 4: Embeddings + Qdrant Semantic Index.

Usage:
    python scripts/run_phase4_qdrant.py
    python scripts/run_phase4_qdrant.py --dry-run
    python scripts/run_phase4_qdrant.py --force-reembed
    python scripts/run_phase4_qdrant.py --collection econz_chunks
"""

import argparse
import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.phase4_pipeline import run_phase4, REPORT_PATH
from src.ingestion.qdrant_indexer import get_embedding_config


def main():
    config = get_embedding_config()
    parser = argparse.ArgumentParser(description="Run Phase 4: Embeddings + Qdrant Semantic Index")
    parser.add_argument(
        "--db-url",
        type=str,
        default=None,
        help="Override DATABASE_URL environment variable",
    )
    parser.add_argument(
        "--qdrant-url",
        type=str,
        default=None,
        help="Override QDRANT_URL environment variable",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=config["collection_name"],
        help=f"Target Qdrant collection name (default: {config['collection_name']})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Embedding model name (default: {config['model']})",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=None,
        help=f"Embedding dimension (default: {config['dimension']})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=f"Batch size for embedding generation (default: {config['batch_size']})",
    )
    parser.add_argument(
        "--force-reembed",
        action="store_true",
        help="Force re-embedding of all chunks even if hashes match existing Qdrant points",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run in dry-run mode (generates and validates embeddings without upserting to Qdrant)",
    )

    args = parser.parse_args()

    if args.db_url:
        os.environ["DATABASE_URL"] = args.db_url
    if args.qdrant_url:
        os.environ["QDRANT_URL"] = args.qdrant_url
    if args.model:
        os.environ["EMBEDDING_MODEL"] = args.model
    if args.dim:
        os.environ["EMBEDDING_DIMENSION"] = str(args.dim)
    if args.batch_size:
        os.environ["EMBEDDING_BATCH_SIZE"] = str(args.batch_size)

    active_config = get_embedding_config()

    print("=" * 72)
    print("  PHASE 4: EMBEDDINGS + QDRANT SEMANTIC INDEX")
    print("=" * 72)
    print(f"  Collection Name     : {args.collection}")
    print(f"  Embedding Model     : {active_config['model']}")
    print(f"  Embedding Dimension : {active_config['dimension']}")
    print(f"  Batch Size          : {active_config['batch_size']}")
    print(f"  Force Re-embed      : {args.force_reembed}")
    print(f"  Dry Run Mode        : {args.dry_run}")
    print("-" * 72)

    try:
        result = run_phase4(
            collection_name=args.collection,
            force_reembed=args.force_reembed,
            dry_run=args.dry_run,
            write_artifacts=True,
        )

        print("\n[RESULT]")
        print(f"  Status                 : {result.get('status')}")
        print(f"  Validation Passed      : {result.get('validation_passed')}")
        print(f"  PostgreSQL Chunks Total: {result.get('postgresql_chunks_total')}")
        print(f"  Points Inserted        : {result.get('points_inserted')}")
        print(f"  Points Updated         : {result.get('points_updated')}")
        print(f"  Points Skipped (Unchg) : {result.get('points_skipped')}")
        print(f"  Points Failed          : {result.get('points_failed')}")
        print(f"  Points Retired         : {result.get('points_retired', 0)}")
        print(f"  Qdrant Points Final    : {result.get('qdrant_points_final')}")
        print(f"  Stale Points Detected  : {result.get('stale_points_count')}")

        if result.get("validation_errors"):
            print("\n[ERRORS]")
            for err in result["validation_errors"]:
                print(f"  - {err}")
            sys.exit(1)

        print(f"\n[OK] Phase 4 indexing completed successfully.")
        print(f"     Report written to: {REPORT_PATH}")
        sys.exit(0)

    except Exception as e:
        print(f"\n[FATAL ERROR] Phase 4 execution failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
