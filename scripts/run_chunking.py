"""
scripts/run_chunking.py

Phase 2 CLI entry point — Document Parsing, Normalization & Semantic Chunking.

Reads Phase 1 source_inventory.json, downloads each valid Markdown document from GCS,
applies document-type-specific semantic chunking, validates the result, and writes:

  artifacts/ingestion/chunk_manifest.json
  artifacts/ingestion/phase2_chunking_report.txt

This script is READ-ONLY with respect to PostgreSQL, Qdrant, and GCS source objects.
It generates NO embeddings and makes NO LLM calls.

Usage:
    # From project root
    python scripts/run_chunking.py

    # Custom inventory path or output dir
    python scripts/run_chunking.py \\
        --inventory artifacts/ingestion/source_inventory.json \\
        --output-dir artifacts/ingestion

Prerequisites:
    gcloud auth application-default login  (local dev)
    Phase 1 inventory must already exist:  artifacts/ingestion/source_inventory.json

Stop after Phase 2. Do NOT proceed to PostgreSQL registration, embedding generation,
or Qdrant insertion until the chunk_manifest.json has been reviewed and approved.
"""

import argparse
import sys
from pathlib import Path

# ── Ensure project root is importable ────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── Load .env automatically ───────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

from src.ingestion.phase2_pipeline import run_phase2


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 2: Document Parsing, Normalization & Semantic Chunking (READ-ONLY). "
            "Reads Phase 1 source_inventory.json and produces chunk_manifest.json."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--inventory",
        default=str(PROJECT_ROOT / "artifacts" / "ingestion" / "source_inventory.json"),
        help="Path to Phase 1 source_inventory.json.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "artifacts" / "ingestion"),
        help="Directory to write chunk_manifest.json and phase2_chunking_report.txt.",
    )
    args = parser.parse_args()

    inventory_path = Path(args.inventory)
    output_dir = Path(args.output_dir)

    print(f"\n{'=' * 60}")
    print("  PHASE 2 -- SEMANTIC CHUNKING")
    print(f"{'=' * 60}")
    print(f"  Inventory  : {inventory_path}")
    print(f"  Output dir : {output_dir}")
    print()

    try:
        stats = run_phase2(
            inventory_path=inventory_path,
            output_dir=output_dir,
        )

        validation = stats["validation"]
        print(f"\n{'=' * 60}")
        if validation["is_valid"] and stats["documents_with_errors"] == 0:
            print("[PASS] Phase 2 complete.")
        else:
            print("[WARN] Phase 2 complete with issues — review report.")

        print(f"  Documents processed : {stats['documents_processed']}")
        print(f"  Phase 1 non-valid   : {stats['documents_skipped_phase1']} (skipped, expected)")
        print(f"  Processing errors   : {stats['documents_with_errors']}")
        print(f"  Chunks generated    : {stats['chunks_generated']}")
        print(f"  Validation          : {'PASSED' if validation['is_valid'] else 'FAILED'}")
        print(f"  Validation errors   : {len(validation['errors'])}")
        print()
        print(f"  Manifest : {output_dir / 'chunk_manifest.json'}")
        print(f"  Report   : {output_dir / 'phase2_chunking_report.txt'}")
        print(f"{'=' * 60}")

        # Exit non-zero only if Phase 2 itself had errors
        if not validation["is_valid"] or stats["documents_with_errors"] > 0:
            sys.exit(1)
        sys.exit(0)

    except FileNotFoundError as exc:
        print(f"\n[FAIL] {exc}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[ABORTED] Phase 2 cancelled by user.")
        sys.exit(130)
    except Exception as exc:
        print(f"\n[FAIL] {type(exc).__name__}: {exc}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
