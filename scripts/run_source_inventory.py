"""
scripts/run_source_inventory.py

Phase 1 CLI entry point — GCS Source Inventory & Validation.

Discovers all objects under gs://<GCS_BUCKET>/sources/, validates Markdown
frontmatter, computes content hashes, detects duplicates, and writes:

  artifacts/ingestion/source_inventory.json
  artifacts/ingestion/source_inventory_report.txt

This script is READ-ONLY with respect to PostgreSQL and Qdrant.
It never writes to sources/ or modifies any source file.

Usage:
    # From project root
    python scripts/run_source_inventory.py

    # Custom output directory
    python scripts/run_source_inventory.py --output-dir artifacts/ingestion

    # Custom bucket / prefix (overrides env vars)
    python scripts/run_source_inventory.py --bucket my-bucket --prefix sources/

Prerequisites:
    gcloud auth application-default login   (local dev)
    GCS_BUCKET=econz-rag-assets             (in .env or environment)
    pip install google-cloud-storage python-dotenv pyyaml

GCP Permissions required (read-only):
    storage.objects.list   on the bucket
    storage.objects.get    on the source objects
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
    pass  # python-dotenv optional; env vars may be set externally

from src.ingestion.source_inventory import GCSSourceInventory


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 1: GCS Source Inventory & Validation (READ-ONLY). "
            "Scans gs://<bucket>/sources/ and produces source_inventory.json."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "artifacts" / "ingestion"),
        help="Directory to write source_inventory.json and the report.",
    )
    parser.add_argument(
        "--bucket",
        default=None,
        help="Override GCS_BUCKET env var.",
    )
    parser.add_argument(
        "--prefix",
        default="sources/",
        help="GCS prefix to scan recursively.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    # Apply optional overrides
    kwargs: dict = {}
    if args.bucket:
        kwargs["bucket"] = args.bucket
    if args.prefix:
        kwargs["source_prefix"] = args.prefix

    print(f"\n{'=' * 60}")
    print("  PHASE 1 -- GCS SOURCE INVENTORY")
    print(f"{'=' * 60}")
    print(f"  Output dir : {output_dir}")
    print()

    try:
        inventory = GCSSourceInventory(**kwargs)
        records = inventory.scan()
        inventory.write_artifacts(records, output_dir=output_dir)

        valid = sum(1 for r in records if r["status"] == "VALID")
        invalid = sum(1 for r in records if r["status"] == "INVALID")
        unsupported = sum(1 for r in records if r["status"] == "UNSUPPORTED_FILE_TYPE")
        errors = sum(1 for r in records if r["status"] in ("PARSE_ERROR", "DOWNLOAD_ERROR"))

        print(f"\n[PASS] Phase 1 complete.")
        print(f"  Total objects  : {len(records)}")
        print(f"  Valid          : {valid}")
        print(f"  Invalid        : {invalid}")
        print(f"  Unsupported    : {unsupported}")
        print(f"  Errors         : {errors}")
        print(f"\n  Inventory      : {output_dir / 'source_inventory.json'}")
        print(f"  Report         : {output_dir / 'source_inventory_report.txt'}")
        sys.exit(0)

    except KeyboardInterrupt:
        print("\n[ABORTED] Inventory cancelled by user.")
        sys.exit(130)

    except Exception as exc:
        print(f"\n[FAIL] {type(exc).__name__}: {exc}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
