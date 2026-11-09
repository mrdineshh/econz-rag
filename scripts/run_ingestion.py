"""
scripts/run_ingestion.py

CLI entry point for Phase 1 ingestion.

Usage:
    # Normal run (append to existing collection)
    python scripts/run_ingestion.py

    # Clean re-ingest (drops + recreates the Qdrant collection)
    python scripts/run_ingestion.py --recreate

Prerequisites:
    docker compose up -d
    $env:GEMINI_API_KEY = "your-key"
    pip install pymupdf langchain langchain-text-splitters google-generativeai qdrant-client psycopg2-binary python-dotenv
"""

import sys
import argparse
from pathlib import Path

# ── Load .env file automatically if present ───────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass   # python-dotenv is optional; env vars can be set manually

# ── Ensure project root is on sys.path so `src.*` imports work ───────────────
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.pipeline import run_ingestion


def main():
    parser = argparse.ArgumentParser(
        description="Run the RAG ingestion pipeline over all RAG_Engine_Batch_* PDFs."
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate the Qdrant collection before ingesting.",
    )
    args = parser.parse_args()

    try:
        summary = run_ingestion(
            project_root=PROJECT_ROOT,
            recreate_collection=args.recreate,
        )
        print(f"\n[PASS] Ingested {summary['documents_ingested']} documents -> "
              f"{summary['total_chunks']} chunks -> Qdrant + SQLite")
        sys.exit(0)

    except EnvironmentError as e:
        print(f"\n[FAIL] Environment error: {e}")
        sys.exit(1)

    except Exception as e:
        print(f"\n[FAIL] Ingestion failed: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
