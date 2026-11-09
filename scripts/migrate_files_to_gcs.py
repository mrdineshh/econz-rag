"""
scripts/migrate_files_to_gcs.py

Uploads all local PDFs (from the 5 batch folders) and generated artifacts (from data/outputs/)
to Google Cloud Storage with SHA-256 verification.

GCS Layout:
  gs://<GCS_BUCKET>/sources/fintech/<filename>.pdf
  gs://<GCS_BUCKET>/sources/cloud/<filename>.pdf
  gs://<GCS_BUCKET>/sources/ai_genai/<filename>.pdf
  gs://<GCS_BUCKET>/sources/google_workspace/<filename>.pdf
  gs://<GCS_BUCKET>/sources/cross_industry/<filename>.pdf
  gs://<GCS_BUCKET>/outputs/pptx/<filename>.pptx
  gs://<GCS_BUCKET>/outputs/eml/<filename>.eml

Usage:
  python scripts/migrate_files_to_gcs.py
"""

import os
import sys
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.storage.gcs_storage import (
    upload_pdf,
    upload_pptx,
    upload_bytes,
    GCS_BUCKET,
    GCP_PROJECT,
    _sha256_of_file,
)

BATCH_FOLDERS = {
    "fintech":           PROJECT_ROOT / "RAG_Engine_Batch_01_10_Fintech_Use_Cases_6plus_pages",
    "cloud":             PROJECT_ROOT / "RAG_Engine_Batch_02_10_Cloud_Transformation_6plus_pages",
    "ai_genai":          PROJECT_ROOT / "RAG_Engine_Batch_03_10_AI_GenAI_6plus_pages",
    "google_workspace":  PROJECT_ROOT / "RAG_Engine_Batch_04_10_Google_Workspace_6plus_pages",
    "cross_industry":    PROJECT_ROOT / "RAG_Engine_Email_Template_Pack_3_Documents_6plus_pages",
}

OUTPUTS_DIR = PROJECT_ROOT / "data" / "outputs"


def migrate_source_pdfs() -> list[dict]:
    """Discover all local PDFs across batch folders and upload to GCS."""
    tasks = []
    print("\n--- Scanning Source PDFs ---")
    for industry, folder in BATCH_FOLDERS.items():
        if not folder.exists():
            print(f"  [WARN] Folder not found: {folder}")
            continue
        pdf_files = list(folder.glob("*.pdf")) + list(folder.glob("*.PDF"))
        print(f"  Found {len(pdf_files)} PDFs in {folder.name} ({industry})")
        for pdf_path in pdf_files:
            tasks.append((pdf_path, industry))

    results = []
    print(f"\n--- Uploading {len(tasks)} Source PDFs to gs://{GCS_BUCKET}/sources/ ---")
    with ThreadPoolExecutor(max_workers=4) as executor:
        future_to_task = {
            executor.submit(upload_pdf, pdf_path, industry): (pdf_path, industry)
            for pdf_path, industry in tasks
        }
        for future in as_completed(future_to_task):
            pdf_path, industry = future_to_task[future]
            try:
                gcs_uri = future.result()
                results.append({
                    "type": "source_pdf",
                    "file": pdf_path.name,
                    "industry": industry,
                    "gcs_uri": gcs_uri,
                    "status": "ok",
                })
            except Exception as e:
                print(f"  [ERROR] Failed to upload {pdf_path.name}: {e}")
                results.append({
                    "type": "source_pdf",
                    "file": pdf_path.name,
                    "industry": industry,
                    "status": "error",
                    "error": str(e),
                })
    return results


def migrate_output_artifacts() -> list[dict]:
    """Upload existing generated PPTX / EML files to GCS."""
    if not OUTPUTS_DIR.exists():
        print("  No data/outputs/ directory found. Skipping outputs migration.")
        return []

    pptx_files = list(OUTPUTS_DIR.glob("*.pptx"))
    eml_files = list(OUTPUTS_DIR.glob("*.eml"))
    print(f"\n--- Uploading Output Artifacts ({len(pptx_files)} PPTX, {len(eml_files)} EML) ---")

    results = []
    for pptx in pptx_files:
        try:
            gcs_uri = upload_pptx(pptx)
            results.append({"type": "output_pptx", "file": pptx.name, "gcs_uri": gcs_uri, "status": "ok"})
        except Exception as e:
            print(f"  [ERROR] Failed pptx upload {pptx.name}: {e}")
            results.append({"type": "output_pptx", "file": pptx.name, "status": "error", "error": str(e)})

    for eml in eml_files:
        try:
            content = eml.read_bytes()
            gcs_uri = upload_bytes(content, f"outputs/eml/{eml.name}", content_type="message/rfc822")
            results.append({"type": "output_eml", "file": eml.name, "gcs_uri": gcs_uri, "status": "ok"})
        except Exception as e:
            print(f"  [ERROR] Failed eml upload {eml.name}: {e}")
            results.append({"type": "output_eml", "file": eml.name, "status": "error", "error": str(e)})

    return results


def main():
    print(f"=== GCS File Migration ===")
    print(f"Target Bucket: {GCS_BUCKET}")
    print(f"Project:       {GCP_PROJECT}")

    source_results = migrate_source_pdfs()
    output_results = migrate_output_artifacts()

    all_results = source_results + output_results
    ok_count = sum(1 for r in all_results if r.get("status") == "ok")
    err_count = sum(1 for r in all_results if r.get("status") == "error")

    report_path = PROJECT_ROOT / "scratch" / "gcs_migration_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(all_results, indent=2))

    print(f"\n=== Summary ===")
    print(f"Total files processed: {len(all_results)}")
    print(f"Successful:           {ok_count}")
    print(f"Failed:               {err_count}")
    print(f"Report saved to:      {report_path}")


if __name__ == "__main__":
    main()
