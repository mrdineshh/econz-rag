"""
src/ingestion/pdf_loader.py

Discovers and loads all PDFs from Google Cloud Storage.
Uses pypdf (pure Python) with fallback to PyMuPDF.

GCS layout:
  gs://<GCS_BUCKET>/sources/fintech/FIN-001_...pdf
  gs://<GCS_BUCKET>/sources/cloud/CLO-001_...pdf
  ... etc.

To add a new PDF: upload it to the correct GCS prefix, then re-run ingestion.
To remove a PDF: delete it from GCS, re-run ingestion with recreate_collection=True.

Returns structured document dicts ready for chunking:
{
    "doc_id":      str,   # e.g. "FIN-001"
    "filename":    str,   # e.g. "FIN-001_AI_Powered_Fraud_Detection.pdf"
    "industry":    str,   # "fintech" | "cloud" | "ai_genai" | "google_workspace" | "cross_industry"
    "doc_type":    str,   # "use_case" | "email_template"
    "full_text":   str,   # extracted text
    "source_path": str,   # GCS URI: gs://econz-rag-assets/sources/fintech/FIN-001_...pdf
}
"""

import re
import tempfile
from pathlib import Path

from src.storage.gcs_storage import list_all_pdfs, download_to_file

# ── Industry → doc_type mapping ───────────────────────────────────────────────
INDUSTRY_DOC_TYPE = {
    "fintech":          "use_case",
    "cloud":            "use_case",
    "ai_genai":         "use_case",
    "google_workspace": "use_case",
    "cross_industry":   "email_template",
}


def _extract_doc_id(filename: str) -> str:
    """Extract document ID prefix like 'FIN-001' or 'EMAIL-001'."""
    match = re.match(r"^([A-Z]+-\d+)", filename)
    return match.group(1) if match else filename.replace(".pdf", "")


def _extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract clean text using pypdf with PyMuPDF fallback."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(pdf_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n--- PAGE BREAK ---\n\n".join(p.strip() for p in pages)
    except ImportError:
        import fitz
        doc = fitz.open(str(pdf_path))
        pages = [page.get_text("text").strip() for page in doc]
        doc.close()
        return "\n\n--- PAGE BREAK ---\n\n".join(pages)


def discover_pdfs_from_gcs() -> list[dict]:
    """
    Discover all PDFs from GCS and return document dicts (without text).
    Replaces the old local folder glob.
    """
    docs = []
    gcs_map = list_all_pdfs()   # {industry: [gcs_uri, ...]}

    for industry, uris in gcs_map.items():
        doc_type = INDUSTRY_DOC_TYPE.get(industry, "use_case")
        for gcs_uri in sorted(uris):
            filename = gcs_uri.rsplit("/", 1)[-1]
            doc_id = _extract_doc_id(filename)
            docs.append({
                "doc_id":      doc_id,
                "filename":    filename,
                "industry":    industry,
                "doc_type":    doc_type,
                "source_path": gcs_uri,    # GCS URI stored in DB + Qdrant payload
                "full_text":   None,
            })
    return docs


def load_pdf(doc: dict) -> dict:
    """
    Download a PDF from GCS to a temp file, extract text, clean up.
    Updates doc["full_text"] in-place and returns the doc.
    """
    gcs_uri = doc["source_path"]
    filename = doc["filename"]

    with tempfile.TemporaryDirectory() as tmp_dir:
        local_path = Path(tmp_dir) / filename
        download_to_file(gcs_uri, local_path)
        doc["full_text"] = _extract_text_from_pdf(local_path)
    return doc


def load_all_pdfs(project_root: Path = None, verbose: bool = True) -> list[dict]:
    """
    Discover all PDFs from GCS and load their text.
    `project_root` parameter kept for backward compatibility but ignored.
    """
    docs = discover_pdfs_from_gcs()
    loaded = []
    for i, doc in enumerate(docs, 1):
        if verbose:
            print(f"  [{i:02d}/{len(docs)}] Loading {doc['filename']} from GCS ...")
        load_pdf(doc)
        loaded.append(doc)
    return loaded
