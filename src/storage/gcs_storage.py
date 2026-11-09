"""
src/storage/gcs_storage.py

Google Cloud Storage client for the Econz RAG Engine.

Responsibilities:
  - Upload source PDFs to gs://econz-rag-assets/sources/<industry>/<filename>
  - Upload generated .pptx files to gs://econz-rag-assets/outputs/pptx/<filename>
  - Download PDF bytes (for ingestion pipeline)
  - Generate short-lived signed URLs for /api/view-source and /api/download
  - List objects under a prefix (for discovering PDFs at ingestion time)

Configuration (env vars):
  GCS_BUCKET            Bucket name  (default: econz-rag-assets)
  GOOGLE_CLOUD_PROJECT  Project ID   (default: testing-vaishnavi)

The client uses Application Default Credentials (ADC) — on Cloud Run this is
the attached service account; locally run `gcloud auth application-default login`.
"""

import os
import hashlib
import datetime
from pathlib import Path
from typing import Iterator

from google.cloud import storage
from google.cloud.storage import Blob

# ── Config ────────────────────────────────────────────────────────────────────

GCS_BUCKET   = os.environ.get("GCS_BUCKET", "econz-rag-assets")
GCP_PROJECT  = os.environ.get("GOOGLE_CLOUD_PROJECT", "testing-vaishnavi")

# Prefix layout inside the bucket
SOURCES_PREFIX = "sources"   # sources/<industry>/<filename>
OUTPUTS_PPTX   = "outputs/pptx"
OUTPUTS_DOCX   = "outputs/docx"
OUTPUTS_EML    = "outputs/eml"

# Industry tag → GCS prefix mapping (mirrors BATCH_FOLDERS in pdf_loader.py)
INDUSTRY_PREFIX = {
    "fintech":           f"{SOURCES_PREFIX}/fintech",
    "cloud":             f"{SOURCES_PREFIX}/cloud",
    "ai_genai":          f"{SOURCES_PREFIX}/ai_genai",
    "google_workspace":  f"{SOURCES_PREFIX}/google_workspace",
    "cross_industry":    f"{SOURCES_PREFIX}/cross_industry",
}

_client: storage.Client | None = None


def _get_client() -> storage.Client:
    global _client
    if _client is None:
        _client = storage.Client(project=GCP_PROJECT)
    return _client


def _get_bucket() -> storage.Bucket:
    return _get_client().bucket(GCS_BUCKET)


# ── SHA-256 helper ────────────────────────────────────────────────────────────

def _sha256_of_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ── Upload ────────────────────────────────────────────────────────────────────

def upload_pdf(local_path: Path, industry: str) -> str:
    """
    Upload a PDF to gs://<bucket>/sources/<industry>/<filename>.
    Skips upload if the SHA-256 already matches the stored object metadata.

    Returns the GCS URI: gs://econz-rag-assets/sources/fintech/FIN-001_...pdf
    """
    prefix = INDUSTRY_PREFIX.get(industry, f"{SOURCES_PREFIX}/{industry}")
    object_name = f"{prefix}/{local_path.name}"
    blob: Blob = _get_bucket().blob(object_name)

    local_sha = _sha256_of_file(local_path)

    # Skip if already uploaded with the same hash
    if blob.exists():
        blob.reload()
        stored_sha = (blob.metadata or {}).get("sha256", "")
        if stored_sha == local_sha:
            print(f"  [GCS] Skipping (unchanged): {object_name}")
            return f"gs://{GCS_BUCKET}/{object_name}"

    blob.metadata = {"sha256": local_sha}
    blob.upload_from_filename(str(local_path), content_type="application/pdf")
    print(f"  [GCS] Uploaded: {object_name}")
    return f"gs://{GCS_BUCKET}/{object_name}"


def upload_pptx(local_path: Path) -> str:
    """
    Upload a generated .pptx to gs://<bucket>/outputs/pptx/<filename>.
    Returns GCS URI.
    """
    object_name = f"{OUTPUTS_PPTX}/{local_path.name}"
    blob: Blob = _get_bucket().blob(object_name)
    blob.upload_from_filename(
        str(local_path),
        content_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
    )
    print(f"  [GCS] Uploaded pptx: {object_name}")
    return f"gs://{GCS_BUCKET}/{object_name}"


def upload_docx(local_path: Path) -> str:
    """
    Upload a generated .docx to gs://<bucket>/outputs/docx/<filename>.
    Returns GCS URI.
    """
    object_name = f"{OUTPUTS_DOCX}/{local_path.name}"
    blob: Blob = _get_bucket().blob(object_name)
    blob.upload_from_filename(
        str(local_path),
        content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    print(f"  [GCS] Uploaded docx: {object_name}")
    return f"gs://{GCS_BUCKET}/{object_name}"


def upload_bytes(data: bytes, object_name: str, content_type: str = "application/octet-stream") -> str:
    """
    Upload raw bytes to a specific GCS object path.
    Returns GCS URI.
    """
    blob: Blob = _get_bucket().blob(object_name)
    blob.upload_from_string(data, content_type=content_type)
    return f"gs://{GCS_BUCKET}/{object_name}"


# ── Download ──────────────────────────────────────────────────────────────────

def download_pdf_bytes(gcs_uri: str) -> bytes:
    """
    Download a PDF from GCS and return its bytes.
    Accepts either a full GCS URI (gs://bucket/path) or just the object path.
    """
    object_name = _uri_to_object_name(gcs_uri)
    blob: Blob = _get_bucket().blob(object_name)
    return blob.download_as_bytes()


def download_to_file(gcs_uri: str, local_path: Path) -> Path:
    """Download a GCS object to a local file. Returns the local path."""
    object_name = _uri_to_object_name(gcs_uri)
    blob: Blob = _get_bucket().blob(object_name)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    blob.download_to_filename(str(local_path))
    return local_path


def read_text(gcs_uri: str, encoding: str = "utf-8") -> str:
    """Download a GCS object and return its text content."""
    return download_pdf_bytes(gcs_uri).decode(encoding)


# ── Signed URLs ───────────────────────────────────────────────────────────────

def generate_signed_url(gcs_uri: str, expiration_minutes: int = 15) -> str:
    """
    Generate a short-lived signed URL for a GCS object.
    Default expiry: 15 minutes (suitable for /api/view-source PDF viewing).
    In Cloud Run / Service Account environment, generates a cryptographically signed V4 URL.
    In local user ADC environment, falls back to direct storage link.
    """
    object_name = _uri_to_object_name(gcs_uri)
    blob: Blob = _get_bucket().blob(object_name)
    try:
        url = blob.generate_signed_url(
            expiration=datetime.timedelta(minutes=expiration_minutes),
            method="GET",
            version="v4",
        )
        return url
    except Exception as e:
        # Fallback when running with user credentials locally
        return f"https://storage.cloud.google.com/{GCS_BUCKET}/{object_name}"


def generate_download_signed_url(gcs_uri: str, filename: str, expiration_minutes: int = 15) -> str:
    """
    Generate a signed URL that forces the browser to download the file
    with the given filename (Content-Disposition: attachment).
    """
    object_name = _uri_to_object_name(gcs_uri)
    blob: Blob = _get_bucket().blob(object_name)
    try:
        url = blob.generate_signed_url(
            expiration=datetime.timedelta(minutes=expiration_minutes),
            method="GET",
            version="v4",
            response_disposition=f'attachment; filename="{filename}"',
        )
        return url
    except Exception as e:
        return f"https://storage.cloud.google.com/{GCS_BUCKET}/{object_name}"


# ── Listing ───────────────────────────────────────────────────────────────────

# ── Listing & Discovery ───────────────────────────────────────────────────────

def list_all_sources() -> dict[str, list[str]]:
    """
    Dynamically returns a dict mapping industry_folder → [gcs_uri, ...]
    for all source documents (.md, .pdf) found under sources/ in GCS.
    """
    result: dict[str, list[str]] = {}
    try:
        blobs = _get_client().list_blobs(GCS_BUCKET, prefix=f"{SOURCES_PREFIX}/")
        for blob in blobs:
            parts = blob.name.split("/")
            if len(parts) >= 3 and parts[0] == SOURCES_PREFIX:
                industry = parts[1]
                uri = f"gs://{GCS_BUCKET}/{blob.name}"
                result.setdefault(industry, []).append(uri)
    except Exception as e:
        print(f"[gcs_storage] Error listing GCS sources: {e}")
    return result


def list_all_pdfs() -> dict[str, list[str]]:
    """Backward-compatible alias for list_all_sources."""
    return list_all_sources()


def find_source_uri(filename: str) -> str | None:
    """
    Search all subdirectories under sources/ in GCS for a file by name.
    Returns the gs:// URI if found, or None.
    """
    safe_name = Path(filename).name.lower()
    try:
        blobs = _get_client().list_blobs(GCS_BUCKET, prefix=f"{SOURCES_PREFIX}/")
        for blob in blobs:
            if Path(blob.name).name.lower() == safe_name:
                return f"gs://{GCS_BUCKET}/{blob.name}"
    except Exception as e:
        print(f"[gcs_storage] Error searching GCS for {filename}: {e}")
    return None



def object_exists(gcs_uri: str) -> bool:
    """Check if a GCS object exists."""
    object_name = _uri_to_object_name(gcs_uri)
    return _get_bucket().blob(object_name).exists()


# ── Internal ──────────────────────────────────────────────────────────────────

def _uri_to_object_name(gcs_uri: str) -> str:
    """Convert gs://bucket/path/to/object → path/to/object."""
    if gcs_uri.startswith("gs://"):
        # Strip gs://<bucket>/
        parts = gcs_uri[5:].split("/", 1)
        return parts[1] if len(parts) > 1 else ""
    return gcs_uri
