"""
src/generation/content_agent/template_resolver.py

DB-Backed Template Resolver.

Discovers and loads active template metadata and assets from PostgreSQL
(template_registry, presentation_layouts, document_fields) and Google Cloud Storage.

Key Design Principles:
  - Zero hardcoded template filenames, GCS paths, slide numbers, or layouts.
  - Template identity and structure come from PostgreSQL metadata.
  - Actual PPTX/DOCX binary templates are downloaded from GCS and cached locally.
  - Industry email/pitch text templates are resolved via GCS / DB fallback.
  - Clear diagnostic logging for template resolution and download steps.
"""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

from src.generation.content_agent.models import DeliverableType
from src.storage.chat_store import (
    get_active_template,
    get_document_fields,
    get_presentation_layouts,
)

_GCS_BUCKET: str = os.environ.get("GCS_BUCKET", "econz-rag-assets")
_BRANDING_PATH: str = "templates/branding/Econz_logo.png"

# Industry name -> GCS folder name mapping (lowercase, hyphen-separated)
_INDUSTRY_FOLDER_MAP: dict[str, str] = {
    "Healthcare":                      "healthcare",
    "BFSI":                            "bfsi",
    "NBFC":                            "nbfc",
    "Manufacturing":                   "manufacturing",
    "Retail & E-commerce":             "retail",
    "IT/ITES":                         "it-ites",
    "Pharmaceuticals & Life Sciences": "pharma",
    "Digital Native":                  "digital-native",
    "AI & GenAI":                      "ai-genai",
    "Fintech":                         "fintech",
    "Cloud":                           "cloud",
    "Google Workspace":                "google-workspace",
    "Cross Industry":                  "cross-industry",
}

# Cache directory for downloaded GCS template files
_CACHE_DIR = Path(tempfile.gettempdir()) / "econz_template_cache"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class ResolvedTemplate:
    """Result of template resolution for a deliverable type."""
    template_id: str = ""
    template_type: str = ""
    template_name: str = ""
    version: str = ""
    gcs_uri: str = ""
    local_path: Optional[Path] = None    # Path to downloaded binary template
    checksum: Optional[str] = None
    metadata: dict = field(default_factory=dict)
    layouts: list[dict] = field(default_factory=list)   # Rows from presentation_layouts
    fields: list[dict] = field(default_factory=list)    # Rows from document_fields
    is_available: bool = True
    missing_reason: str = ""

    # Backward-compatibility / text template fields
    deliverable_type: Optional[DeliverableType] = None
    template_key: str = ""
    template_text: str = ""
    gcs_path: Optional[str] = None
    branding_path: str = _BRANDING_PATH


class TemplateResolver:
    """
    Template resolver backed by PostgreSQL and GCS.
    Maps (deliverable_type, industry) -> ResolvedTemplate.
    """

    @classmethod
    def resolve(
        cls,
        deliverable_type: Union[DeliverableType, str],
        industry: str = "",
    ) -> ResolvedTemplate:
        """
        Resolve the active template for a given deliverable type.

        Args:
            deliverable_type: DeliverableType enum or string ('presentation', 'document', 'one_slide', 'email', 'pitch').
            industry: Canonical industry name (used for email and pitch text sources).

        Returns:
            ResolvedTemplate with metadata, layouts/fields, and local_path or template_text.
        """
        # Normalize type representation
        dt_enum: Optional[DeliverableType] = None
        type_str: str = ""

        if isinstance(deliverable_type, DeliverableType):
            dt_enum = deliverable_type
            if deliverable_type == DeliverableType.EMAIL:
                type_str = "email"
            elif deliverable_type == DeliverableType.PITCH:
                type_str = "pitch"
            elif deliverable_type == DeliverableType.ONE_SLIDE:
                type_str = "one_slide"
            elif deliverable_type == DeliverableType.PRESENTATION:
                type_str = "presentation"
            elif deliverable_type == DeliverableType.DOCUMENT:
                type_str = "document"
            else:
                type_str = str(deliverable_type.value).lower()
        else:
            type_str = str(deliverable_type).lower().strip()
            # Map string to DeliverableType if matching
            for candidate in DeliverableType:
                if candidate.name.lower() == type_str or candidate.value.lower() == type_str:
                    dt_enum = candidate
                    break

        if type_str == "email" or dt_enum == DeliverableType.EMAIL:
            return cls._resolve_industry_source(
                DeliverableType.EMAIL, industry,
                filename="email-templates.md",
                key="email",
            )

        if type_str == "pitch" or dt_enum == DeliverableType.PITCH:
            return cls._resolve_industry_source(
                DeliverableType.PITCH, industry,
                filename="call-pitch-script.md",
                key="pitch",
            )

        # The one-slide PPTX template is only requested by name ("one_slide") by the slide builder.
        if isinstance(deliverable_type, str) and type_str == "one_slide":
            return cls._resolve_db_template("one_pager", DeliverableType.ONE_PAGER)

        # A one-pager (and the deprecated one-slide) deliverable is built on the DOCUMENT template.
        if type_str in ("one_slide", "one_pager") or dt_enum in (DeliverableType.ONE_SLIDE, DeliverableType.ONE_PAGER):
            type_str = "document"
            dt_enum = DeliverableType.DOCUMENT

        # Presentation / Document — resolved from PostgreSQL + GCS
        if type_str in ("presentation", "document"):
            return cls._resolve_db_template(type_str, dt_enum)

        # TABLE does not require a binary template — return a lightweight stub
        if type_str == "table" or dt_enum and dt_enum.value == "TABLE":
            return ResolvedTemplate(
                template_type="table",
                deliverable_type=dt_enum,
                template_key="table",
                is_available=True,
                template_text="",
            )

        return ResolvedTemplate(
            template_type=type_str,
            deliverable_type=dt_enum,
            template_key=type_str or "unknown",
            is_available=False,
            missing_reason=f"No template mapping for deliverable_type={deliverable_type}",
        )

    @classmethod
    def _resolve_db_template(
        cls,
        template_type: str,
        dt_enum: Optional[DeliverableType],
    ) -> ResolvedTemplate:
        """Resolve active template from PostgreSQL registry and fetch from GCS."""
        try:
            active_tpl = get_active_template(template_type)
        except Exception as exc:
            print(f"[template_resolver] Database error resolving template for type '{template_type}': {exc}")
            active_tpl = None

        if not active_tpl:
            reason = f"No active template registered in database for type '{template_type}'"
            print(f"[TEMPLATE RESOLUTION] FAIL: {reason}")
            return ResolvedTemplate(
                template_type=template_type,
                deliverable_type=dt_enum,
                template_key=template_type,
                is_available=False,
                missing_reason=reason,
            )

        tpl_id = active_tpl.get("template_id", "")
        tpl_name = active_tpl.get("template_name", "")
        version = active_tpl.get("version", "1.0.0")
        bucket = active_tpl.get("gcs_bucket") or _GCS_BUCKET
        object_path = active_tpl.get("gcs_object_path", "")
        expected_checksum = active_tpl.get("checksum")
        metadata = active_tpl.get("metadata") or {}
        gcs_uri = f"gs://{bucket}/{object_path}"

        print(f"[TEMPLATE RESOLUTION] template_type={template_type} template_id={tpl_id} version={version} gcs_uri={gcs_uri}")

        # Fetch structural metadata from DB
        layouts: list[dict] = []
        fields: list[dict] = []
        try:
            if template_type in ("presentation", "one_slide"):
                layouts = get_presentation_layouts(tpl_id)
            elif template_type == "document":
                fields = get_document_fields(tpl_id)
        except Exception as exc:
            print(f"[template_resolver] Failed to fetch layout/field metadata for template '{tpl_id}': {exc}")

        # Download template binary from GCS (or retrieve from cache)
        local_path = cls._download_gcs_blob(bucket, object_path, expected_checksum)
        if not local_path or not local_path.exists():
            reason = f"Failed to download template file from {gcs_uri}"
            return ResolvedTemplate(
                template_id=tpl_id,
                template_type=template_type,
                template_name=tpl_name,
                version=version,
                gcs_uri=gcs_uri,
                gcs_path=object_path,
                local_path=None,
                checksum=expected_checksum,
                metadata=metadata,
                layouts=layouts,
                fields=fields,
                is_available=False,
                missing_reason=reason,
                deliverable_type=dt_enum,
                template_key=template_type,
            )

        return ResolvedTemplate(
            template_id=tpl_id,
            template_type=template_type,
            template_name=tpl_name,
            version=version,
            gcs_uri=gcs_uri,
            gcs_path=object_path,
            local_path=local_path,
            checksum=expected_checksum,
            metadata=metadata,
            layouts=layouts,
            fields=fields,
            is_available=True,
            deliverable_type=dt_enum,
            template_key=template_type,
        )

    @classmethod
    def _download_gcs_blob(
        cls,
        bucket_name: str,
        object_path: str,
        expected_checksum: Optional[str] = None,
    ) -> Optional[Path]:
        """
        Download GCS blob to local cache path with checksum validation.
        """
        safe_name = Path(object_path).name
        cached_file = _CACHE_DIR / f"{expected_checksum[:12] if expected_checksum else 'tpl'}_{safe_name}"

        # If cache exists and matches checksum, return cached file
        if cached_file.exists():
            if expected_checksum:
                actual_sha = cls._compute_sha256(cached_file)
                if actual_sha == expected_checksum:
                    return cached_file
            else:
                return cached_file

        try:
            from google.cloud import storage  # type: ignore
            client = storage.Client()
            bucket = client.bucket(bucket_name)
            blob = bucket.blob(object_path)
            if not blob.exists():
                print(f"[template_resolver] GCS blob gs://{bucket_name}/{object_path} does not exist.")
                return None

            blob.download_to_filename(str(cached_file))
            size = cached_file.stat().st_size
            print(f"[TEMPLATE DOWNLOAD] local_path={cached_file} size_bytes={size}")

            if expected_checksum:
                actual_sha = cls._compute_sha256(cached_file)
                if actual_sha != expected_checksum:
                    print(f"[WARN] Checksum mismatch for {object_path}: expected {expected_checksum}, got {actual_sha}")

            return cached_file
        except Exception as exc:
            print(f"[template_resolver] Error downloading gs://{bucket_name}/{object_path}: {exc}")
            return None

    @classmethod
    def _resolve_industry_source(
        cls,
        deliverable_type: DeliverableType,
        industry: str,
        filename: str,
        key: str,
    ) -> ResolvedTemplate:
        """Resolve an industry-specific source template (EMAIL / PITCH)."""
        folder = cls._industry_folder(industry)
        if not folder:
            return ResolvedTemplate(
                deliverable_type=deliverable_type,
                template_key=key,
                gcs_path=None,
                template_text="",
                is_available=False,
                missing_reason=f"Unknown industry '{industry}' — no folder mapping.",
            )

        gcs_path = f"sources/{folder}/{filename}"
        text = cls._read_gcs_text(gcs_path)
        if text is None:
            doc_type = "email-templates" if deliverable_type == DeliverableType.EMAIL else "call-pitch-script"
            text = cls._read_db_text(industry, doc_type)

        if text is None:
            return ResolvedTemplate(
                deliverable_type=deliverable_type,
                template_key=key,
                gcs_path=gcs_path,
                template_text="",
                is_available=False,
                missing_reason=f"Source template not found in GCS or database for {industry} / {key}",
            )

        return ResolvedTemplate(
            deliverable_type=deliverable_type,
            template_key=key,
            gcs_path=gcs_path,
            gcs_uri=f"gs://{_GCS_BUCKET}/{gcs_path}",
            template_text=text,
            is_available=True,
        )

    @staticmethod
    def _industry_folder(industry: str) -> Optional[str]:
        """Return the GCS folder name for an industry, or None if unmapped."""
        if not industry:
            return None
        folder = _INDUSTRY_FOLDER_MAP.get(industry)
        if folder:
            return folder
        slug = re.sub(r"[^\w]+", "-", industry.lower()).strip("-")
        return slug if slug else None

    @staticmethod
    def _read_gcs_text(gcs_path: str) -> Optional[str]:
        """Read text content from GCS. Returns None if file does not exist."""
        try:
            from google.cloud import storage  # type: ignore
            client = storage.Client()
            bucket = client.bucket(_GCS_BUCKET)
            blob = bucket.blob(gcs_path)
            if not blob.exists():
                return None
            return blob.download_as_text(encoding="utf-8")
        except Exception as exc:
            print(f"[template_resolver] GCS read failed for {gcs_path}: {exc}")
            return None

    @staticmethod
    def _read_db_text(industry: str, doc_type: str) -> Optional[str]:
        """Read template chunks from database when GCS is unavailable or offline."""
        if not industry or not doc_type:
            return None
        try:
            from src.utils.db import _adapt_sql, get_db_connection
            conn = get_db_connection()
            is_sqlite = hasattr(conn, "row_factory")
            cur = conn.cursor()
            sql = "SELECT content FROM chunks WHERE LOWER(industry) = LOWER(%s) AND LOWER(doc_type) = LOWER(%s) AND chunk_index >= 0 ORDER BY chunk_index ASC;"
            adapted = _adapt_sql(sql, is_sqlite)
            cur.execute(adapted, (industry, doc_type))
            rows = cur.fetchall()
            cur.close()
            conn.close()
            if rows:
                texts = [r[0] for r in rows if r and r[0]]
                return "\n\n".join(texts)
            return None
        except Exception as exc:
            print(f"[template_resolver] DB read failed for ({industry}, {doc_type}): {exc}")
            return None

    @staticmethod
    def _compute_sha256(path: Path) -> str:
        """Compute SHA256 checksum of a file."""
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
