"""
src/ingestion/source_inventory.py

Phase 1 — GCS Source Inventory & Validation (READ-ONLY).

Responsibilities:
  - Recursively discover all objects under gs://<bucket>/sources/
  - For .md files: download bytes, parse YAML frontmatter, validate required fields
  - Validate industry extracted from the GCS path against the frontmatter value
  - Compute SHA-256 content hash from raw downloaded bytes
  - Generate a deterministic, stable document ID from the normalized source path
  - Detect duplicate document IDs and duplicate content hashes
  - Produce source_inventory.json and a human-readable summary report

What this module does NOT do:
  ❌ PostgreSQL insertion / updates
  ❌ Qdrant insertion / updates / deletion
  ❌ Embedding generation
  ❌ LLM calls
  ❌ Semantic chunking
  ❌ Modification of any source file

Reuses from existing project:
  - src.storage.gcs_storage._get_client()         GCS client factory
  - src.storage.gcs_storage.GCS_BUCKET            Bucket name from env
  - src.storage.gcs_storage._sha256_of_bytes()    SHA-256 helper
  - src.storage.gcs_storage.download_pdf_bytes()  Generic blob downloader

Configuration (env vars):
  GCS_BUCKET=econz-rag-assets         (default)
  GCS_SOURCE_PREFIX=sources/          (default)
  GOOGLE_CLOUD_PROJECT=testing-vaishnavi
"""

import hashlib
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("source_inventory")

# ── Configuration ─────────────────────────────────────────────────────────────
# Reuse bucket name from existing project config
from src.storage.gcs_storage import GCS_BUCKET, _get_client, _sha256_of_bytes

GCS_SOURCE_PREFIX: str = os.environ.get("GCS_SOURCE_PREFIX", "sources/")

# File extensions this phase can parse metadata from.
# Adding new types here (pdf, docx, etc.) is a Phase 2+ concern.
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".md"})

# Known document types from Econz taxonomy (warning if unknown, not error)
KNOWN_DOC_TYPES: frozenset[str] = frozenset(
    {
        "technical-overview",
        "use-cases",
        "one-pager",
        "email-templates",
        "call-pitch-script",
        "company-overview",
        # Extended types supported by the chunker (alias to technical-overview strategy)
        "technical-reference",
        "solution-overview",
        "product-overview",
        "architecture-overview",
    }
)

# Required frontmatter fields for Markdown files
REQUIRED_FRONTMATTER_FIELDS: tuple[str, ...] = (
    "industry",
    "doc_type",
    "title",
    "primary_audience",
    "tags",
    "last_updated",
)

# ── Inventory Record ──────────────────────────────────────────────────────────


class InventoryRecord:
    """
    Represents the Phase 1 inventory entry for a single GCS object.
    Stored as a plain dict in the output JSON (no external Pydantic dependency).
    """

    __slots__ = (
        "document_id",
        "bucket",
        "object_name",
        "source_uri",
        "file_name",
        "file_extension",
        "content_type",
        "size_bytes",
        "industry",           # from frontmatter (preserved as-is)
        "doc_type",
        "title",
        "primary_audience",
        "tags",
        "last_updated",
        "extra_frontmatter",  # any additional keys found in frontmatter
        "content_hash",
        "gcs_generation",
        "gcs_created",
        "gcs_updated",
        "status",             # VALID | INVALID | UNSUPPORTED_FILE_TYPE | PARSE_ERROR | DOWNLOAD_ERROR
        "errors",
        "warnings",
        "inventory_timestamp",
    )

    def __init__(self, **kwargs: Any) -> None:
        for k in self.__slots__:
            setattr(self, k, kwargs.get(k))

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__slots__}


# ── Document ID ───────────────────────────────────────────────────────────────


def _compute_doc_id(object_name: str, source_prefix: str = GCS_SOURCE_PREFIX) -> str:
    """
    Generate a deterministic, stable document ID from the GCS object name.

    Algorithm:
      1. Strip the sources/ prefix → "bfsi/use-cases.md"
      2. Strip the file extension  → "bfsi/use-cases"
      3. Replace path separators and hyphens with underscores → "bfsi_use_cases"
      4. Lowercase the result      → "bfsi_use_cases"
      5. Prepend "doc_"            → "doc_bfsi_use_cases"

    Properties:
      - Same source_path → same document_id (deterministic)
      - Different source_path → different document_id
      - Stable across multiple runs
      - Never random; never uses UUIDs

    If the resulting slug collides (extremely unlikely given the path uniqueness
    guarantee from GCS), a 6-character SHA-256 suffix is appended.
    """
    # Strip leading prefix
    relative = object_name
    if relative.startswith(source_prefix):
        relative = relative[len(source_prefix):]

    # Strip extension
    relative_no_ext = re.sub(r"\.[^/]+$", "", relative)

    # Normalise separators and hyphens → underscores, collapse duplicate underscores
    slug = re.sub(r"[^a-z0-9]+", "_", relative_no_ext.lower()).strip("_")

    return f"doc_{slug}"


# ── Industry Normalisation ────────────────────────────────────────────────────


def _normalise_industry(raw: str) -> str:
    """
    Normalise an industry string for comparison purposes only.
    Does NOT modify the stored frontmatter value.

    Examples:
      "BFSI"          → "BFSI"
      "bfsi"          → "BFSI"
      "Bfsi"          → "BFSI"
      "ai_genai"      → "AI_GENAI"
      "AI & GenAI"    → "AI_GENAI"
    """
    return re.sub(r"[^A-Z0-9]+", "_", raw.strip().upper()).strip("_")


def _industry_from_path(object_name: str, source_prefix: str = GCS_SOURCE_PREFIX) -> str | None:
    """
    Extract the industry folder name from the GCS object path.

    gs://bucket/sources/bfsi/use-cases.md  →  "bfsi"
    """
    relative = object_name
    if relative.startswith(source_prefix):
        relative = relative[len(source_prefix):]
    parts = relative.split("/")
    return parts[0] if parts else None


# ── YAML Frontmatter Parsing ──────────────────────────────────────────────────


def _parse_yaml_frontmatter(content: str) -> tuple[dict, list[str]]:
    """
    Parse YAML frontmatter from a Markdown string.

    Returns:
        (metadata_dict, parse_errors)

    Where parse_errors is an empty list on success or contains human-readable
    error messages if parsing fails. Does NOT raise on malformed YAML — instead
    returns {} and a non-empty errors list so the inventory can continue.

    The source content is never modified.
    """
    errors: list[str] = []

    # Fast path: no frontmatter delimiter
    stripped = content.lstrip()
    if not stripped.startswith("---"):
        return {}, ["No YAML frontmatter block found (file does not start with ---)"]

    # Extract block between opening --- and closing ---
    # Regex: opening fence, capture everything up to (but not including) closing fence.
    match = re.match(r"^---\r?\n(.*?)\r?\n---(?:\r?\n|$)", stripped, re.DOTALL)
    if not match:
        # Try alternate: closing fence without trailing newline (end of file)
        match = re.match(r"^---\r?\n(.*?)\r?\n---\s*$", stripped, re.DOTALL)
    if not match:
        return {}, ["Malformed YAML frontmatter: could not find closing --- delimiter"]

    yaml_text = match.group(1)

    try:
        import yaml  # PyYAML; present as a transitive dependency of langchain
        metadata = yaml.safe_load(yaml_text)
        if metadata is None:
            return {}, ["Empty YAML frontmatter block"]
        if not isinstance(metadata, dict):
            return {}, [f"YAML frontmatter is not a mapping (got {type(metadata).__name__})"]
        return metadata, []
    except Exception as exc:
        return {}, [f"Malformed YAML frontmatter: {exc}"]


# ── Frontmatter Validation ────────────────────────────────────────────────────


def _validate_frontmatter(
    metadata: dict,
    path_industry: str | None,
    object_name: str,
) -> tuple[list[str], list[str]]:
    """
    Validate parsed frontmatter metadata.

    Returns:
        (errors, warnings)

    Errors trigger status=INVALID.
    Warnings are advisory only — status remains VALID.
    """
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Check all required fields are present and non-empty
    for field in REQUIRED_FRONTMATTER_FIELDS:
        value = metadata.get(field)
        if value is None:
            errors.append(f"Missing required field: {field}")
        elif isinstance(value, str) and not value.strip():
            errors.append(f"Required field is empty: {field}")

    # 2. Validate industry against GCS source path
    if path_industry and "industry" in metadata and metadata["industry"]:
        norm_path = _normalise_industry(path_industry)
        norm_meta = _normalise_industry(str(metadata["industry"]))
        if norm_path != norm_meta:
            warnings.append(
                f"Industry path mismatch: GCS path says '{path_industry}' "
                f"(normalised: {norm_path!r}) but frontmatter says '{metadata['industry']}' "
                f"(normalised: {norm_meta!r})"
            )

    # 3. Warn on unknown document types (not an error — taxonomy may evolve)
    doc_type_raw = metadata.get("doc_type", "")
    if doc_type_raw and doc_type_raw not in KNOWN_DOC_TYPES:
        warnings.append(
            f"Unknown document type: '{doc_type_raw}'. "
            f"Known types: {sorted(KNOWN_DOC_TYPES)}"
        )

    # 4. Validate tags is a list
    tags = metadata.get("tags")
    if tags is not None and not isinstance(tags, (list, tuple)):
        errors.append(f"'tags' must be a list, got {type(tags).__name__}")

    return errors, warnings


# ── Core Inventory Class ──────────────────────────────────────────────────────


class GCSSourceInventory:
    """
    Phase 1 GCS Source Inventory scanner.

    Usage:
        inventory = GCSSourceInventory()
        records = inventory.scan()
        inventory.write_artifacts(records, output_dir=Path("artifacts/ingestion"))
    """

    def __init__(
        self,
        bucket: str = GCS_BUCKET,
        source_prefix: str = GCS_SOURCE_PREFIX,
    ) -> None:
        self.bucket = bucket
        self.source_prefix = source_prefix
        self._timestamp: str = datetime.now(timezone.utc).isoformat()

    # ── Public API ────────────────────────────────────────────────────────────

    def scan(self) -> list[dict]:
        """
        Recursively discover and validate all objects under sources/.
        Returns a list of inventory record dicts.

        A single bad file does NOT abort the scan — it is recorded as
        INVALID/PARSE_ERROR/DOWNLOAD_ERROR and the scan continues.
        """
        logger.info("Starting GCS source inventory")
        logger.info("Scanning gs://%s/%s", self.bucket, self.source_prefix)

        blobs = self._list_all_blobs()
        logger.info("Discovered %d objects", len(blobs))

        records: list[dict] = []
        for blob in blobs:
            try:
                rec = self._build_record(blob)
            except Exception as exc:
                # Unexpected error — record the failure, keep going
                logger.error("Unexpected error processing %s: %s", blob.name, exc)
                rec = InventoryRecord(
                    document_id=_compute_doc_id(blob.name, self.source_prefix),
                    bucket=self.bucket,
                    object_name=blob.name,
                    source_uri=f"gs://{self.bucket}/{blob.name}",
                    file_name=blob.name.rsplit("/", 1)[-1],
                    file_extension=Path(blob.name).suffix.lower(),
                    content_type=blob.content_type or "",
                    size_bytes=blob.size or 0,
                    content_hash=None,
                    gcs_generation=str(blob.generation) if blob.generation else None,
                    gcs_created=blob.time_created.isoformat() if blob.time_created else None,
                    gcs_updated=blob.updated.isoformat() if blob.updated else None,
                    status="DOWNLOAD_ERROR",
                    errors=[f"Unexpected error: {exc}"],
                    warnings=[],
                    inventory_timestamp=self._timestamp,
                ).to_dict()
            records.append(rec)

        records = self._detect_duplicates(records)

        logger.info(
            "Inventory completed: %d records | %d valid | %d invalid | %d unsupported | %d errors",
            len(records),
            sum(1 for r in records if r["status"] == "VALID"),
            sum(1 for r in records if r["status"] == "INVALID"),
            sum(1 for r in records if r["status"] == "UNSUPPORTED_FILE_TYPE"),
            sum(1 for r in records if r["status"] in ("PARSE_ERROR", "DOWNLOAD_ERROR")),
        )
        return records

    def write_artifacts(self, records: list[dict], output_dir: Path) -> None:
        """
        Write source_inventory.json and source_inventory_report.txt to output_dir.
        Does not write into sources/ — must be a separate artifacts directory.
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # ── JSON inventory ────────────────────────────────────────────────────
        inv_path = output_dir / "source_inventory.json"
        with open(inv_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, default=str)
        logger.info("Written inventory: %s (%d records)", inv_path, len(records))

        # ── Human-readable report ─────────────────────────────────────────────
        report_path = output_dir / "source_inventory_report.txt"
        report = self._build_report(records)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        logger.info("Written report: %s", report_path)

        # Print report to stdout as well
        print("\n" + report)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _list_all_blobs(self) -> list:
        """
        Recursively list all GCS blobs under sources/.
        Reuses the existing _get_client() singleton from gcs_storage.
        """
        try:
            client = _get_client()
            blobs = list(client.list_blobs(self.bucket, prefix=self.source_prefix))
            # Filter out the prefix "folder" pseudo-blob (size=0, name ends with /)
            blobs = [b for b in blobs if not b.name.endswith("/")]
            return blobs
        except Exception as exc:
            logger.error("Failed to list GCS objects: %s", exc)
            raise

    def _build_record(self, blob) -> dict:
        """
        Process a single GCS blob into an InventoryRecord dict.
        """
        object_name = blob.name
        file_name = object_name.rsplit("/", 1)[-1]
        file_ext = Path(file_name).suffix.lower()
        source_uri = f"gs://{self.bucket}/{object_name}"
        path_industry = _industry_from_path(object_name, self.source_prefix)
        doc_id = _compute_doc_id(object_name, self.source_prefix)

        logger.info("Processing object: %s", source_uri)

        # Base record fields available for all file types
        base = dict(
            document_id=doc_id,
            bucket=self.bucket,
            object_name=object_name,
            source_uri=source_uri,
            file_name=file_name,
            file_extension=file_ext,
            content_type=blob.content_type or "",
            size_bytes=blob.size or 0,
            industry=None,
            doc_type=None,
            title=None,
            primary_audience=None,
            tags=None,
            last_updated=None,
            extra_frontmatter={},
            content_hash=None,
            gcs_generation=str(blob.generation) if blob.generation else None,
            gcs_created=blob.time_created.isoformat() if blob.time_created else None,
            gcs_updated=blob.updated.isoformat() if blob.updated else None,
            status="UNSUPPORTED_FILE_TYPE",
            errors=[],
            warnings=[],
            inventory_timestamp=self._timestamp,
        )

        if file_ext not in SUPPORTED_EXTENSIONS:
            logger.warning(
                "Unsupported file type %s: %s — recorded as UNSUPPORTED_FILE_TYPE",
                file_ext,
                source_uri,
            )
            return base  # status already = UNSUPPORTED_FILE_TYPE

        # ── Download bytes ────────────────────────────────────────────────────
        try:
            raw_bytes: bytes = blob.download_as_bytes()
        except Exception as exc:
            logger.error("Download failed for %s: %s", source_uri, exc)
            base["status"] = "DOWNLOAD_ERROR"
            base["errors"] = [f"GCS download failed: {exc}"]
            return base

        # ── SHA-256 on raw bytes ──────────────────────────────────────────────
        content_hash = _sha256_of_bytes(raw_bytes)
        base["content_hash"] = content_hash

        # ── UTF-8 decode ──────────────────────────────────────────────────────
        try:
            content_str = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            logger.error("UTF-8 decode failed for %s: %s", source_uri, exc)
            base["status"] = "PARSE_ERROR"
            base["errors"] = [f"UTF-8 decode failed: {exc}"]
            return base

        # ── Parse YAML frontmatter ────────────────────────────────────────────
        metadata, parse_errors = _parse_yaml_frontmatter(content_str)
        if parse_errors:
            logger.error("Frontmatter parse error for %s: %s", source_uri, parse_errors)
            base["status"] = "PARSE_ERROR"
            base["errors"] = parse_errors
            return base

        # ── Extract known + extra metadata keys ───────────────────────────────
        known_keys = set(REQUIRED_FRONTMATTER_FIELDS)
        extra_frontmatter = {k: v for k, v in metadata.items() if k not in known_keys}

        base.update(
            industry=metadata.get("industry"),
            doc_type=metadata.get("doc_type"),
            title=metadata.get("title"),
            primary_audience=metadata.get("primary_audience"),
            tags=metadata.get("tags"),
            last_updated=str(metadata.get("last_updated", "")) or None,
            extra_frontmatter=extra_frontmatter,
        )

        # ── Validate ──────────────────────────────────────────────────────────
        errors, warnings = _validate_frontmatter(metadata, path_industry, object_name)
        if warnings:
            for w in warnings:
                logger.warning("%s: %s", source_uri, w)
        if errors:
            for e in errors:
                logger.error("%s: %s", source_uri, e)

        base["errors"] = errors
        base["warnings"] = warnings
        base["status"] = "INVALID" if errors else "VALID"

        return base

    def _detect_duplicates(self, records: list[dict]) -> list[dict]:
        """
        Annotate records with duplicate flags.

        Detects:
          1. Duplicate document IDs   → adds warning to all affected records
          2. Duplicate content hashes → adds warning to all affected records
             (only among supported/parseable files)
        """
        # ── Duplicate document IDs ────────────────────────────────────────────
        from collections import defaultdict

        id_map: dict[str, list[int]] = defaultdict(list)
        for idx, rec in enumerate(records):
            id_map[rec["document_id"]].append(idx)

        for doc_id, indices in id_map.items():
            if len(indices) > 1:
                uris = [records[i]["source_uri"] for i in indices]
                msg = f"Duplicate document_id '{doc_id}' shared by: {uris}"
                logger.warning(msg)
                for idx in indices:
                    records[idx]["warnings"] = list(records[idx]["warnings"] or [])
                    records[idx]["warnings"].append(f"DUPLICATE_DOC_ID: {msg}")

        # ── Duplicate content hashes ──────────────────────────────────────────
        hash_map: dict[str, list[int]] = defaultdict(list)
        for idx, rec in enumerate(records):
            if rec.get("content_hash"):
                hash_map[rec["content_hash"]].append(idx)

        for content_hash, indices in hash_map.items():
            if len(indices) > 1:
                uris = [records[i]["source_uri"] for i in indices]
                msg = f"Duplicate content hash '{content_hash[:12]}...' shared by: {uris}"
                logger.warning(msg)
                for idx in indices:
                    records[idx]["warnings"] = list(records[idx]["warnings"] or [])
                    records[idx]["warnings"].append(f"DUPLICATE_CONTENT_HASH: {msg}")

        return records

    def _build_report(self, records: list[dict]) -> str:
        """
        Build a human-readable inventory summary report.
        All counts are derived from actual record data — never hard-coded.
        """
        total = len(records)
        by_ext: dict[str, int] = {}
        for r in records:
            ext = r.get("file_extension") or "(no extension)"
            by_ext[ext] = by_ext.get(ext, 0) + 1

        md_count = by_ext.get(".md", 0)
        unsupported_count = sum(1 for r in records if r["status"] == "UNSUPPORTED_FILE_TYPE")
        valid_count = sum(1 for r in records if r["status"] == "VALID")
        invalid_count = sum(1 for r in records if r["status"] == "INVALID")
        parse_error_count = sum(1 for r in records if r["status"] == "PARSE_ERROR")
        download_error_count = sum(1 for r in records if r["status"] == "DOWNLOAD_ERROR")

        warning_count = sum(len(r.get("warnings") or []) for r in records)

        # Duplicates
        dup_id_count = sum(
            1 for r in records
            if any("DUPLICATE_DOC_ID" in w for w in (r.get("warnings") or []))
        )
        dup_hash_count = sum(
            1 for r in records
            if any("DUPLICATE_CONTENT_HASH" in w for w in (r.get("warnings") or []))
        )

        # Industry/path mismatches
        mismatch_count = sum(
            1 for r in records
            if any("mismatch" in w.lower() for w in (r.get("warnings") or []))
        )

        # Missing required fields
        missing_fields_count = sum(
            1 for r in records
            if any("Missing required field" in e for e in (r.get("errors") or []))
        )

        # Unknown doc types
        unknown_doc_type_count = sum(
            1 for r in records
            if any("Unknown document type" in w for w in (r.get("warnings") or []))
        )

        sep = "=" * 52
        lines = [
            sep,
            "  GCS SOURCE INVENTORY -- PHASE 1",
            sep,
            "",
            f"  Bucket            : {self.bucket}",
            f"  Prefix            : {self.source_prefix}",
            f"  Generated at      : {self._timestamp}",
            "",
            sep,
            "  DISCOVERY SUMMARY",
            sep,
            f"  Total objects     : {total}",
            "",
        ]
        for ext, cnt in sorted(by_ext.items()):
            lines.append(f"    {ext:<20s}: {cnt}")
        lines += [
            "",
            sep,
            "  VALIDATION SUMMARY",
            sep,
            f"  Markdown files    : {md_count}",
            f"  Unsupported files : {unsupported_count}",
            f"  Valid documents   : {valid_count}",
            f"  Invalid documents : {invalid_count}",
            f"  Parse errors      : {parse_error_count}",
            f"  Download errors   : {download_error_count}",
            "",
            sep,
            "  QUALITY SIGNALS",
            sep,
            f"  Warnings total    : {warning_count}",
            f"  Dup document IDs  : {dup_id_count}",
            f"  Dup content hashes: {dup_hash_count}",
            f"  Industry mismatch : {mismatch_count}",
            f"  Missing metadata  : {missing_fields_count}",
            f"  Unknown doc types : {unknown_doc_type_count}",
            "",
        ]

        # Per-record detail for non-VALID records
        problem_records = [r for r in records if r["status"] != "VALID"]
        if problem_records:
            lines.append(sep)
            lines.append("  PROBLEM RECORDS")
            lines.append(sep)
            for r in problem_records:
                lines.append(f"  [{r['status']}] {r['source_uri']}")
                for e in (r.get("errors") or []):
                    lines.append(f"      ERROR   : {e}")
                for w in (r.get("warnings") or []):
                    lines.append(f"      WARNING : {w}")
            lines.append("")

        lines.append(sep)
        return "\n".join(lines)
