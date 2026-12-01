"""
src/ingestion/web_sources.py

The admin's "Attach" button: check a Markdown source document and, if it passes, store it in the bucket under sources/<industry>/.

The check IS the pipeline's own Phase 1 check (the same header parser and validator), so a file this accepts is a file the pipeline
will accept, and a file it rejects is rejected with the pipeline's own reasons. A rejected file is never stored.

A file with NO header, or a header with fields missing, is not rejected outright: the admin says which industry it belongs to and
fills in the missing details, and the backend writes the header block for them. Nothing is guessed silently:
  - the first answer shows the admin SUGGESTED values (title from the first heading, a document type guessed from the file name and
    headings, the audience most files of that type use, today's date) and marks which fields are missing;
  - the admin confirms or edits them, and only those values are written;
  - values already in the file are never changed, only the missing ones are added, and the response lists exactly what was added.

Only Markdown is supported (the pipeline ingests nothing else), and nothing is overwritten unless the admin said "replace".
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, List, Optional

SOURCES_PREFIX = "sources"
MAX_BYTES = 1_000_000
FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ \-]{0,118}$")        # a plain file name: no folders, no leading dot


def sanitize_filename(filename: str) -> str:
    """
    Normalize a plain filename so characters like parentheses, '&', or commas become underscores instead of rejecting the upload.
    Path separators ('/', '\\'), '..' and leading dots are NOT stripped here so callers still reject path-traversal attempts.
    """
    raw = (filename or "").strip()
    if not raw or "/" in raw or "\\" in raw or ".." in raw or raw.startswith("."):
        return ""
    stem, dot, ext = raw.rpartition(".")
    if not dot:
        stem, ext = raw, ""
    clean_stem = re.sub(r"[^A-Za-z0-9._ \-]+", "_", stem)
    clean_stem = re.sub(r"[ _]*_[ _]*", "_", clean_stem).strip(" ._-") or "document"
    clean_ext = re.sub(r"[^A-Za-z0-9]+", "", ext).lower()
    suffix = f".{clean_ext}" if clean_ext else ""
    max_stem = max(1, 119 - len(suffix))
    return f"{clean_stem[:max_stem].rstrip(' ._-') or 'document'}{suffix}"
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]{1,40}$")          # existing folders use '_' (ai_genai) or '-' (digital-native); new ones get '-'
REQUIRED = ("industry", "doc_type", "title", "primary_audience", "tags", "last_updated")

# What the existing files use (read from the library's own headers), used only to pre-fill a suggestion the admin confirms.
DOC_TYPES = ("technical-overview", "use-cases", "one-pager", "email-templates", "call-pitch-script", "company-overview")
DEFAULT_AUDIENCE = {"technical-overview": "Sales", "use-cases": "Sales", "one-pager": "Sales", "email-templates": "ISR",
                    "call-pitch-script": "ISR", "company-overview": "Management"}
_DOC_TYPE_HINTS = (
    (re.compile(r"pitch|call[-_ ]?script|cold|warm[-_ ]call", re.I), "call-pitch-script"),
    (re.compile(r"e-?mail|template", re.I), "email-templates"),
    (re.compile(r"one[-_ ]?pager|one page", re.I), "one-pager"),
    (re.compile(r"technical|architecture|reference", re.I), "technical-overview"),
    (re.compile(r"company|overview|about|lens", re.I), "company-overview"),
    (re.compile(r"use[-_ ]?cases?|case[-_ ]stud", re.I), "use-cases"),
)


class SourceError(ValueError):
    """The file cannot be stored (yet). `errors` are the reasons, each safe to show to the admin. When the only problem is a missing
    or incomplete header, `needs_header` is True, `missing` names the fields, and `suggested` holds values the admin can confirm."""

    def __init__(self, errors: List[str], needs_header: bool = False, missing: Optional[List[str]] = None,
                 suggested: Optional[Dict[str, Any]] = None) -> None:
        super().__init__("; ".join(errors))
        self.errors, self.needs_header = errors, needs_header
        self.missing, self.suggested = missing or [], suggested or {}


# ── Industries ────────────────────────────────────────────────────────────────

def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def resolve_folder(industry: str, known: List[str]) -> str:
    """The bucket folder for what the admin typed or picked. An existing folder wins even when it is spelt differently
    ('Digital Native' -> 'digital-native', 'AI & GenAI' -> 'ai_genai'); a genuinely new industry gets a new hyphenated folder."""
    for folder in known:
        if _key(folder) == _key(industry):
            return folder
    return re.sub(r"[^a-z0-9]+", "-", (industry or "").strip().lower()).strip("-")


def display_label(typed: str) -> str:
    """
    How the admin's own spelling of a NEW industry is written in headers. What they typed is kept ('Human Resource Management (HRM)'); text
    typed all in lower case is Title Cased, and a short word inside brackets is an acronym ('(hrm)' -> '(HRM)').
    """
    text = " ".join((typed or "").split())[:60]
    if text and text == text.lower():
        text = text.title()
    return re.sub(r"\(([A-Za-z]{2,5})\)", lambda m: f"({m.group(1).upper()})", text)


def industry_label(folder: str, labels: Optional[Dict[str, str]] = None, typed: str = "") -> str:
    """The industry value written in headers ('AI & GenAI', 'BFSI'): the one existing files of that folder use; for a NEW industry what the
    admin typed; otherwise the folder name in Title Case."""
    if labels:
        for known, label in labels.items():
            if _key(known) == _key(folder) and label:
                return label
    if typed and display_label(typed) and _key(typed) == _key(folder):
        return display_label(typed)
    return re.sub(r"[-_]+", " ", folder).strip().title()


def label_from_folder_files(storage: Any, folder: str) -> str:
    """The industry value the Markdown files already in this folder use ('' when there are none or none can be read). Used when no ingested
    inventory knows the folder yet, so a second file for an industry is tagged exactly like the first."""
    try:
        for name in storage.list_names(f"{SOURCES_PREFIX}/{folder}/"):
            if not name.lower().endswith(".md"):
                continue
            raw = storage.read(name)
            if not raw:
                continue
            meta, _errors, _body = split_header(raw.decode("utf-8-sig", errors="replace"))
            value = str((meta or {}).get("industry") or "").strip()
            if value:
                return value
    except Exception:
        pass
    return ""


def list_industries(storage: Any) -> List[str]:
    return storage.list_prefixes(f"{SOURCES_PREFIX}/")


def folder_and_label(storage: Any, industry: str):
    """(bucket folder, industry value for headers) for what the admin picked or typed. The one place that decides the tag, so a Markdown file
    and a converted PDF are tagged the same way."""
    known = list_industries(storage)
    labels = baseline_labels(storage)
    folder = resolve_folder(industry, known)
    if folder in known and not any(_key(k) == _key(folder) and v for k, v in labels.items()):
        found = label_from_folder_files(storage, folder)          # no ingested inventory knows this folder yet: copy what its files say
        if found:
            labels = {**labels, folder: found}
    return folder, industry_label(folder, labels, typed=industry)


def baseline_labels(storage: Any) -> Dict[str, str]:
    """folder -> the industry value existing files use, read from the last ingested inventory (empty when there is none yet)."""
    import json
    try:
        raw = storage.read("ingestion/baseline/source_inventory.json")
        records = json.loads(raw.decode("utf-8")) if raw else []
        out: Dict[str, str] = {}
        for r in records:
            parts = (r.get("object_name") or "").split("/")
            if r.get("status") == "VALID" and len(parts) > 2 and r.get("industry"):
                out.setdefault(parts[1], str(r["industry"]))
        return out
    except Exception:
        return {}


# ── Headers ───────────────────────────────────────────────────────────────────

def split_header(text: str):
    """(metadata dict or None, parse errors, body). `None` metadata means the file has no header block at all."""
    from src.ingestion.source_inventory import _parse_yaml_frontmatter
    stripped = text.lstrip()
    if not stripped.startswith("---"):
        return None, [], text
    metadata, errors = _parse_yaml_frontmatter(text)
    body = re.sub(r"^---\r?\n.*?\r?\n---[ \t]*(?:\r?\n|$)", "", stripped, count=1, flags=re.DOTALL)
    return (metadata if not errors else {}), errors, body


def suggest_header(filename: str, body: str, industry_label_text: str, existing: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Values the admin can accept or change. Only for fields the file does not already have. Marked as suggestions in the UI."""
    existing = existing or {}
    heading = re.search(r"^\s*#\s+(.+?)\s*$", body, re.M)
    title = (heading.group(1) if heading else re.sub(r"[-_]+", " ", filename.rsplit(".", 1)[0])).strip()
    probe = f"{filename} {heading.group(1) if heading else ''}"
    doc_type = next((kind for pattern, kind in _DOC_TYPE_HINTS if pattern.search(probe)), "")
    suggestion = {"industry": industry_label_text, "doc_type": doc_type, "title": title,
                  "primary_audience": DEFAULT_AUDIENCE.get(doc_type, "Sales"), "tags": suggest_tags(body, industry_label_text, doc_type),
                  "last_updated": date.today().isoformat()}
    return {k: v for k, v in suggestion.items() if existing.get(k) in (None, "", [])}


_TAG_STOP = frozenset("""the and for with from that this these those your our their into onto over under about use case cases overview summary
introduction conclusion section part how what why when where which who econz solution solutions""".split())


def suggest_tags(body: str, industry_label_text: str = "", doc_type: str = "", limit: int = 6) -> List[str]:
    """Tags the admin can accept: the industry, the document type, and the words that recur in the section headings. Never invented from nothing:
    each one is a word in the file or the choice the admin made."""
    tags: List[str] = []
    for candidate in (industry_label_text, doc_type):
        tag = re.sub(r"[^a-z0-9]+", "-", (candidate or "").lower()).strip("-")
        if tag and tag not in tags:
            tags.append(tag)
    counts: Dict[str, int] = {}
    for heading in re.findall(r"^\s*#{1,3}\s+(.+?)\s*$", body or "", re.M):
        for word in re.findall(r"[A-Za-z][A-Za-z-]{3,}", heading.lower()):
            if word not in _TAG_STOP:
                counts[word] = counts.get(word, 0) + 1
    for word, _n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if word not in tags:
            tags.append(word)
    return tags[:limit]


def _clean_header_input(raw: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in REQUIRED:
        value = (raw or {}).get(key)
        if key == "tags":
            if isinstance(value, str):
                value = [t.strip() for t in value.split(",") if t.strip()]
            if isinstance(value, (list, tuple)):
                out[key] = [str(t).strip() for t in value if str(t).strip()]
        elif value is not None and str(value).strip():
            out[key] = str(value).strip()
    return out


def _write_header(metadata: Dict[str, Any], body: str) -> str:
    import yaml
    block = yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True, default_flow_style=False).strip()
    return f"---\n{block}\n---\n\n{body.lstrip()}"


# ── Check and store ───────────────────────────────────────────────────────────

def _check_chunks(metadata: Dict[str, Any], object_name: str, text: str) -> List[str]:
    """
    Split the file the way the ingestion will, so a file that would add nothing is refused now instead of being skipped later.
    Returns warnings about text that would be left out.
    """
    from src.ingestion.markdown_chunker import chunk_document
    record = {**metadata, "document_id": "upload_check", "object_name": object_name, "source_uri": object_name,
              "content_hash": "upload_check", "last_updated": str(metadata.get("last_updated"))}
    try:
        chunks, notes = chunk_document(record, text)
    except Exception as exc:
        raise SourceError([f"This file cannot be split into sections ({type(exc).__name__}: {exc})."]) from exc
    if not chunks:
        raise SourceError(["This file would add nothing: it needs at least one '## ' section heading with text under it."])
    if any("Orphan content" in note for note in notes):
        return ["Text above the first '## ' heading will not be searchable. Move it under a '## ' heading if it matters."]
    return []


def validate(filename: str, data: bytes, industry: str, known_industries: Optional[List[str]] = None,
             header: Optional[Dict[str, Any]] = None, labels: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """
    Check a file the admin attached. Returns {object_name, metadata, warnings, header_added, content} when it can be stored; raises
    SourceError when it cannot. A missing or incomplete header raises SourceError(needs_header=True, missing=[...], suggested={...})
    unless `header` (what the admin confirmed) fills every missing field.
    """
    errors: List[str] = []
    name = sanitize_filename(filename)
    known = known_industries or []
    folder = resolve_folder(industry, known)

    if not name or not FILENAME_RE.match(name) or ".." in name:
        errors.append("The file name must be a plain name (letters, digits, spaces, dots, dashes), with no folders.")
    elif not name.lower().endswith(".md"):
        ext = name.rsplit(".", 1)[-1].lower() if "." in name else "no extension"
        errors.append(f"Only Markdown (.md) files can be ingested; this is {ext!r}. A PDF is converted to a Markdown draft for you to review "
                      "first (attach it in the panel); other formats are not supported.")
    if not folder:
        errors.append("Choose the industry this file belongs to.")
    elif not SLUG_RE.match(folder):
        errors.append("The industry name must be between 2 and 41 characters once spaces and symbols are turned into dashes.")
    if not data:
        errors.append("The file is empty.")
    if len(data) > MAX_BYTES:
        errors.append(f"The file is {len(data) / 1e6:.1f} MB; the limit is {MAX_BYTES / 1e6:.0f} MB.")
    text = ""
    if data and len(data) <= MAX_BYTES:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            errors.append("The file is not UTF-8 text.")
    if errors:
        raise SourceError(errors)

    from src.ingestion.source_inventory import _validate_frontmatter
    object_name = f"{SOURCES_PREFIX}/{folder}/{name}"
    label = industry_label(folder, labels, typed=industry)
    raw_meta, parse_errors, body = split_header(text)
    had_block = raw_meta is not None                      # None: the file does not start with a header block at all
    metadata = dict(raw_meta or {})

    def _is_missing(field: str) -> bool:
        value = metadata.get(field)
        if field == "tags":                               # an empty list is a legitimate value; only an absent key is missing
            return not isinstance(value, list)
        return value in (None, "")

    missing = [f for f in REQUIRED if _is_missing(f)]
    header_added: List[str] = []
    if missing:
        given = _clean_header_input(header or {})
        if "industry" in missing and "industry" not in given:
            given["industry"] = label                         # the industry the admin chose for the folder
        for field in missing:
            if field in given and given[field] not in (None, ""):
                metadata[field] = given[field]
                header_added.append(field)
        still = [f for f in REQUIRED if _is_missing(f)]
        if still:
            why = ("The file has no header block." if not had_block
                   else "The header could not be read." if parse_errors else "The header is incomplete.")
            raise SourceError([why + " Confirm the details below and the header will be added for you."] + list(parse_errors),
                              needs_header=True, missing=still, suggested=suggest_header(name, body, label, metadata))
        text = _write_header(metadata, body)
        if parse_errors:
            warnings_pre = ["The unreadable header block in the file was replaced by the one you confirmed."]
        else:
            warnings_pre = []
    else:
        warnings_pre = []
    header_errors, warnings = _validate_frontmatter(metadata, folder, object_name)
    if header_errors:
        raise SourceError(header_errors)
    warnings = warnings_pre + warnings + _check_chunks(metadata, object_name, text)
    if known_industries is not None and folder not in known_industries:
        warnings.append(f"'{folder}' is a new industry folder (existing: {', '.join(known_industries) or 'none'}).")
    return {"object_name": object_name, "folder": folder, "warnings": warnings, "header_added": header_added,
            "metadata": {k: metadata.get(k) for k in ("title", "doc_type", "industry", "primary_audience", "last_updated")},
            "content": text.encode("utf-8"), "bytes": len(text.encode("utf-8"))}


def upload(storage: Any, filename: str, data: bytes, industry: str, replace: bool = False,
           header: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Validate, then store. A name that already exists is refused unless `replace` (then the file counts as changed in the next run)."""
    known = list_industries(storage)
    folder, label = folder_and_label(storage, industry)
    checked = validate(filename, data, industry, known_industries=known, header=header, labels={folder: label})
    object_name = checked["object_name"]
    existed = storage.exists(object_name)
    if existed and not replace:
        raise SourceError([f"{object_name} already exists. Tick 'replace' to overwrite it (the next ingestion will treat it as changed)."])
    try:
        storage.write(object_name, checked.pop("content"), "text/markdown", only_if_absent=not replace)
    except Exception as exc:
        if "412" in str(exc) or "Precondition" in str(exc):               # someone stored it between the check and the write
            raise SourceError([f"{object_name} was just created by someone else; nothing was overwritten."]) from exc
        raise
    return {**checked, "replaced": existed, "stored": True}
