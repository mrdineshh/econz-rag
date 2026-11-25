"""
src/ingestion/web_state.py

Where the ingestion state lives when the pipeline runs inside the service (Cloud Run has no durable disk, so the bucket is the
durable store):

    sources/<industry>/<file>.md             the source documents (written by the admin's Attach button)
    ingestion/baseline/<file>.json           the last ingested inventory and manifest (what "new" and "changed" are measured against)
    ingestion/candidates/<run>.tar.gz        the index a finished run built (a candidate; not live until the admin makes it live)
    ingestion/current_index.json             which candidate is live (absent = the index baked into the image)
    ingestion/index_history.json             every index that was made live, newest last (for rollback)

`Storage` is the only part that talks to Google Cloud Storage. Everything else here is plain logic on top of it, so it can be tested
with a dict-backed double of the same four methods.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional

STATE_PREFIX = "ingestion"
BASELINE_FILES = ("source_inventory.json", "chunk_manifest.json")
POINTER = f"{STATE_PREFIX}/current_index.json"
HISTORY = f"{STATE_PREFIX}/index_history.json"


class Storage:
    """The four bucket operations this feature needs, on the real bucket."""

    def __init__(self, bucket_name: Optional[str] = None) -> None:
        from src.storage import gcs_storage
        self.bucket_name = bucket_name or gcs_storage.GCS_BUCKET
        self._client = gcs_storage._get_client()
        self._bucket = self._client.bucket(self.bucket_name)

    def exists(self, name: str) -> bool:
        return self._bucket.blob(name).exists()

    def read(self, name: str) -> Optional[bytes]:
        blob = self._bucket.blob(name)
        return blob.download_as_bytes() if blob.exists() else None

    def write(self, name: str, data: bytes, content_type: str = "application/octet-stream", only_if_absent: bool = False) -> None:
        """Write an object. With `only_if_absent` the bucket itself refuses to overwrite (no race between two admins)."""
        self._bucket.blob(name).upload_from_string(data, content_type=content_type, if_generation_match=0 if only_if_absent else None)

    def count_objects(self, prefix: str, suffix: str = "") -> int:
        """How many objects under `prefix` (all folders below it) have a name ending in `suffix`."""
        return sum(1 for b in self._client.list_blobs(self.bucket_name, prefix=prefix) if b.name.endswith(suffix))

    def list_names(self, prefix: str, limit: int = 50) -> List[str]:
        """The object names (full paths) directly under `prefix`, at most `limit`."""
        it = self._client.list_blobs(self.bucket_name, prefix=prefix, delimiter="/", max_results=limit)
        return [b.name for b in it if b.name != prefix]

    def list_prefixes(self, prefix: str) -> List[str]:
        """The folder names directly under `prefix` (for example the industries under sources/)."""
        it = self._client.list_blobs(self.bucket_name, prefix=prefix, delimiter="/")
        list(it)                                  # the prefixes are filled in once the pages have been read
        return sorted(p[len(prefix):].strip("/") for p in it.prefixes)


class StateStore:
    def __init__(self, storage: Any = None) -> None:
        self.storage = storage or Storage()

    # -- JSON helpers --------------------------------------------------------
    def read_json(self, name: str) -> Optional[Any]:
        raw = self.storage.read(name)
        return json.loads(raw.decode("utf-8")) if raw else None

    def write_json(self, name: str, value: Any) -> None:
        self.storage.write(name, json.dumps(value, indent=2).encode("utf-8"), "application/json")

    # -- the baseline --------------------------------------------------------
    def pull_baseline(self, dest_dir: Path) -> List[str]:
        """Download the last ingested inventory and manifest into `dest_dir`. Returns the files that were found."""
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        found = []
        for name in BASELINE_FILES:
            raw = self.storage.read(f"{STATE_PREFIX}/baseline/{name}")
            if raw is not None:
                (dest_dir / name).write_bytes(raw)
                found.append(name)
        return found

    def push_baseline(self, src_dir: Path) -> None:
        for name in BASELINE_FILES:
            path = Path(src_dir) / name
            if path.exists():
                self.storage.write(f"{STATE_PREFIX}/baseline/{name}", path.read_bytes(), "application/json")

    # -- candidate indexes ---------------------------------------------------
    @staticmethod
    def candidate_key(run_id: str) -> str:
        return f"{STATE_PREFIX}/candidates/{run_id}.tar.gz"

    def push_candidate(self, run_id: str, folder: Path) -> Dict[str, Any]:
        """Pack the finished candidate index folder and store it. Returns {key, bytes, sha256}."""
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for path in sorted(Path(folder).rglob("*")):
                if path.is_file() and path.name != ".lock":
                    tar.add(path, arcname=str(path.relative_to(folder)).replace("\\", "/"))
        data = buf.getvalue()
        key = self.candidate_key(run_id)
        self.storage.write(key, data, "application/gzip")
        return {"key": key, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    def pull_candidate(self, run_id: str, dest: Path) -> Path:
        """Download a candidate and unpack it into `dest` (created fresh). Refuses anything that would unpack outside `dest`."""
        raw = self.storage.read(self.candidate_key(run_id))
        if raw is None:
            raise FileNotFoundError(f"no stored index for run {run_id}")
        dest = Path(dest)
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        root = dest.resolve()
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
            for member in tar.getmembers():
                target = (dest / member.name).resolve()
                if not str(target).startswith(str(root)) or not (member.isfile() or member.isdir()):
                    raise ValueError(f"unsafe path in the stored index: {member.name!r}")
            tar.extractall(dest)
        return dest

    # -- which index is live -------------------------------------------------
    def read_pointer(self) -> Optional[Dict[str, Any]]:
        return self.read_json(POINTER)

    def write_pointer(self, entry: Dict[str, Any]) -> None:
        self.write_json(POINTER, entry)

    def clear_pointer(self) -> None:
        """Back to the index baked into the image: the pointer is replaced by an explicit 'image' marker (objects are never deleted)."""
        self.write_json(POINTER, {"run_id": "", "source": "image"})

    def read_history(self) -> List[Dict[str, Any]]:
        return list(self.read_json(HISTORY) or [])

    def append_history(self, entry: Dict[str, Any]) -> None:
        self.write_json(HISTORY, self.read_history() + [entry])

    def write_history(self, entries: List[Dict[str, Any]]) -> None:
        self.write_json(HISTORY, entries)
