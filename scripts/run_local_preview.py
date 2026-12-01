"""
scripts/run_local_preview.py

Run the app on this computer in a SANDBOX, with the code in your folder, without touching anything live.

    .\\.venv\\Scripts\\python.exe scripts\\run_local_preview.py                      then open http://localhost:8000
    .\\.venv\\Scripts\\python.exe scripts\\run_local_preview.py --admin you@x.com    also make this sign-in an administrator
    .\\.venv\\Scripts\\python.exe scripts\\run_local_preview.py --fresh              throw the sandbox away and copy the library again

What is real: Google sign-in, the AI answers and embeddings (they cost a little), and your code.
What is a copy, kept in <home>/.econz_preview: the library tables (a SQLite file), the search index, and the bucket (a folder).
The server is never given the database password, and every bucket call is redirected to the folder, so uploads, ingestion, publishing,
requests and chats stay on this computer. Google Drive is switched off. Delete the folder (or use --fresh) to start again.

The first run only READS the live database and bucket to make the copies; it needs `gcloud auth application-default login` to be valid.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("ECONZ_PREVIEW_HOME") or (Path.home() / ".econz_preview"))
APP, BUCKET, SHIM = HOME / "app", HOME / "bucket", HOME / "shim"
DATABASE, INDEX, SEEDED = HOME / "preview.db", HOME / "index", HOME / "seeded"

# Only these settings are taken from .env for the sandbox. Database, Drive and mail settings are deliberately left out.
PASSED_THROUGH = ("GEMINI_API_KEY", "GOOGLE_CLOUD_PROJECT", "GCS_BUCKET", "FIREBASE_API_KEY", "FIREBASE_AUTH_DOMAIN",
                  "FIREBASE_PROJECT_ID", "FIREBASE_APP_ID", "FIREBASE_STORAGE_BUCKET", "FIREBASE_MESSAGING_SENDER_ID",
                  "REP_NAME", "REP_TITLE", "REP_EMAIL", "ENRICH_COMPANY_WITH_AI")
NEVER_INHERITED = ("CLOUD_SQL_", "DB_", "DATABASE_URL", "QDRANT_", "SENDGRID_", "GOOGLE_CLIENT_", "DRIVE_", "ADMIN_EMAILS", "K_SERVICE")

# Loaded by every Python process of the sandbox (the server and each ingestion step): Google Cloud Storage becomes a folder.
FAKE_STORAGE = r'''
import datetime, mimetypes, os
from pathlib import Path

_ROOT = Path(os.environ["ECONZ_PREVIEW_BUCKET"])


class _Blob:
    def __init__(self, name):
        self.name, self.metadata = name, None

    @property
    def _path(self):
        return _ROOT / self.name

    def exists(self, *a, **k):
        return self._path.is_file()

    def reload(self, *a, **k):
        pass

    def download_as_bytes(self, *a, **k):
        return self._path.read_bytes()

    def download_as_text(self, encoding="utf-8", *a, **k):
        return self._path.read_bytes().decode(encoding or "utf-8")

    def download_to_filename(self, filename, *a, **k):
        Path(filename).write_bytes(self._path.read_bytes())

    def upload_from_string(self, data, content_type=None, if_generation_match=None, **k):
        if if_generation_match == 0 and self._path.exists():
            raise RuntimeError("412 Precondition Failed")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)

    def upload_from_filename(self, filename, content_type=None, **k):
        self.upload_from_string(Path(filename).read_bytes(), content_type)

    def generate_signed_url(self, *a, **k):
        raise RuntimeError("no signed links in the local sandbox")

    @property
    def size(self):
        return self._path.stat().st_size if self.exists() else None

    @property
    def updated(self):
        return datetime.datetime.fromtimestamp(self._path.stat().st_mtime, datetime.timezone.utc) if self.exists() else None

    time_created = updated

    @property
    def generation(self):
        return self._path.stat().st_mtime_ns if self.exists() else None

    @property
    def content_type(self):
        return "text/markdown" if self.name.endswith(".md") else (mimetypes.guess_type(self.name)[0] or "application/octet-stream")

    md5_hash = crc32c = etag = None


class _Listing:
    def __init__(self, prefix, delimiter, max_results):
        names = sorted(p.relative_to(_ROOT).as_posix() for p in _ROOT.rglob("*") if p.is_file())
        names = [n for n in names if n.startswith(prefix or "")]
        self.prefixes = set()
        if delimiter:
            direct = []
            for n in names:
                rest = n[len(prefix or ""):]
                if delimiter in rest:
                    self.prefixes.add((prefix or "") + rest.split(delimiter)[0] + delimiter)
                else:
                    direct.append(n)
            names = direct
        self._blobs = [_Blob(n) for n in names[:max_results]]

    def __iter__(self):
        return iter(self._blobs)


class _Bucket:
    def __init__(self, name):
        self.name = name

    def blob(self, name, *a, **k):
        return _Blob(name)

    def get_blob(self, name, *a, **k):
        blob = _Blob(name)
        return blob if blob.exists() else None

    def list_blobs(self, prefix="", delimiter=None, max_results=None, **k):
        return _Listing(prefix, delimiter, max_results)


class _Client:
    def __init__(self, *a, **k):
        pass

    def bucket(self, name, *a, **k):
        return _Bucket(name)

    get_bucket = bucket

    def list_blobs(self, bucket_or_name, prefix="", delimiter=None, max_results=None, **k):
        return _Listing(prefix, delimiter, max_results)


if not os.environ.get("DATABASE_URL", "").startswith("sqlite:///"):
    raise SystemExit("local sandbox: refusing to start without the local SQLite database")
from google.cloud import storage as _storage
_storage.Client = _Client
'''

SERVE = '''
import os, sys
import uvicorn
import api.server as server
from src.storage import gcs_storage

def _local_files_only(*a, **k):
    raise RuntimeError("local sandbox: serve the file from this computer")

gcs_storage.generate_download_signed_url = _local_files_only
server.generate_download_signed_url = _local_files_only
print("[preview] storage is the local folder; database is", os.environ["DATABASE_URL"])
uvicorn.run(server.app, host="127.0.0.1", port=int(sys.argv[1]), log_level="info")
'''


def seed() -> None:
    """Copy the library once, reading only: content tables into SQLite, sources and baseline into a folder, the live index."""
    sys.path.insert(0, str(REPO))
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
    from src.ingestion import postgres_persistence as pp
    from src.ingestion.web_state import StateStore
    from src.storage import gcs_storage
    from src.utils.db import close_connector, get_db_connection

    print("[seed] copying the library tables (read only) ...")
    HOME.mkdir(parents=True, exist_ok=True)
    DATABASE.unlink(missing_ok=True)
    local = sqlite3.connect(DATABASE)
    pp.create_schema(local)
    live = get_db_connection()
    try:
        for table in ("documents", "document_sections", "chunks", "document_chunks"):
            cur = live.cursor()
            cur.execute(f"SELECT * FROM {table}")
            rows = cur.fetchall()
            columns = [d[0] for d in cur.description]
            if table == "document_chunks":
                local.execute(f"CREATE TABLE IF NOT EXISTS {table} ({', '.join(columns)})")
            values = [[json.dumps(v) if isinstance(v, (dict, list)) else (v if v is None or isinstance(v, (int, float, str, bytes)) else str(v))
                       for v in (row[i] for i in range(len(columns)))] for row in rows]
            local.executemany(f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})", values)
            print(f"[seed]   {table}: {len(values)} rows")
        local.commit()
    finally:
        local.close()
        live.close()
        close_connector()

    print("[seed] copying the bucket's sources and the live index (read only) ...")
    state = StateStore()
    client = gcs_storage._get_client()
    shutil.rmtree(BUCKET, ignore_errors=True)
    count = 0
    for prefix in ("sources/", "templates/", "ingestion/baseline/"):
        for blob in client.list_blobs(gcs_storage.GCS_BUCKET, prefix=prefix):
            if blob.name.endswith("/"):
                continue
            target = BUCKET / blob.name
            target.parent.mkdir(parents=True, exist_ok=True)
            blob.download_to_filename(str(target))
            count += 1
    pointer = state.read_pointer() or {}
    shutil.rmtree(INDEX, ignore_errors=True)
    if pointer.get("run_id"):
        state.pull_candidate(pointer["run_id"], INDEX)
    else:
        shutil.copytree(REPO / "data" / "qdrant_db", INDEX, ignore=shutil.ignore_patterns(".lock"))
    print(f"[seed]   {count} files; index of run {pointer.get('run_id') or '(built in)'}")
    SEEDED.write_text("ok", encoding="utf-8")


def refresh_code() -> None:
    """The sandbox runs a fresh copy of the code in your folder, so nothing it writes lands in the project."""
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", ".lock")
    for name in ("src", "api", "scripts", "prompts", "config", "assets", "templates"):
        if (REPO / name).is_dir():
            shutil.rmtree(APP / name, ignore_errors=True)
            shutil.copytree(REPO / name, APP / name, ignore=skip)
    dist = REPO / "frontend" / "dist"
    if not (dist / "index.html").exists():
        raise SystemExit("frontend/dist is missing: build it first (npm run build in frontend).")
    shutil.rmtree(APP / "frontend" / "dist", ignore_errors=True)
    shutil.copytree(dist, APP / "frontend" / "dist")
    (APP / "artifacts" / "ingestion").mkdir(parents=True, exist_ok=True)
    if not (APP / "data" / "qdrant_db" / "meta.json").exists():
        shutil.copytree(INDEX, APP / "data" / "qdrant_db", ignore=skip, dirs_exist_ok=True)
    SHIM.mkdir(parents=True, exist_ok=True)
    (SHIM / "sitecustomize.py").write_text(FAKE_STORAGE, encoding="utf-8")
    (APP / "serve_preview.py").write_text(SERVE, encoding="utf-8")


def sandbox_env(admins: list) -> dict:
    from dotenv import dotenv_values
    settings = dotenv_values(REPO / ".env")
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(NEVER_INHERITED)}
    env.update({k: settings[k] for k in PASSED_THROUGH if settings.get(k)})
    default_admins = "vaishnavi.n@econz.net,dinesh.h@econz.net"
    env.update({
        "DATABASE_URL": f"sqlite:///{DATABASE.as_posix()}",
        "ECONZ_PREVIEW_BUCKET": str(BUCKET),
        "PYTHONPATH": os.pathsep.join([str(SHIM), str(APP)]),
        "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
        "LINK_SIGNING_SECRET": secrets.token_hex(32),
        "RERANKER": "vertex",
        "HEALTH_CHECKS": "true",               # system health records and checks the local copy
        "RESTORE_LIVE_INDEX": "true",          # keep what you publish in the sandbox across restarts
        "ADMIN_EMAILS": ",".join([default_admins] + admins),
    })
    return env


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the app locally in a sandbox.")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--admin", action="append", default=[], help="an extra sign-in email to treat as administrator")
    ap.add_argument("--fresh", action="store_true", help="delete the sandbox and copy the library again")
    ap.add_argument("--seed-only", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.seed_only:
        seed()
        return 0
    if args.fresh and HOME.exists():
        shutil.rmtree(HOME)
    HOME.mkdir(parents=True, exist_ok=True)
    if not SEEDED.exists():
        # In its own process, so that the live settings it reads never reach the server.
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--seed-only"], check=True)
    refresh_code()
    print(f"\nSandbox folder: {HOME}\nOpen http://localhost:{args.port}  (use 'localhost', Google sign-in needs it). Ctrl+C stops it.\n", flush=True)
    try:
        return subprocess.run([sys.executable, "serve_preview.py", str(args.port)], cwd=str(APP), env=sandbox_env(args.admin)).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
