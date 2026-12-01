"""
src/ingestion/live_index.py

Making a finished candidate index the one the running service searches, without a redeploy, and keeping that across restarts.

Every request-time search gets its Qdrant client from one place (qdrant_indexer.get_shared_qdrant_client, keyed by the storage path in
QDRANT_STORAGE_PATH). A promotion therefore:

    1. downloads the candidate the ingestion run stored in the bucket and unpacks it next to the baked index,
    2. checks it (the collection exists, the vectors have the same size, and it has at least as many points as the live index: the
       pipeline never deletes, so fewer points means something is wrong),
    3. opens it, points QDRANT_STORAGE_PATH at it and makes it the shared client (searches already in flight finish on the old one,
       which is closed 90 seconds later),
    4. records it in the bucket (ingestion/current_index.json and index_history.json).

At start-up the service reads that record and, if a candidate is live, loads it instead of the index baked into the image, so a
restart or a redeploy keeps the admin's ingested content. Rolling back reverses the last promotion (to the one before it, or to the
image's own index). A promotion is only ever done by an explicit admin action.
"""
from __future__ import annotations

import os
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BAKED = PROJECT_ROOT / "data" / "qdrant_db"
LIVE_ROOT = PROJECT_ROOT / "data" / "qdrant_live"
CLOSE_OLD_AFTER_S = 90.0

_LOCK = threading.Lock()


class PromotionError(ValueError):
    """The index cannot be made live (or rolled back). The message is safe to show to the admin."""


def collection_name() -> str:
    return os.environ.get("QDRANT_COLLECTION_NAME", "econz_chunks")


def active_path() -> Path:
    """The folder the service is searching now."""
    return Path(os.environ.get("QDRANT_STORAGE_PATH") or BAKED)


def _stats(client: Any) -> Dict[str, Any]:
    info = client.get_collection(collection_name())
    vectors = info.config.params.vectors
    return {"points": int(info.points_count or 0), "dim": int(getattr(vectors, "size", 0) or 0)}


def live_status(state: Any = None) -> Dict[str, Any]:
    """Which index is live and how big it is: {source: image | candidate, run_id, points, path}."""
    from src.ingestion.qdrant_indexer import get_shared_qdrant_client
    out: Dict[str, Any] = {"source": "image", "run_id": "", "points": None, "path": str(active_path())}
    try:
        out["points"] = _stats(get_shared_qdrant_client())["points"]
    except Exception:
        pass
    if str(active_path()).startswith(str(LIVE_ROOT)):
        out["source"], out["run_id"] = "candidate", active_path().name
    return out


# A folder can be opened once per process (Qdrant locks it). The folders this module has put in service stay here until they are really
# closed, so rolling back to one that is still open reuses it instead of failing on the lock.
_OPEN: Dict[str, Any] = {}


def _install(client: Any, path: Path) -> None:
    """Make `client` (already open on `path`) the shared client. Searches in flight finish on the old one, closed later."""
    from src.ingestion import qdrant_indexer as qi
    key = (os.environ.get("QDRANT_URL"), os.environ.get("QDRANT_API_KEY"), str(path))
    handle = qi.SharedQdrantClient(client)
    with qi._shared_qdrant_lock:
        old = list(qi._shared_qdrant.items())
        qi._shared_qdrant.clear()
        qi._shared_qdrant[key] = handle
        os.environ["QDRANT_STORAGE_PATH"] = str(path)
    for old_key, old_handle in old:                       # clients opened elsewhere (the image's own) are tracked from now on
        _OPEN.setdefault(old_key[2], old_handle._client)
    _OPEN[str(path)] = client

    def _close_old() -> None:
        in_service = str(os.environ.get("QDRANT_STORAGE_PATH") or BAKED)
        for old_key, old_handle in old:
            folder = old_key[2]
            if folder != in_service and _OPEN.get(folder) is old_handle._client:       # not back in service meanwhile (a rollback)
                _OPEN.pop(folder, None)
                try:
                    old_handle._client.close()
                except Exception:
                    pass

    timer = threading.Timer(CLOSE_OLD_AFTER_S, _close_old)
    timer.daemon = True
    timer.start()
    _forget_library_caches()


def _forget_library_caches() -> None:
    """
    Everything cached about the old library is dropped, so the very next question sees the published documents: the keyword index (it
    only noticed a changed row COUNT, not changed text), the catalogue and industry list, the capability industries and the email
    template list. The reranker needs nothing: it scores whatever search returns and learns nothing from the library.
    """
    def _keyword() -> None:
        from src.retrieval import lexical
        lexical.reset_cache()

    def _catalog() -> None:
        from src.retrieval import library_catalog
        library_catalog.reset_cache()

    def _capabilities() -> None:
        from src.retrieval import capability_retriever
        capability_retriever._INDUSTRY_CACHE.update(industries=[], timestamp=0.0)

    def _email_templates() -> None:
        from src.retrieval import email_template_retriever
        email_template_retriever._CACHED_MANIFEST = None

    for forget in (_keyword, _catalog, _capabilities, _email_templates):
        try:
            forget()
        except Exception as exc:
            print(f"[live_index] a cache was not cleared ({type(exc).__name__}: {exc})")


def _open_checked(path: Path, live_client: Any = None, require_at_least_live: bool = True, retired: int = 0) -> Any:
    """Open a candidate folder and check it. Returns the open client; closes it and raises PromotionError when it is not usable."""
    from qdrant_client import QdrantClient
    existing = _OPEN.get(str(path))
    client = existing if existing is not None else QdrantClient(path=str(path))
    try:
        names = [c.name for c in client.get_collections().collections]
        if collection_name() not in names:
            raise PromotionError(f"The stored index has no collection {collection_name()!r}.")
        new = _stats(client)
        if new["points"] <= 0:
            raise PromotionError("The stored index is empty.")
        if live_client is not None:
            live = _stats(live_client)
            if new["dim"] != live["dim"]:
                raise PromotionError(f"The vectors differ in size (candidate {new['dim']}, live {live['dim']}).")
            if require_at_least_live and new["points"] < live["points"] - retired:
                raise PromotionError(f"The candidate has fewer points ({new['points']}) than the live index ({live['points']}) and only "
                                     f"{retired} outdated section(s) were meant to go, so something is wrong. Nothing was changed.")
        return client
    except Exception:
        if existing is None:                                # a client this call opened is closed; one already in use is left alone
            try:
                client.close()
            except Exception:
                pass
        raise


def promote(run_id: str, state: Any, who: str = "", retired: int = 0) -> Dict[str, Any]:
    """
    Make the index stored for `run_id` the live one. Raises PromotionError (nothing changed) when it cannot. `retired` is how many
    points the run reported taking out because a replaced file no longer has them; the candidate may be smaller by that many.
    """
    if (os.environ.get("QDRANT_URL") or "").strip():
        raise PromotionError("QDRANT_URL points at a remote Qdrant: a local index cannot be made live. Use that server.")
    if not run_id or "/" in run_id or ".." in run_id:
        raise PromotionError("Unknown run.")
    with _LOCK:
        if active_path().name == run_id and str(active_path()).startswith(str(LIVE_ROOT)):
            raise PromotionError("That index is already live.")
        from src.ingestion.qdrant_indexer import get_shared_qdrant_client
        dest = LIVE_ROOT / run_id
        try:
            state.pull_candidate(run_id, dest)
        except FileNotFoundError as exc:
            raise PromotionError(str(exc)) from exc
        try:
            client = _open_checked(dest, get_shared_qdrant_client(), retired=retired)
        except PromotionError:
            shutil.rmtree(dest, ignore_errors=True)
            raise
        points = _stats(client)["points"]
        _install(client, dest)
        entry = {"run_id": run_id, "source": "candidate", "promoted_at": datetime.now(timezone.utc).isoformat(), "promoted_by": who,
                 "points": points}
        state.write_pointer(entry)
        state.append_history(entry)
        return entry


def rollback(state: Any, who: str = "") -> Dict[str, Any]:
    """Undo the last promotion: back to the one before it, or to the index baked into the image."""
    with _LOCK:
        history = state.read_history()
        if not history:
            raise PromotionError("Nothing to roll back: the live index is already the one baked into the image.")
        undone, previous = history[-1], (history[-2] if len(history) > 1 else None)
        if previous:
            dest = LIVE_ROOT / previous["run_id"]
            if not (dest / "meta.json").exists():
                try:
                    state.pull_candidate(previous["run_id"], dest)
                except FileNotFoundError as exc:
                    raise PromotionError(str(exc)) from exc
            client = _open_checked(dest, None)
            _install(client, dest)
            state.write_pointer({**previous, "rolled_back_by": who})
        else:
            client = _open_checked(BAKED, None)               # the image's own index (reused if it is still open)
            _install(client, BAKED)
            state.clear_pointer()
        state.write_history(history[:-1])
        return {"undone": undone["run_id"], "now": previous["run_id"] if previous else "image"}


def restore_on_startup(state: Any) -> Optional[Dict[str, Any]]:
    """If a candidate is recorded as live, load it instead of the baked index. Never raises: on any problem the baked index is used."""
    try:
        if (os.environ.get("QDRANT_URL") or "").strip():
            return None
        pointer = state.read_pointer()
        if not pointer or not pointer.get("run_id"):
            return None
        run_id = pointer["run_id"]
        dest = LIVE_ROOT / run_id
        if not (dest / "meta.json").exists():
            state.pull_candidate(run_id, dest)
        os.environ["QDRANT_STORAGE_PATH"] = str(dest)
        print(f"[live_index] serving the ingested index of run {run_id} ({pointer.get('points')} points)")
        return pointer
    except Exception as exc:
        print(f"[live_index] could not restore the ingested index ({type(exc).__name__}: {exc}); using the index baked into the image")
        return None                                         # the storage path is only changed after a successful download
