"""
src/utils/language_data.py

The plain-language data that query understanding and answer trimming use (acronyms, everyday typos, phrase equivalents, stop-words,
domain signal words, reference words): kept in one JSON file next to the understanding code, not in the code. Change the file, not
a function. LANGUAGE_DATA_PATH points to another file (for example one maintained per customer).

Names that belong to the LIBRARY (industries, products, solutions) are deliberately not in it: they are read from the library itself, see
src/conversation/query_vocab.py.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, FrozenSet, List

_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "conversation" / "language_data.json"
_lock = threading.Lock()
_loaded: Dict[str, Any] = {}          # path -> (modification time, data)


def _path() -> Path:
    return Path(os.environ.get("LANGUAGE_DATA_PATH") or _DEFAULT_PATH)


def version() -> Any:
    """Changes whenever the file in use changes, so a cache built from it can tell it is out of date."""
    path = _path()
    try:
        return (str(path), path.stat().st_mtime_ns)
    except OSError:
        return (str(path), None)


def load() -> Dict[str, Any]:
    """
    The whole file. It is read again when it has changed, so an edit applies to the next message without a restart. A missing or broken
    file stops the service loudly: guessing the language data would be worse.
    """
    path = _path()
    stamp = version()
    with _lock:
        cached = _loaded.get(str(path))
        if cached is None or cached[0] != stamp:
            try:
                _loaded[str(path)] = (stamp, json.loads(path.read_text(encoding="utf-8-sig")))
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"language data could not be read from {path}: {exc}") from exc
        return _loaded[str(path)][1]


def reset() -> None:
    with _lock:
        _loaded.clear()


def words(name: str) -> FrozenSet[str]:
    return frozenset(str(w).lower() for w in load().get(name, []))


def lines(name: str) -> List[str]:
    return [str(w) for w in load().get(name, [])]


def mapping(name: str) -> Dict[str, str]:
    return {str(k): str(v) for k, v in load().get(name, {}).items()}
