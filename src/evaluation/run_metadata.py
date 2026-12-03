"""
src/evaluation/run_metadata.py

What an evaluation run was run AGAINST, so two reports can be compared and a regression can be traced to a change:
the code revision, the models and settings, a fingerprint of every prompt, the evaluation set, and the knowledge base.

Nothing here calls a model. Secrets are never read: only the names and values of non-secret settings are recorded.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent.parent

# (module, attribute names) whose text is a prompt. A missing module or name is skipped, so adding a prompt here
# is safe; the fingerprint changes whenever any listed prompt changes.
PROMPT_SOURCES = (
    ("src.generation.prompt_builder_v2", ("_SYSTEM_PROMPT_TEMPLATE", "_LENGTH_RULES_SUMMARY", "_LENGTH_RULES_IDEAS",
                                          "_LENGTH_RULES_REFINE", "_LENGTH_RULES_ENUMERATION", "_USER_MATERIAL_RULES",
                                          "_GUIDANCE_RULES", "_USER_PROMPT_TEMPLATE")),
    ("src.generation.scope_gate", ("_SYSTEM_PROMPT",)),
    ("src.generation.capability_ideas", ("_PLAN_PROMPT", "_JUDGE_PROMPT", "_CONFIRM_PROMPT")),
    ("src.generation.topic_coverage", ("_PROMPT",)),
    ("src.generation.claim_labels", ("_SYSTEM",)),
    ("src.generation.intent_classifier", ("_SEMANTIC_FALLBACK_PROMPT_TMPL",)),
    ("src.evaluation.review_checks", ("_JUDGE_PROMPT",)),
)

# Non-secret settings that change behaviour. (Names only; values are read from the config object.)
SETTINGS = ("UNDERSTANDING_MODE", "CAPABILITY_IDEAS", "REVIEW_GUIDANCE", "SCOPE_GATE", "HYBRID_SEARCH", "RERANKER",
            "RERANK_CANDIDATES", "LLM_THINKING_BUDGET", "LIST_PAGE_SIZE", "TURN_READER_SHADOW", "ROUTING_READER",
            "ROUTING_READER_MIN_CONFIDENCE", "SMALL_TALK_SHORTCUT", "DIRECTOR_LLM", "LLM_CLAIM_LABELS", "CAPABILITY_CONFIRM_LOOKS",
            "UTILITY_MODEL", "RERANK_SNIPPET_CHARS", "RERANK_BLEND_K", "CROSS_ENCODER_MODEL",
            "RERANK_SKIP_RATIO", "RERANK_VERTEX_MODEL", "RERANK_VERTEX_CANDIDATES", "RERANK_VERTEX_CHARS",
            "RERANK_VERTEX_TIMEOUT_S")


def _sha(text: str, n: int = 12) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def file_fingerprint(path: Path) -> Dict[str, Any]:
    data = Path(path).read_bytes()
    return {"path": str(Path(path).relative_to(ROOT)) if ROOT in Path(path).resolve().parents else str(path),
            "sha256": hashlib.sha256(data).hexdigest()[:12], "bytes": len(data)}


def git_state(root: Path = ROOT) -> Dict[str, Any]:
    """Current commit and branch read straight from .git (no git program needed); `dirty` only when git can be run."""
    state: Dict[str, Any] = {"commit": None, "short": None, "branch": None, "dirty": None}
    try:
        head = (root / ".git" / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref = head.split(":", 1)[1].strip()
            state["branch"] = ref.rsplit("/", 1)[-1]
            ref_file = root / ".git" / ref
            if ref_file.exists():
                state["commit"] = ref_file.read_text(encoding="utf-8").strip()
            else:
                for line in (root / ".git" / "packed-refs").read_text(encoding="utf-8").splitlines():
                    if line.endswith(" " + ref):
                        state["commit"] = line.split()[0]
        else:
            state["commit"] = head
        if state["commit"]:
            state["short"] = state["commit"][:7]
    except Exception:
        return state
    for exe in (os.environ.get("GIT_EXE"), "git", str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Git/cmd/git.exe"),
                r"C:\Program Files\Git\cmd\git.exe"):
        if not exe:
            continue
        try:
            out = subprocess.run([exe, "status", "--porcelain"], cwd=root, capture_output=True, text=True, timeout=15)
            if out.returncode == 0:
                state["dirty"] = bool(out.stdout.strip())
                break
        except Exception:
            continue
    return state


def code_fingerprint(root: Path = ROOT) -> str:
    """
    A hash of the application code that decides behaviour (every .py file under src/ and api/, plus the evaluation
    thresholds). Unlike a git commit it is the same for the same files, committed or not, so a release check can ask
    "did the gate pass on EXACTLY this code?" even when nothing has been committed.
    """
    digest = hashlib.sha256()
    files = sorted(p for folder in ("src", "api") for p in (root / folder).rglob("*.py") if "__pycache__" not in p.parts)
    files += [root / "eval" / "release_gate.json"]
    for path in files:
        try:
            digest.update(str(path.relative_to(root)).replace("\\", "/").encode("utf-8"))
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        except OSError:
            continue
    return digest.hexdigest()[:16]


def prompt_fingerprint() -> Dict[str, Any]:
    """One short hash for all prompts, and one per prompt, so a report shows WHICH prompt changed."""
    parts: Dict[str, str] = {}
    for module_name, names in PROMPT_SOURCES:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        for name in names:
            value = getattr(module, name, None)
            if isinstance(value, str):
                parts[f"{module_name.rsplit('.', 1)[-1]}.{name}"] = _sha(value, 8)
    return {"hash": _sha("|".join(f"{k}={v}" for k, v in sorted(parts.items()))), "parts": parts}


def models_and_settings() -> Dict[str, Any]:
    from src.config import cfg

    try:
        from src.retrieval.embedder import EMBEDDING_MODEL
    except Exception:
        EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "unknown")
    settings = {}
    for name in SETTINGS:
        try:
            settings[name] = getattr(cfg, name)
        except Exception:
            settings[name] = None
    try:
        rag_flags = cfg.rag_flags()          # the redesign's switches as the run saw them (profile included): a report says WHICH pipeline it tested
    except Exception:
        rag_flags = {}
    return {
        "generation_model": cfg.GENERATION_MODEL, "chat_model": cfg.CHAT_MODEL, "embedding_model": EMBEDDING_MODEL,
        "settings": settings, "rag_flags": rag_flags,
    }


def knowledge_base(library_module: Optional[Any] = None, library_path: str = "") -> Dict[str, Any]:
    """
    Which knowledge base the run used. A stand-in library module may describe itself with `describe()`; otherwise the
    embedded Qdrant collection (point count and embedding version) is read when it can be.
    """
    if library_module is not None:
        info: Dict[str, Any] = {"source": "library_module", "module": library_path}
        describe = getattr(library_module, "describe", None)
        if callable(describe):
            try:
                info.update(describe())
            except Exception as exc:
                info["describe_error"] = f"{type(exc).__name__}: {exc}"
        else:
            try:
                info["module_sha256"] = hashlib.sha256(Path(library_path).read_bytes()).hexdigest()[:12]
            except Exception:
                pass
        return info
    try:
        from src.ingestion.qdrant_indexer import get_embedding_config, get_shared_qdrant_client

        client = get_shared_qdrant_client()
        name = os.environ.get("QDRANT_COLLECTION_NAME", "econz_chunks")
        info = client.get_collection(name)
        config = get_embedding_config()
        return {"source": "qdrant", "collection": name, "points": getattr(info, "points_count", None),
                "embedding_model": config.get("model"), "embedding_version": config.get("version")}
    except Exception as exc:
        return {"source": "unknown", "reason": f"{type(exc).__name__}: {exc}"}


def collect(gold_path: Optional[Path] = None, library_module: Optional[Any] = None, library_path: str = "",
            extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    git = git_state()
    meta: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "application_revision": os.environ.get("K_REVISION") or git.get("short"),
        "code_fingerprint": code_fingerprint(),
        "git": git,
        "python": platform.python_version(),
        "prompts": prompt_fingerprint(),
        **models_and_settings(),
        "knowledge_base": knowledge_base(library_module, library_path),
    }
    if gold_path is not None:
        meta["evaluation_set"] = file_fingerprint(Path(gold_path))
    if extra:
        meta.update(extra)
    return meta


if __name__ == "__main__":
    # python -m src.evaluation.run_metadata            -> the code fingerprint (used by scripts/deploy_cloud_run.ps1)
    print(code_fingerprint())
