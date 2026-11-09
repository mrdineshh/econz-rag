"""
src/conversation/deliverable_vocabulary.py

One place that knows every word users have for a deliverable: "ppt", "slides", "deck" and
"presentation" all mean the same thing; so do "mail" / "email", "doc" / "report" / "proposal", and so
on. The words live in deliverable_vocabulary.json (edit that file to teach the system a new word).

  canonicalize(text)   rewrites every synonym (and near-miss typo such as "presenation") to ONE
                       canonical word, so rule-based routing never has to know the variants.
  detect_types(text)   which deliverable kinds a message asks for, in the order they appear.
  prompt_block()       the same vocabulary as text for the language-model prompts.
"""
from __future__ import annotations

import difflib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

_FILE = Path(__file__).with_name("deliverable_vocabulary.json")


@lru_cache(maxsize=1)
def _load() -> dict:
    return json.loads(_FILE.read_text(encoding="utf-8-sig"))


@lru_cache(maxsize=1)
def _phrases() -> List[Tuple[str, str, str]]:
    """(phrase, kind, canonical) for every word, longest phrase first so "slide deck" beats "slide"."""
    out: List[Tuple[str, str, str]] = []
    for kind in _load()["kinds"]:
        for w in kind["words"]:
            out.append((w.lower(), kind["type"], kind["canonical"]))
    return sorted(out, key=lambda x: (-len(x[0]), x[0]))


@lru_cache(maxsize=1)
def _pattern() -> "re.Pattern[str]":
    alts = "|".join(re.escape(p) for p, _, _ in _phrases())
    return re.compile(rf"(?<![\w-])({alts})(?![\w-])", re.I)


@lru_cache(maxsize=1)
def _lookup() -> Dict[str, Tuple[str, str]]:
    return {p: (k, c) for p, k, c in _phrases()}


@lru_cache(maxsize=1)
def _single_words() -> List[str]:
    return [p for p, _, _ in _phrases() if " " not in p and "-" not in p]


def _fix_typos(text: str) -> str:
    """Map a near-miss of a known single word ("presenation", "docuemnt") onto that word."""
    cfg = _load()
    cutoff, min_len = float(cfg.get("fuzzy_cutoff", 0.84)), int(cfg.get("fuzzy_min_length", 5))
    known = set(_single_words())
    words = _single_words()

    def fix(m: "re.Match[str]") -> str:
        tok = m.group(0)
        low = tok.lower()
        if len(low) < min_len or low in known:
            return tok
        close = difflib.get_close_matches(low, words, n=1, cutoff=cutoff)
        return close[0] if close else tok

    return re.sub(r"[A-Za-z]{%d,}" % min_len, fix, text)


def canonicalize(text: str) -> str:
    """Replace every deliverable synonym with its canonical word ("slides" -> "presentation")."""
    if not text:
        return text
    text = _fix_typos(text)
    lookup = _lookup()
    return _pattern().sub(lambda m: lookup[m.group(1).lower()][1], text)


def detect_types(text: str) -> List[str]:
    """Deliverable kinds mentioned in `text` (typos and synonyms included), in order of appearance."""
    found: List[str] = []
    lookup = _lookup()
    for m in _pattern().finditer(_fix_typos(text or "")):
        kind = lookup[m.group(1).lower()][0]
        if kind not in found:
            found.append(kind)
    return found


def prompt_block() -> str:
    """The vocabulary as text, for the prompts of the models that classify requests."""
    lines = []
    for kind in _load()["kinds"]:
        lines.append(f"- {kind['type']}: " + ", ".join(kind["words"]))
    return "\n".join(lines)
