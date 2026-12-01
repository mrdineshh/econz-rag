"""
src/retrieval/library_catalog.py

What kinds of material does the library hold, and what is in each? Asked as "what types of emails can be written?", a model
summarising five retrieved chunks names a different handful of types every time (measured: the answers differed between runs and
left out whole types). The library already says what it holds: every email-template document has the same section headings
(Template A to D), every call-pitch script the same parts, every one-pager the same sections. This reads those headings straight
from the vector store's payload and writes the answer from them: complete, the same every time, and no model call.

Nothing here is invented: every name in the answer is a section heading of a document in the library. Any failure to read the
library returns None, and the caller falls back to an ordinary library lookup.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

# kind -> (doc_type in the library, what a document is called, what to say it holds, what to offer next)
KINDS: Dict[str, Tuple[str, str, str, str]] = {
    "EMAIL": ("email-templates", "email-template document", "these email types",
              "I can draft one for a company you name. Tell me the email type, the industry and who it is for."),
    "PITCH": ("call-pitch-script", "call pitch script", "these parts",
              "Tell me an industry and I will walk you through its script, or I can draft a pitch from a use case."),
    "ONE_PAGER": ("one-pager", "one-pager", "these sections",
                  "Tell me an industry and I will summarise its one-pager, or I can make a one-page brief from a use case."),
}

_cache: Dict[str, List[Dict[str, Any]]] = {}


def reset_cache() -> None:
    _cache.clear()
    # Also invalidate the dynamic industry list so the next query re-reads Qdrant.
    try:
        from src.retrieval.industry_loader import reset_cache as _reset_industries
        _reset_industries()
    except Exception:
        pass


def sections_of(doc_type: str) -> List[Dict[str, Any]]:
    """Every chunk of the given document type as {document_id, document_title, industry, section, order}, from the library."""
    if doc_type not in _cache:
        from src.retrieval.qdrant_retriever import scroll_qdrant_by_metadata
        rows = []
        for hit in scroll_qdrant_by_metadata({"doc_type": doc_type}, limit=2000):
            p = hit.get("payload") or {}
            # The part's name is the top-level heading (an objection under "Objection Handling" is part of Objection Handling);
            # chunk_index is the position inside its own document.
            rows.append({"document_id": p.get("document_id", ""), "document_title": p.get("document_title", ""),
                         "industry": p.get("industry", ""), "section": p.get("section_heading_original") or p.get("section", ""),
                         "order": p.get("chunk_index")})
        _cache[doc_type] = rows
    return _cache[doc_type]


def _key(heading: str) -> str:
    """The same heading spelt slightly differently in different documents ('Event/Webinar' / 'Event / Webinar') is one heading."""
    base = re.sub(r"\s*\(.*$", "", heading or "")                    # a trailing parenthetical names the audience, not the part
    return re.sub(r"[\s/]+", " ", base).strip().lower()


def describe(kind: str, rows: List[Dict[str, Any]]) -> Optional[str]:
    """The answer for a kind, built from the library's own headings; None when there is too little to say anything useful."""
    spec = KINDS.get(kind)
    documents = {r["document_id"] for r in rows if r.get("document_id")}
    if not spec or not documents:
        return None
    doc_type, noun, holds, offer = spec
    industries = sorted({r["industry"] for r in rows if r.get("industry")})

    seen_in: Dict[str, set] = {}
    shown: Dict[str, Dict[str, int]] = {}
    positions: Dict[str, List[float]] = {}
    for r in rows:
        heading = " ".join((r.get("section") or "").split())
        if not heading:
            continue
        k = _key(heading)
        seen_in.setdefault(k, set()).add(r["document_id"])
        shown.setdefault(k, {}).setdefault(heading, 0)
        shown[k][heading] += 1
        if isinstance(r.get("order"), (int, float)):
            positions.setdefault(k, []).append(float(r["order"]))

    need = max(2, math.ceil(len(documents) / 2)) if len(documents) > 1 else 1      # shared by at least half of the documents
    common = [k for k, docs in seen_in.items() if len(docs) >= need]
    if not common:
        return None
    # The order the documents themselves use: by each heading's typical position inside its document.
    common.sort(key=lambda k: (sum(positions[k]) / len(positions[k]) if positions.get(k) else 1e9, k))
    lines = []
    for k in common:
        name = max(shown[k].items(), key=lambda kv: (kv[1], -len(kv[0])))[0]       # the spelling most documents use
        lines.append(f"- **{re.sub(chr(92) + 's*[(].*$', '', name).strip() or name}**")

    where = f" for {len(industries)} industries" if len(industries) > 1 else ""
    names = f" ({', '.join(industries)})" if 1 < len(industries) <= 12 else ""
    text = f"The Econz library has {noun}s{where}{names}. Each one has {holds}:\n\n" + "\n".join(lines)
    return f"{text}\n\n{offer}"


def answer_for(kind: str) -> Optional[str]:
    """The catalog answer for a kind of material the library holds, or None (unknown kind, empty or unreadable library)."""
    spec = KINDS.get(kind)
    if not spec:
        return None
    try:
        return describe(kind, sections_of(spec[0]))
    except Exception as exc:                                   # the library not being readable must never break a question
        print(f"[library_catalog] could not read the library ({type(exc).__name__}: {str(exc)[:100]}); using a library lookup")
        return None
