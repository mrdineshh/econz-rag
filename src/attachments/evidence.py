"""
src/attachments/evidence.py

Attached material enters the pipeline as evidence items, exactly like retrieved library chunks, so the
existing citation, validation and rendering all work unchanged and the answer can cite the user's own file.
The items are marked doc_type "user-attachment" so the prompt can tell them apart from the Econz library.
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Iterable, List

from src.retrieval.retrieval_pipeline import EvidenceItem

ATTACHMENT_DOC_TYPE = "user-attachment"
ATTACHMENT_INDUSTRY = "user-supplied"
MAX_ATTACHMENTS = 5
MAX_TOTAL_CHARS = 60_000
_CHUNK_CHARS = 1800


PASTED_NAME = "Text you pasted"
PASTE_MIN_CHARS = 350
_PASTE_MIN_WORDS = 55
_CONDENSED_EDGE = 220


def is_pasted_material(message: str) -> bool:
    """A message long enough to be a document pasted in, not a question."""
    text = message or ""
    return len(text) >= PASTE_MIN_CHARS and len(text.split()) >= _PASTE_MIN_WORDS


def condensed_request(message: str) -> str:
    """The start and the end of a long message: where a request ("find a use case for this") usually sits."""
    text = " ".join((message or "").split())
    if len(text) <= 2 * _CONDENSED_EDGE:
        return text
    return f"{text[:_CONDENSED_EDGE].rstrip()} [...] {text[-_CONDENSED_EDGE:].lstrip()}"


_ASKS_FOR_DELIVERABLE_RE = re.compile(
    r"\b(make|create|draft|write|prepare|generate|build|produce|turn (?:this|it) into|convert (?:this|it) into|give me|i need|i want)\b"
    r"[^.?!\n]{0,40}?\b(deck|presentation|ppt|pptx|slides?|e-?mail|document|doc|one[- ]?pager|pitch|report|proposal|white ?paper)\b",
    re.I,
)


def asks_for_deliverable(message: str) -> bool:
    """
    Whether the person ASKS for a deck, email, document ... in their own words. Pasted material often contains these
    words ("here is a brief from a customer", "the proposal below"), which is not a request. Only a verb plus the
    thing ("make a deck", "draft an email") at the start or the end of the message counts.
    """
    text = " ".join((message or "").split())
    return bool(_ASKS_FOR_DELIVERABLE_RE.search(text[:_CONDENSED_EDGE] + " " + text[-_CONDENSED_EDGE:]))


def is_attachment(item) -> bool:
    return getattr(item, "doc_type", "") == ATTACHMENT_DOC_TYPE


def _split(text: str) -> List[str]:
    """Chunks of about _CHUNK_CHARS, cut at paragraph / line / sentence ends where possible."""
    chunks, rest = [], text.strip()
    while rest:
        if len(rest) <= _CHUNK_CHARS:
            chunks.append(rest)
            break
        window = rest[:_CHUNK_CHARS]
        cut = max(window.rfind("\n\n"), window.rfind("\n"), window.rfind(". "))
        cut = cut + 1 if cut > _CHUNK_CHARS // 2 else _CHUNK_CHARS
        chunks.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    return [c for c in chunks if c]


def attachments_to_items(attachments: Iterable) -> List[EvidenceItem]:
    """Evidence items for the attached files (objects or dicts with `name` and `text`), in order."""
    items: List[EvidenceItem] = []
    budget = MAX_TOTAL_CHARS
    for number, att in enumerate(list(attachments or [])[:MAX_ATTACHMENTS], start=1):
        name = (att.get("name") if isinstance(att, dict) else getattr(att, "name", "")) or f"Attachment {number}"
        text = (att.get("text") if isinstance(att, dict) else getattr(att, "text", "")) or ""
        text = text[:budget]
        if not text.strip():
            continue
        budget -= len(text)
        doc_id = f"ATT-{number}"
        for k, chunk in enumerate(_split(text), start=1):
            items.append(EvidenceItem(
                chunk_id=f"{doc_id}-{k}", document_id=doc_id, content=chunk,
                industry=ATTACHMENT_INDUSTRY, doc_type=ATTACHMENT_DOC_TYPE, chunk_type="attachment",
                document_title=name, section=f"Part {k}", section_heading_original=f"Part {k}",
                source_uri="", source_relative_path="", content_hash="", chunk_content_hash="",
                qdrant_score=1.0, rerank_score=None, retrieval_score=1.0, retrieval_rank=len(items) + 1,
            ))
        if budget <= 0:
            break
    return items


def attachment_digest(attachments: Iterable, limit: int = 1500) -> str:
    """The start of the attached material, for judging what the request is about."""
    parts = []
    for att in list(attachments or [])[:MAX_ATTACHMENTS]:
        name = att.get("name") if isinstance(att, dict) else getattr(att, "name", "")
        text = att.get("text") if isinstance(att, dict) else getattr(att, "text", "")
        parts.append(f"[{name}] {(text or '')[:limit]}")
    return "\n".join(parts)[: limit * 2]


def merge_attachments(evidence_pkg, attachment_items: List[EvidenceItem], library_doc_ids=None):
    """
    The evidence package with the attachment items first. `library_doc_ids` is the set of library
    documents to keep (those the scope gate found relevant); None keeps all of them, an empty set none.
    """
    library = [
        i for i in evidence_pkg.items
        if not is_attachment(i) and (library_doc_ids is None or i.document_id in library_doc_ids)
    ]
    merged = list(attachment_items) + library
    return replace(
        evidence_pkg,
        items=merged,
        final_count=len(merged),
        source_chunk_ids=[i.chunk_id for i in merged],
    )
