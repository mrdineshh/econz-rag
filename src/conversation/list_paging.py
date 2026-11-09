"""
src/conversation/list_paging.py

A "list all the use cases" request can match dozens of documents. Writing every one of them in full
makes a very long, slow answer. So a complete list is paged: the first N documents are written in full
(N = cfg.LIST_PAGE_SIZE), the rest are listed by title, and the user can ask for the next page.

Nothing is hidden: every document is still named, and the order is remembered so "the next ones"
continues exactly where the last page stopped.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Iterable, List, Optional, Tuple


def document_order(items: Iterable[Any]) -> List[str]:
    """Document ids in the order they first appear (the retrieval order)."""
    seen: List[str] = []
    for item in items:
        did = getattr(item, "document_id", None)
        if did and did not in seen:
            seen.append(did)
    return seen


def plan_page(
    package: Any,
    page_size: int,
    *,
    offset: int = 0,
    order: Optional[List[str]] = None,
) -> Tuple[Any, Optional[Dict[str, Any]]]:
    """
    Choose the documents to write in full on this page.

    Returns (package_for_generation, paging). `paging` is None when the list is short enough to show
    whole (or paging is off), otherwise a dict the caller stores so the next page can continue:
      query, order (all document ids), offset, shown, total, next_offset (None on the last page),
      shown_docs.
    """
    if page_size <= 0 or package is None or not getattr(package, "items", None):
        return package, None

    current = document_order(package.items)
    if order:                                   # continuing: keep the first page's order, add anything new at the end
        known = [d for d in order if d in current]
        order = known + [d for d in current if d not in known]
    else:
        order = current
    total = len(order)
    if total <= page_size and offset == 0:
        return package, None

    page_docs = order[offset: offset + page_size]
    if not page_docs:                           # asked past the end: start again
        offset, page_docs = 0, order[:page_size]
    position = {d: n for n, d in enumerate(page_docs)}
    # the page reads in the list's own order, whatever order retrieval returned this time
    items = sorted((i for i in package.items if getattr(i, "document_id", None) in position),
                   key=lambda i: position[i.document_id])
    page = replace(package, items=items, final_count=len(items), candidate_count=len(items))

    nxt = offset + len(page_docs)
    return page, {
        "query": getattr(package, "query", ""),
        "order": order,
        "offset": offset,
        "shown": len(page_docs),
        "total": total,
        "next_offset": nxt if nxt < total else None,
        "shown_docs": page_docs,
    }


def paging_hint(paging: Optional[Dict[str, Any]]) -> str:
    """One line for the understanding model: what list is on screen and how much of it was shown."""
    if not paging or paging.get("next_offset") is None:
        return ""
    first, last = paging["offset"] + 1, paging["offset"] + paging["shown"]
    return (f"items {first}-{last} of {paging['total']} of the list \"{paging.get('query', '')}\"; "
            f"{paging['total'] - last} more not yet shown")


def paging_footer(paging: Dict[str, Any], titles: Dict[str, str], label: str = "items") -> str:
    """Markdown note appended to a paged list: where we are, the titles not yet shown, how to go on."""
    total, offset, shown = paging["total"], paging["offset"], paging["shown"]
    first, last = offset + 1, offset + shown
    shown_docs = set(paging.get("shown_docs") or [])
    rest = [d for d in paging["order"][last:] if d not in shown_docs]
    lines = [f"### Showing {first}–{last} of {total} {label}"]
    if paging.get("next_offset") is None:
        lines.append(f"That completes the list of {total} {label}.")
        return "\n".join(lines)
    lines.append(
        f"The other {len(rest)} are listed by title below. Ask me to continue to see the next "
        f"{min(shown, len(rest))} in full, or name one to see it in detail."
    )
    names = [titles.get(d, d) for d in rest if (titles.get(d) or d)]
    lines.extend(f"- {n}" for n in names[:30])
    if len(names) > 30:
        lines.append(f"- …and {len(names) - 30} more")
    return "\n".join(lines)
