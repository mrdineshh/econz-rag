"""
src/retrieval/adaptive.py

Adaptive query expansion: search once; widen the search only if what came back is thin.

A fixed rule decides up front how many searches a question gets (the query plan: the person's own words, plus alternatives only when the
understanding step calls the question vague). That is a guess made before anything was found. This looks at what the first pass FOUND, using the
relevance selection the retrieval already produces for it:

  - nothing relevant enough was found, or
  - a part of a multi-part question has no relevant chunk, or
  - the best chunk is only weakly relevant (below ADAPTIVE_EXPAND_BELOW, measured on the relevance scorer's scale),

and only then runs a second pass with the searches the plan held in reserve (the understood need, its alternative phrasings and capabilities that the
first pass did not use), fused with the first pass's searches (so the second pass is a superset: it can only add candidates). A clear question that
finds good evidence is searched once and pays nothing. Both passes go through the same retrieval, so the same filters, published-only rule and
permissions apply, and the number of chunks that reach the answer is still the retrieval's own `top_n`: expansion widens the pool, not the answer.

The retrieval function is passed in, so the caller's own function (and its tests) stay in charge.
"""
from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional


def thin_reason(selection: Optional[Dict[str, Any]]) -> str:
    """Why the first pass is thin, or "" when it is not (or cannot be judged: no relevance selection ran)."""
    from src.config import cfg
    if not selection or selection.get("status") is None:
        return ""
    if selection.get("insufficient"):
        return "nothing relevant enough was found"
    if selection.get("uncovered_parts"):
        return "a part of the question has no relevant chunk: " + "; ".join(selection["uncovered_parts"])[:160]
    best = selection.get("best_relevance")
    if isinstance(best, (int, float)) and best < cfg.ADAPTIVE_EXPAND_BELOW:
        return f"the best chunk is only weakly relevant ({best} < {cfg.ADAPTIVE_EXPAND_BELOW})"
    return ""


def _expanded_plan(plan: Any, queries: List[str], extra: List[str]) -> Any:
    wider = copy.copy(plan)
    n = len(queries)
    weights = list(getattr(plan, "query_weights", None) or [])
    roles = list(getattr(plan, "query_roles", None) or [])
    extra_weights = list(getattr(plan, "expansion_weights", None) or [])
    wider.search_queries = list(queries) + list(extra)
    wider.query_weights = (weights + [0.0] * (n - len(weights)))[:n] + [
        (extra_weights[i] if i < len(extra_weights) else 0.5) for i in range(len(extra))]
    wider.query_roles = (roles + ["original"] * (n - len(roles)))[:n] + ["expansion"] * len(extra)
    return wider


def retrieve_adaptive(retrieve: Callable[..., Any], queries: List[str], plan: Any, **kwargs: Any) -> Any:
    """
    `retrieve(queries=..., plan=..., **kwargs)` once; again with the reserve searches if the first result is thin. Returns the better package and
    records what happened in `package.selection["adaptive"]`.
    """
    from src.config import cfg
    first = retrieve(queries=queries, plan=plan, **kwargs)
    reserve = [q for q in (getattr(plan, "expansion_queries", None) or []) if q and q not in queries]
    if not (cfg.ADAPTIVE_EXPANSION and reserve):
        return first
    selection = getattr(first, "selection", None) or {}
    reason = thin_reason(selection)
    if not reason:
        selection["adaptive"] = {"expanded": False}
        return first
    wider = _expanded_plan(plan, queries, reserve)
    try:
        second = retrieve(queries=wider.search_queries, plan=wider, **kwargs)
    except Exception as exc:  # noqa: BLE001 — the first pass is still a usable result
        print(f"[adaptive] the wider search failed ({type(exc).__name__}: {str(exc)[:120]}); keeping the first")
        selection["adaptive"] = {"expanded": False, "failed": True, "reason": reason}
        return first
    second_selection = getattr(second, "selection", None) or {}
    first_uncovered, second_uncovered = len(selection.get("uncovered_parts") or []), len(second_selection.get("uncovered_parts") or [])
    first_best, second_best = selection.get("best_relevance") or 0.0, second_selection.get("best_relevance") or 0.0
    better = second.final_count > 0 and (second_uncovered < first_uncovered or second_best >= first_best)
    chosen, other = (second, first) if better else (first, second)
    chosen.selection = {**(chosen.selection or {}), "adaptive": {
        "expanded": True, "used": "wider" if better else "first", "reason": reason, "queries_added": reserve,
        "first": {"best_relevance": first_best, "uncovered_parts": first_uncovered, "chunks": first.final_count},
        "wider": {"best_relevance": second_best, "uncovered_parts": second_uncovered, "chunks": second.final_count}}}
    # (the cost of both passes is the cost of the answer's retrieval)
    for field_name in ("retrieval_latency_ms", "reranking_latency_ms", "total_latency_ms"):
        setattr(chosen, field_name, round(getattr(chosen, field_name, 0.0) + getattr(other, field_name, 0.0), 2))
    print(f"[adaptive] first pass thin ({reason}); searched wider with {reserve}; used the {'wider' if better else 'first'} result")
    return chosen
