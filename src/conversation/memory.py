"""
src/conversation/memory.py

One conversation memory for every stage that needs to know what was said earlier.

Before, each stage kept its own window: 3 turns for understanding, 5 for chat, 2 for follow-up wording, 4 for drafting,
3 for the turn reader, each cut by characters. A long answer and a one-word "ok" counted the same, the start of a long
chat fell out of every window, and the same follow-up could be read differently at different stages.

This builds one text from three parts, newest information first when space runs out:
  1. PINNED FACTS  what the chat is about (industry, topic, the use case in focus, the deliverable made, the first request,
                   what the user last asked, details already given for an email). Read from what the pipeline already
                   stores; nothing is asked of the model and nothing is invented.
  2. EARLIER       one short line per older turn, so turn 1 can still be pointed at from turn 12.
  3. RECENT        the last few turns in full, answers cut at a sentence or item boundary, never mid-word.
The result stays inside a character budget (CONVERSATION_MEMORY_CHARS). Older turns shrink before they are dropped.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

_SENTENCE_END_RE = re.compile(r"[.!?:;](?=\s|$)")


def cut_at_boundary(text: str, limit: int) -> str:
    """`text` shortened to at most `limit` characters, ending at a sentence end or a space (with an ellipsis), never mid-word."""
    text = " ".join((text or "").split())
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    head = text[: max(1, limit - 1)]
    ends = [m.end() for m in _SENTENCE_END_RE.finditer(head)]
    if ends and ends[-1] >= limit * 0.5:          # a sentence end in the second half: keep whole sentences
        return head[: ends[-1]].rstrip() + " …"
    space = head.rfind(" ")
    return (head[:space] if space >= limit * 0.5 else head).rstrip(" ,;:-") + "…"


def _context(state: Any) -> Dict[str, Any]:
    ctx = (getattr(state, "metadata", None) or {}).get("context")
    return ctx if isinstance(ctx, dict) else {}


def pinned_facts(state: Any) -> List[str]:
    """What the conversation is about, one short line per fact. Empty when there is nothing to pin yet."""
    ctx = _context(state)
    turns = list(getattr(state, "turns", []) or [])
    facts: List[str] = []

    first = next((t for t in turns if (getattr(t, "user_query", "") or "").strip()), None)
    if first is not None and len(turns) > 3:        # only worth pinning once the start has left the recent turns
        facts.append(f"First request: {cut_at_boundary(first.user_query, 160)}")
    topic = ctx.get("topic") or getattr(state, "last_standalone_query", "") or ""
    if topic:
        facts.append(f"Current topic: {cut_at_boundary(topic, 200)}")
    if ctx.get("industry"):
        facts.append(f"Industry: {ctx['industry']}")
    selected = ctx.get("selected_item") or {}
    if isinstance(selected, dict) and selected.get("label"):
        facts.append(f"Item the user picked: {cut_at_boundary(selected['label'], 120)}")
    elif ctx.get("use_case"):
        facts.append(f"Use case in focus: {cut_at_boundary(ctx['use_case'], 120)}")
    elif ctx.get("list_items"):
        facts.append("Items shown in the last answer: " + "; ".join(f"{i}. {cut_at_boundary(x, 70)}" for i, x in enumerate(ctx["list_items"][:8], 1)))
    deliverable = ctx.get("deliverable") or {}
    if isinstance(deliverable, dict) and deliverable.get("types"):
        facts.append(f"Already made: {', '.join(str(t).lower() for t in deliverable['types'])}"
                     + (f" (about: {cut_at_boundary(deliverable['topic'], 100)})" if deliverable.get("topic") else ""))
    if ctx.get("last_instruction"):
        facts.append(f"Last thing asked: {cut_at_boundary(ctx['last_instruction'], 160)}")
    pending = getattr(state, "pending_email", None)
    if isinstance(pending, dict):
        known = {k: v for k, v in (pending.get("details") or {}).items() if v}
        facts.append("An email request is waiting for details" + (f"; already given: {cut_at_boundary(str(known), 160)}" if known else ""))
    return facts


def _answer_text(turn: Any, limit: int) -> str:
    from src.conversation.followup import assistant_text_of

    return cut_at_boundary(assistant_text_of(turn, 10 ** 6), limit)


def _is_chat(turn: Any) -> bool:
    return getattr(getattr(turn, "grounded_response", None), "intent", "") == "CHAT"


def _one_line(turn: Any) -> str:
    said = _answer_text(turn, 90)
    return f"- {cut_at_boundary(getattr(turn, 'user_query', ''), 90)}" + (f" → {said}" if said else "")


def conversation_memory(state: Any, *, budget_chars: int = 3000, recent_turns: int = 3, answer_chars: int = 700,
                        skip_chat: bool = True) -> str:
    """
    The memory text for a stage prompt, within `budget_chars`. Empty when there is no history.
    Pinned facts are kept first, then the recent turns (newest first, answers shortened until they fit), then
    one-line summaries of the older turns for whatever room is left.
    """
    turns = [t for t in (getattr(state, "turns", []) or []) if (getattr(t, "user_query", "") or "").strip()]
    if skip_chat:
        turns = [t for t in turns if not _is_chat(t)]
    if not turns:
        return ""

    parts_pinned = pinned_facts(state)
    pinned = ("What this conversation is about:\n" + "\n".join(f"- {f}" for f in parts_pinned)) if parts_pinned else ""
    room = max(0, budget_chars - len(pinned) - 40)

    recent = turns[-recent_turns:]
    older = turns[: len(turns) - len(recent)]

    # Older turns get a share of the room first (a quarter, up to one line each), so long recent answers shrink instead of
    # pushing every earlier turn out; whatever the earlier lines do not use goes back to the recent turns.
    earlier: List[str] = []
    reserve = min(room // 4, sum(len(_one_line(t)) + 1 for t in older)) if older else 0
    spare = reserve
    for turn in reversed(older):                     # nearest first, so the loss is at the far end
        line = _one_line(turn)
        if len(line) + 1 > spare:
            break
        earlier.append(line)
        spare -= len(line) + 1
    earlier.reverse()
    room -= reserve - spare

    # Recent turns: newest first, each answer given an equal share of what is left, never below a floor.
    blocks: List[str] = []
    for i, turn in enumerate(reversed(recent)):
        left = len(recent) - i
        share = max(160, min(answer_chars, (room // max(1, left)) - len(turn.user_query or "") - 24))
        said = _answer_text(turn, share) or ("(asked the user a question)" if getattr(getattr(turn, "resolved_query", None), "is_clarification_needed", False) else "")
        from src.conversation.followup import asked_line

        block = f"User: {cut_at_boundary(turn.user_query, 300)}\nAssistant: {said}".rstrip()
        if asked_line(turn):
            block += "\n" + cut_at_boundary(asked_line(turn), 200)
        if len(block) > room and blocks:
            break
        blocks.append(block)
        room -= len(block) + 1
    blocks.reverse()

    out: List[str] = []
    if pinned:
        out.append(pinned)
    if earlier:
        out.append("Earlier in the conversation:\n" + "\n".join(earlier))
    if blocks:
        out.append(("Most recent turns:\n" if (pinned or earlier) else "") + "\n".join(blocks))
    return "\n\n".join(out)
