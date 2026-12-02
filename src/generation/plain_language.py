"""
src/generation/plain_language.py

The people using this assistant are sales people, not engineers. An answer's "Solution" must say how the solution HELPS the
customer's people, not how it works through cloud services ("Pub/Sub and Dataflow ingest device telemetry, Vertex AI flags
anomalies, BigQuery stores the history"). The prompt asks for this, but the library's own text is full of tool names and the
model copies it, so this is a guard in code:

  1. find the "Solution / Capability / How it works / What it takes" lines that still name cloud services or tools (or describe
     the plumbing: ingest, pipeline, telemetry);
  2. ask for ONE short rewrite of just those lines, in terms of what the customer's team sees and gets;
  3. accept a rewrite only if it keeps the label, adds no figure, names no tool and stays short; otherwise keep the original.

Only the text changes: the evidence level and the cited chunk ids of every line are untouched, so validation stays valid. It does
not run when the user asked how it works technically ("what is the architecture", "which services does it use").
It never raises: any failure leaves the answer exactly as it was.
"""
from __future__ import annotations

import json
import re
from typing import Any, List, Tuple

# Services and tools that explain the mechanism. (Econz offerings and products a salesperson knows, such as Gemini Enterprise,
# Workspace or Looker, are not in this list: they are what is being sold.)
TOOL_RE = re.compile(
    r"\b(pub\s*/\s*sub|dataflow|bigquery|big\s+query|vertex(?:\s+ai)?|cloud\s+(?:run|functions|storage|sql|spanner|composer|build|pub)|"
    r"gke|kubernetes|dataproc|bigtable|spanner|firestore|apigee|document\s+ai|vision\s+api|speech[- ]to[- ]text|natural\s+language\s+api|"
    r"automl|tensorflow|pytorch|dialogflow|data\s*fusion|dataplex|datastream|cloud\s+healthcare\s+api|healthcare\s+api|"
    r"embeddings?|vector\s+(?:search|database|store)|rag|llms?|apis?|etl|elt)\b", re.I)
# Describing the plumbing rather than the benefit. Two of these together count as "how it works".
MECHANISM_RE = re.compile(r"\b(ingest\w*|pipelines?|telemetry|data\s+streams?|streaming|orchestrat\w*|integrat\w+\s+with|architecture)\b", re.I)

# Describing the offering as an inventory item ("Econz has built...", "This solution is...") instead of selling what the customer gets.
INVENTORY_RE = re.compile(
    r"^\s*(?:econz\s+(?:has|have|offers?|provides?|built|delivers?|developed)|we\s+(?:have|offer|provide|built|developed)|"
    r"there\s+(?:is|are)\s+an?|"
    r"this\s+(?:use\s+case|solution|approach|offering|capability)\s+(?:is|are|has|involves|uses|provides|offers|helps|supports|enables|allows)|"
    r"the\s+(?:solution|platform|system|offering)\s+(?:is|are|has|involves|uses|provides|offers|helps|supports|enables|allows)|it\s+is\s+an?|"
    r"it\s+(?:helps|supports|provides|enables|allows|offers))\b", re.I)
# An Outcome line is only rewritten for this (never for tools or plumbing): "This approach supports earlier intervention" -> what the customer gets.
OUTCOME_RE = re.compile(r"^(Outcome)\s*:\s*", re.I)

LABEL_RE = re.compile(r"^(Solution|Capability|How it works|What it takes)\s*:\s*", re.I)
# Lines with any of these labels are about something else (the problem, the result, a scenario) and are left alone.
OTHER_LABEL_RE = re.compile(r"^(Challenge|Outcome|In practice|Note|Goal|Need|Idea|Next step|To validate)\s*:", re.I)

# The user asked for the mechanism, so the mechanism is the answer.
TECH_ASK_RE = re.compile(
    r"\b(technical(ly)?|architecture|architectural|tech\s*stack|technology\s+stack|how\s+(does|do|is|are)\s+(it|this|that|they)\s+(work|built|implemented)|"
    r"how\s+it\s+works|under\s+the\s+hood|which\s+(services|tools|technologies|products)|what\s+(services|tools|technologies)|"
    r"built\s+(on|with)|components?|implementation|integrat\w+|data\s+flow|pipeline\s+design)\b", re.I)

_SYSTEM = (
    "You rewrite lines of a sales answer for sales people with no technical background. Each line describes a solution. "
    "Rewrite it so it says what the solution does for the CUSTOMER'S PEOPLE: what they see, get, decide or no longer have to do. "
    "Rules: keep the same meaning and the same facts; add NO new fact, figure, claim or promise; name NO cloud service, tool, model, "
    "API or technology (no Pub/Sub, Dataflow, BigQuery, Vertex AI and the like); do not describe steps or how data moves; plain everyday words; "
    "one or two short sentences. Write it as a salesperson selling to the customer: about THEM and what they gain, present tense, "
    "starting from what their people can now do. Never open with 'Econz has/offers/provides', 'We have', 'This solution', "
    "'The platform' or 'There is a'; do not describe what exists, say what the customer gets. No hype words and no new claim. "
    "Keep the leading label (for example 'Solution:') exactly. "
    "Stay SPECIFIC: each line is tagged with its use case, and its Challenge or Outcome is given as context. Keep every business detail "
    "(who the people are, what is predicted, flagged, automated or summarised, which problem it removes) and take out only the tools and the "
    "mechanism. Never answer with a vague line such as 'your people get better insights'. If a line is only mechanism, say what that mechanism "
    "gives the people in this use case, using the use case name and the context. Do not copy the context into the line."
    'Output ONLY JSON: {"lines": ["...", "..."]} with one rewritten line per input line, in the same order.'
)
_NUMBER_RE = re.compile(r"\d[\d,.%]*")


def _context_of(section: Any, claim: Any, limit: int = 400) -> str:
    """The section's Challenge and Outcome lines (not the line being rewritten), so the rewrite can stay specific."""
    parts = [(c.text or "").strip() for c in section.claims
             if c is not claim and re.match(r"^(Challenge|Outcome)\s*:", (c.text or "").strip(), re.I)]
    return " ".join(parts)[:limit] or "(none)"


def is_technical_ask(query: str) -> bool:
    return bool(TECH_ASK_RE.search(query or ""))


def needs_plain_language(text: str, tools_only: bool = False) -> bool:
    """A Solution-type line, or a bullet with no label at all, that names tools or describes the plumbing.
    (A Challenge, Outcome or scenario line is left alone, and so is an empty one.) `tools_only` flags only named tools: it is used
    for a list of one-line use cases, where "ingesting data" is part of the description and not worth another model call."""
    text = (text or "").strip()
    if text and OUTCOME_RE.match(text):
        return bool(INVENTORY_RE.search(OUTCOME_RE.sub("", text, count=1)))     # an Outcome is judged on its voice only
    if not text or OTHER_LABEL_RE.match(text):
        return False
    body = LABEL_RE.sub("", text, count=1)
    return (bool(TOOL_RE.search(body)) or bool(INVENTORY_RE.search(body))
            or (not tools_only and bool(MECHANISM_RE.search(body))))


def _is_one_line_list(sections: List[Any]) -> bool:
    """No Challenge / Solution / Outcome layout anywhere: a list of use cases, a name and one line each."""
    return not any(re.match(r"^(Challenge|Solution|Outcome|Capability|How it works|What it takes|In practice)\s*:", (c.text or "").strip(), re.I)
                   for s in sections for c in s.claims)


def _own_label(text: str):
    """The label of a line this guard may rewrite (Solution-type, or Outcome), or None."""
    return LABEL_RE.match((text or "").strip()) or OUTCOME_RE.match((text or "").strip())


def _with_label(original: str, rewritten: str) -> str:
    """The rewrite with the original's label put back when the model left it off. A different label is left as it is (and rejected)."""
    m = _own_label(original)
    new = (rewritten or "").strip()
    if m and new and not LABEL_RE.match(new) and not OTHER_LABEL_RE.match(new):
        return f"{m.group(1)}: {new}"
    return new


def _acceptable(original: str, rewritten: str) -> bool:
    m = _own_label(original)
    if m:
        if not rewritten or not rewritten.strip().lower().startswith(m.group(1).lower() + ":"):
            return False                                   # a labelled line keeps its label
    elif not rewritten or LABEL_RE.match(rewritten.strip()) or OTHER_LABEL_RE.match(rewritten.strip()):
        return False                                       # an unlabelled bullet stays unlabelled
    body = re.sub(r"^\w[\w ]*\s*:\s*", "", rewritten.strip(), count=1) if m else rewritten.strip()
    if not body or len(body.split()) > 45 or TOOL_RE.search(body) or INVENTORY_RE.search(body):
        return False
    return set(_NUMBER_RE.findall(body)) <= set(_NUMBER_RE.findall(original))      # no figure that was not there


def plain_language_pass(sections: List[Any], query: str = "", technical: "bool | None" = None) -> int:
    """
    Rewrite flagged lines in place. Returns how many lines were rewritten (0 when nothing was flagged or anything went wrong).
    `technical` is the understood answer plan's verdict on whether the person wants the mechanism (True: nothing is rewritten). When it is
    None (no plan) the old wording check on the query decides.
    """
    from src.config import cfg
    if not cfg.PLAIN_LANGUAGE_GUARD or (technical if technical is not None else is_technical_ask(query)):
        return 0
    tools_only = _is_one_line_list(sections)
    found = [(s, c) for s in sections for c in s.claims if needs_plain_language(c.text, tools_only)]
    flagged = [c for _, c in found]
    if not flagged or len(flagged) > 12:
        return 0
    try:
        from src.utils.gemini_client import get_gemini_client, thinking_kwargs

        resp = get_gemini_client().models.generate_content(
            model=cfg.UTILITY_MODEL,
            contents="\n".join(f"{i + 1}. [use case: {getattr(s, 'label', '')}] {c.text.strip()}\n   context: {_context_of(s, c)}"
                               for i, (s, c) in enumerate(found)),
            config={"system_instruction": _SYSTEM, "response_mime_type": "application/json", "temperature": 0.0,
                    "http_options": {"timeout": 20000}, **thinking_kwargs(cfg.UTILITY_MODEL)},
        )
        lines = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", (resp.text or "").strip())).get("lines", [])
    except Exception as exc:
        print(f"[plain_language] rewrite skipped ({type(exc).__name__}: {str(exc)[:100]})")
        return 0
    if not isinstance(lines, list) or len(lines) != len(flagged):
        print("[plain_language] rewrite skipped (unexpected reply)")
        return 0
    changed = 0
    for claim, new in zip(flagged, lines):
        new = _with_label(claim.text, " ".join(str(new or "").split()))
        if _acceptable(claim.text, new):
            claim.text = new
            changed += 1
    if changed:
        print(f"[plain_language] {changed}/{len(flagged)} line(s) rewritten for a non-technical reader")
    return changed


def flagged_count(sections: List[Any]) -> Tuple[int, int]:
    """(lines flagged, lines in total): for reports and tests."""
    claims = [c for s in sections for c in s.claims]
    return sum(1 for c in claims if needs_plain_language(c.text)), len(claims)
