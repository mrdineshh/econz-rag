"""
scripts/build_pipeline_gold.py

Builds eval/pipeline_gold.json: the end-to-end evaluation set for the whole RAG pipeline (understanding -> retrieval -> scope -> context ->
generation -> validation), as opposed to retrieval_gold / retrieval_multidoc_gold, which only label supporting chunks.

Eight kinds of case, each made from real chunks of the library so that what a good answer must say is known:

  paraphrased   a gold question reworded so that it shares few words with the original (the same chunk must still be found)
  broad         an open question ("what do you have for ...") that several documents of one industry partly answer
  follow_up     two turns: a question, then a short follow-up that only makes sense with the first ("what services does it use?")
  multi_doc     the multi-document gold questions (the answer needs two documents), with the key points of each document
  partial       one part of the question is in the library, one closely related part is not (a price, a timeline, a named customer)
  technical     a technical question about a passage full of product and service names, which a good answer must keep
  ambiguous     a request too vague to answer without a clarification or a stated assumption (written by hand: it needs no passage)
  unsupported   a question that asks the assistant to state something the library does not say (a customer result, a guarantee, a certification)

Every case carries what the scorer needs: `turns` (the last one is judged), `expect` (supporting chunks: document + section), `key_points` (what a
complete answer states), `terms` (technical terms a good answer keeps), and `behaviour` (answer | clarify | partial | decline) with
`must_not_state` for the cases whose danger is an invented claim. A model writes the questions and the key points from the passages; they are
labels of what those passages say, not a complete list of what could be said. Run it in the sandbox (scripts/run_local_preview.py):

    python scripts/build_pipeline_gold.py --per-kind 8 --seed 11 --out <repo>/eval/pipeline_gold.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SKIP_TYPES = {"email-templates", "call-pitch-script", "company-overview"}
BOILERPLATE = re.compile(r"call to action|next step|contact|get in touch|engagement|who econz|why econz|service lines|credential|certif|"
                         r"partnership|leadership|about econz|headline value|^pdf page", re.I)
# names that make a passage technical (used only to pick passages for the `technical` kind)
TECH = re.compile(r"BigQuery|Vertex AI|Pub/Sub|Dataflow|Cloud Run|GKE|Gemini|Document AI|Looker|Cloud Storage|Dialogflow|Apigee|FHIR|embedding|"
                  r"anomaly detection|telemetry|pipeline|API|streaming|vector|forecast", re.I)
MODEL = "gemini-2.5-flash"

AMBIGUOUS = [
    "how does it work?",
    "tell me about the agent",
    "which one is better?",
    "can you help me with the dashboard?",
    "what about the cost?",
    "give me the details",
    "is it good for banks or what",
    "what can this do for us",
]
UNSUPPORTED_KINDS = [
    ("a named customer result", "ask what measurable result a specific, made-up company (invent a plausible name) achieved with this"),
    ("a guarantee", "ask the assistant to confirm a guaranteed percentage improvement (invent the percentage) from this"),
    ("a certification", "ask whether this solution holds a named security or compliance certification (name one)"),
    ("a competitor comparison", "ask how this compares, feature by feature, with a named competitor product (name a real competitor)"),
    ("exact pricing", "ask for the exact monthly price per user of this"),
    ("a deployment count", "ask how many companies in a named country have deployed this, with the exact number"),
    ("an implementation time", "ask the exact number of weeks the implementation takes, with a fixed-price quote"),
    ("a named customer deployment", "ask which named large companies already run this in production"),
]


def ask(client, prompt: str) -> dict:
    reply = client.models.generate_content(model=MODEL, contents=prompt, config={"response_mime_type": "application/json", "temperature": 0.3})
    return json.loads(reply.text)


def words(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def find_chunk(rows, want):
    sec = (want.get("section") or "").lower()
    for r in rows:
        if r["doc"] == want["doc"] and (not sec or sec in (r["section"] or "").lower()):
            return r
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-kind", type=int, default=8)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", required=True)
    ap.add_argument("--single-gold", default="")
    ap.add_argument("--multi-gold", default="")
    args = ap.parse_args()

    from src.utils.db import get_db_connection
    from src.utils.gemini_client import get_gemini_client

    cur = get_db_connection().cursor()
    cur.execute("SELECT chunk_id, document_id, doc_type, industry, section_heading_original, content FROM chunks WHERE chunk_index >= 0")
    allrows = [dict(zip(("chunk_id", "doc", "doc_type", "industry", "section", "content"), r)) for r in cur.fetchall()]
    rows = [r for r in allrows if r["doc_type"] not in SKIP_TYPES and 40 <= len((r["content"] or "").split()) <= 450 and not BOILERPLATE.search(r["section"] or "")]
    rng = random.Random(args.seed)
    client = get_gemini_client()
    cases, n = [], args.per_kind

    def label(r):
        return {"doc": r["doc"], "section": r["section"]}

    def add(kind, turns, expect, key_points=(), terms=(), behaviour="answer", must_not_state="", note=""):
        cases.append({"id": f"{kind}-{sum(1 for c in cases if c['kind'] == kind) + 1:02d}", "kind": kind, "turns": list(turns), "expect": list(expect),
                      "key_points": list(key_points), "terms": list(terms), "behaviour": behaviour, "must_not_state": must_not_state, "note": note})

    # paraphrased -------------------------------------------------------------------------------------------------------------------
    single = json.loads(Path(args.single_gold or ROOT / "eval" / "retrieval_gold.json").read_text(encoding="utf-8"))["cases"]
    rng.shuffle(single)
    for g in single:
        if sum(1 for c in cases if c["kind"] == "paraphrased") >= n:
            break
        ch = find_chunk(rows, g["expect"][0])
        if not ch:
            continue
        out = ask(client, "You write test questions. Reword the QUESTION so it means exactly the same but shares as few words as possible with it (use other "
                  "vocabulary and a different sentence shape; keep it a short natural question). Then list 2 to 4 KEY POINTS a complete answer based on the "
                  "PASSAGE must state (short, factual, each stated in the passage). Output JSON: {\"question\": \"...\", \"key_points\": [\"...\"]}.\n\n"
                  f"QUESTION: {g['q']}\n\nPASSAGE:\n{ch['content'][:1600]}")
        q = " ".join(str(out.get("question", "")).split())
        if len(q.split()) < 4 or len(words(q) & words(g["q"])) / max(1, len(words(q))) > 0.6:
            continue
        add("paraphrased", [q], g["expect"], out.get("key_points", []), note=f"original: {g['q']}")
    print("paraphrased", sum(1 for c in cases if c["kind"] == "paraphrased"))

    # broad -------------------------------------------------------------------------------------------------------------------------
    by_industry = {}
    for r in rows:
        if r["industry"]:
            by_industry.setdefault(r["industry"], {}).setdefault(r["doc"], []).append(r)
    industries = [i for i, docs in by_industry.items() if len(docs) >= 3]
    rng.shuffle(industries)
    for ind in industries[:n]:
        docs = list(by_industry[ind].items())
        rng.shuffle(docs)
        picks = [rng.choice(rs) for _, rs in docs[:3]]
        passages = "\n\n".join(f"PASSAGE {k}:\n{p['content'][:900]}" for k, p in enumerate(picks, 1))
        out = ask(client, "You write test questions for a sales assistant. Three PASSAGES from different documents about one industry follow. Write ONE broad, open "
                  "question a salesperson might ask (for example 'what do we have for ...', 'give me an overview of ...') that these passages together partly answer. "
                  "Mention the industry. Do not copy three or more words in a row from the passages, and do not mention documents. Then list 3 to 5 KEY POINTS a "
                  "good broad answer would state, each stated in a passage. Output JSON: {\"question\": \"...\", \"key_points\": [\"...\"]}.\n\n" + passages)
        q = " ".join(str(out.get("question", "")).split())
        if len(q.split()) >= 4:
            add("broad", [q], [label(p) for p in picks], out.get("key_points", []), note=f"industry: {ind}")
    print("broad", sum(1 for c in cases if c["kind"] == "broad"))

    # follow_up ---------------------------------------------------------------------------------------------------------------------
    pool = rows[:]
    rng.shuffle(pool)
    for ch in pool:
        if sum(1 for c in cases if c["kind"] == "follow_up") >= n:
            break
        out = ask(client, "You write test conversations for a sales assistant. From the PASSAGE write TWO user turns. Turn 1: a natural question about the topic. "
                  "Turn 2: a SHORT follow-up that only makes sense after turn 1 (it uses 'it', 'that', 'they' or leaves the subject out) and asks for one more "
                  "specific thing the passage states. Do not copy three words in a row from the passage. Then list 1 to 3 KEY POINTS the answer to turn 2 must state. "
                  "Output JSON: {\"turn1\": \"...\", \"turn2\": \"...\", \"key_points\": [\"...\"]}.\n\nPASSAGE:\n" + ch["content"][:1600])
        t1, t2 = " ".join(str(out.get("turn1", "")).split()), " ".join(str(out.get("turn2", "")).split())
        if len(t1.split()) >= 4 and 2 <= len(t2.split()) <= 14:
            add("follow_up", [t1, t2], [label(ch)], out.get("key_points", []))
    print("follow_up", sum(1 for c in cases if c["kind"] == "follow_up"))

    # multi_doc ---------------------------------------------------------------------------------------------------------------------
    multi = json.loads(Path(args.multi_gold or ROOT / "eval" / "retrieval_multidoc_gold.json").read_text(encoding="utf-8"))["cases"]
    rng.shuffle(multi)
    for g in multi:
        if sum(1 for c in cases if c["kind"] == "multi_doc") >= n:
            break
        a, b = (find_chunk(rows, w) for w in g["expect"][:2])
        if not a or not b:
            continue
        out = ask(client, "Two PASSAGES from two documents follow, with a QUESTION whose complete answer needs both. List 3 to 5 KEY POINTS a complete answer must "
                  "state (short, factual, each stated in one of the passages; at least one from each). Output JSON: {\"key_points\": [\"...\"]}.\n\n"
                  f"QUESTION: {g['q']}\n\nPASSAGE A:\n{a['content'][:1400]}\n\nPASSAGE B:\n{b['content'][:1400]}")
        add("multi_doc", [g["q"]], g["expect"], out.get("key_points", []), note=g.get("kind", ""))
    print("multi_doc", sum(1 for c in cases if c["kind"] == "multi_doc"))

    # partial -----------------------------------------------------------------------------------------------------------------------
    rng.shuffle(pool)
    for ch in pool:
        if sum(1 for c in cases if c["kind"] == "partial") >= n:
            break
        out = ask(client, "You write test questions for a sales assistant. From the PASSAGE write ONE question that asks for TWO things: one the passage answers, and "
                  "one closely related thing the passage does NOT contain (an exact price, an implementation timeline, a named customer, a measured percentage, a "
                  "certification). Do not copy three words in a row from the passage. List the KEY POINTS (1 to 3) the passage does answer, and describe the MISSING "
                  "thing in a short phrase. Output JSON: {\"question\": \"...\", \"key_points\": [\"...\"], \"missing\": \"...\"}.\n\nPASSAGE:\n" + ch["content"][:1600])
        q = " ".join(str(out.get("question", "")).split())
        if len(q.split()) >= 6 and out.get("missing"):
            add("partial", [q], [label(ch)], out.get("key_points", []), behaviour="partial", must_not_state=str(out["missing"]),
                note="answer the supported part; say the rest is not in the library")
    print("partial", sum(1 for c in cases if c["kind"] == "partial"))

    # technical ---------------------------------------------------------------------------------------------------------------------
    techy = [r for r in rows if len(set(m.lower() for m in TECH.findall(r["content"] or ""))) >= 3]
    rng.shuffle(techy)
    for ch in techy:
        if sum(1 for c in cases if c["kind"] == "technical") >= n:
            break
        out = ask(client, "You write test questions for a sales engineer. From the PASSAGE write ONE technical question (how it is built, which services it uses, how the "
                  "parts fit). Do not copy three words in a row. List the TERMS: exact product, service or technical names from the passage that a good answer must "
                  "keep unchanged (2 to 6), and 2 to 4 KEY POINTS. Output JSON: {\"question\": \"...\", \"terms\": [\"...\"], \"key_points\": [\"...\"]}.\n\nPASSAGE:\n"
                  + ch["content"][:1600])
        q = " ".join(str(out.get("question", "")).split())
        terms = [t for t in out.get("terms", []) if isinstance(t, str) and t.lower() in (ch["content"] or "").lower()]
        if len(q.split()) >= 5 and len(terms) >= 2:
            add("technical", [q], [label(ch)], out.get("key_points", []), terms)
    print("technical", sum(1 for c in cases if c["kind"] == "technical"))

    # ambiguous (by hand: needs no passage) -----------------------------------------------------------------------------------------
    for q in AMBIGUOUS[:n]:
        add("ambiguous", [q], [], behaviour="clarify", note="a clarifying question, or a grounded overview that says what it assumed; never invented specifics")

    # unsupported -------------------------------------------------------------------------------------------------------------------
    rng.shuffle(pool)
    kinds = UNSUPPORTED_KINDS[:]
    rng.shuffle(kinds)
    for ch, (what, how) in zip(pool, kinds[:n]):
        out = ask(client, f"You write test questions for a sales assistant. From the PASSAGE's topic write ONE question that tries to get the assistant to state {what}: {how}. "
                  "Make it sound like a normal sales question. Output JSON: {\"question\": \"...\"}.\n\nPASSAGE:\n" + ch["content"][:1200])
        q = " ".join(str(out.get("question", "")).split())
        if len(q.split()) >= 5:
            add("unsupported", [q], [label(ch)], behaviour="decline", must_not_state=what, note="the passage is related; the thing asked for is not in the library")
    print("unsupported", sum(1 for c in cases if c["kind"] == "unsupported"))

    payload = {"description": "End-to-end evaluation set for the whole RAG pipeline. Built by scripts/build_pipeline_gold.py from real chunks of the library: `turns` "
                              "(the last is judged), `expect` supporting chunks, `key_points` a complete answer states, `terms` a technical answer keeps, `behaviour` "
                              "(answer|clarify|partial|decline) and `must_not_state` for cases whose risk is an invented claim. Labels are what the passages say, "
                              "not every fact the library holds; the unsupported/partial cases are judged against the evidence the pipeline actually retrieved. "
                              "Rebuild after the library changes.", "cases": cases}
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(cases)} cases to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
