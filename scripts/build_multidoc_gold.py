"""
scripts/build_multidoc_gold.py

Builds eval/retrieval_multidoc_gold.json: questions whose complete answer needs evidence from MORE THAN ONE document of the library, with the
chunks that carry that evidence as the labels.

The single-document gold set (eval/retrieval_gold.json) cannot show whether supporting evidence survives retrieval, selection and context
packing: its questions are answered by one chunk. These cases are made from real chunk PAIRS of the library:

  parallel       the same topic in two documents of different industries (for example lending in BFSI and in NBFC)
  complementary  one industry, one topic, two kinds of document (the use case, and the technical overview of how it is built)
  related        two documents of different industries that share a capability, found by nearest neighbour

A model writes ONE question that needs both passages (and copies no wording from them); the labels are the two chunks' document and section.
The labels are what the pair says, not a complete list of every chunk that could help: read recall as "were the known supporting chunks found",
not as precision. Run it in an environment that can read the library and call the models (scripts/run_local_preview.py's sandbox):

    python scripts/build_multidoc_gold.py --per-kind 12 --seed 7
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

OUT = ROOT / "eval" / "retrieval_multidoc_gold.json"
KINDS = ("parallel", "complementary", "related")
SKIP_TYPES = {"email-templates", "call-pitch-script", "company-overview"}          # templated text: its pairs are not questions anyone asks
# sections that are the same in every industry's documents (any of 15 would answer a question built on them), and page fragments with no topic
BOILERPLATE = re.compile(r"call to action|next step|contact|get in touch|engagement|who econz|why econz|service lines|credential|certif|"
                         r"partnership|leadership|about econz|headline value|^pdf page", re.I)
PROMPT = (
    "You write test questions for a sales assistant's search over a company library. You get two PASSAGES from two different documents. "
    "Write ONE question a salesperson might ask whose complete answer needs information from BOTH passages. Rules: do not copy any run of "
    "three or more words from the passages; do not mention document names, file names or 'passage'; mention an industry or product only if "
    "the question needs it; a normal, short, natural question. Output only JSON: {\"question\": \"...\"}."
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-kind", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    import numpy as np
    from src.generation import claim_verifier as cv
    from src.utils.db import get_db_connection
    from src.utils.gemini_client import get_gemini_client

    cur = get_db_connection().cursor()
    cur.execute("SELECT chunk_id, document_id, doc_type, industry, section_heading_original, content FROM chunks WHERE chunk_index >= 0")
    rows = [dict(zip(("chunk_id", "doc", "doc_type", "industry", "section", "content"), r)) for r in cur.fetchall()]
    rows = [r for r in rows if r["doc_type"] not in SKIP_TYPES and 40 <= len((r["content"] or "").split()) <= 450
            and not BOILERPLATE.search(r["section"] or "")]
    print(f"{len(rows)} eligible chunks in {len({r['doc'] for r in rows})} documents")

    vectors = np.array(cv.default_embedder([r["content"][:1500] for r in rows]), dtype="float32")
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    sims = vectors @ vectors.T
    rng = random.Random(args.seed)

    def candidates(kind: str):
        out = []
        for i, a in enumerate(rows):
            for j in range(i + 1, len(rows)):
                b = rows[j]
                if a["doc"] == b["doc"]:
                    continue
                s = float(sims[i, j])
                if kind == "parallel" and a["doc_type"] == b["doc_type"] and a["industry"] != b["industry"] and 0.80 <= s < 0.93:
                    out.append((s, a, b))
                elif kind == "complementary" and a["industry"] == b["industry"] and a["doc_type"] != b["doc_type"] and 0.68 <= s < 0.90:
                    out.append((s, a, b))
                elif kind == "related" and a["industry"] != b["industry"] and a["doc_type"] != b["doc_type"] and 0.72 <= s < 0.90:
                    out.append((s, a, b))
        rng.shuffle(out)
        return out

    client = get_gemini_client()
    cases, used_docs = [], set()
    for kind in KINDS:
        picked = 0
        for s, a, b in candidates(kind):
            key = frozenset((a["doc"], b["doc"]))
            if key in used_docs or picked >= args.per_kind:
                continue
            reply = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=f"{PROMPT}\n\nPASSAGE A:\n{a['content'][:1400]}\n\nPASSAGE B:\n{b['content'][:1400]}",
                config={"response_mime_type": "application/json", "temperature": 0.2})
            try:
                question = " ".join(str(json.loads(reply.text)["question"]).split())
            except Exception:
                continue
            if len(question.split()) < 4:
                continue
            used_docs.add(key)
            picked += 1
            cases.append({"id": f"{kind}-{picked:02d}", "kind": kind, "q": question, "similarity": round(s, 3),
                          "expect": [{"doc": a["doc"], "section": a["section"]}, {"doc": b["doc"], "section": b["section"]}]})
        print(f"{kind}: {picked} cases")

    payload = {"description": "Questions whose complete answer needs evidence from two or more documents. Built by scripts/build_multidoc_gold.py from real "
                              "chunk pairs of the library; `expect` lists the supporting chunks' document and section (a known set, not every chunk that "
                              "could help). Rebuild after the library changes.", "cases": cases}
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(cases)} cases to {args.out}")
    for c in cases[:6]:
        print(f"  [{c['kind']}] {c['q']}   <- {[e['doc'] + ' / ' + e['section'] for e in c['expect']]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
