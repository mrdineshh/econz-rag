import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieval.retriever import retrieve
from src.generation.pipeline import run_pipeline

def test_queries():
    queries = [
        # Query matching newly ingested Markdown files (BFSI, Healthcare, Manufacturing)
        "What specific AI and Google Cloud use cases does Econz have for BFSI and banking compliance?",
        "How does Econz help healthcare organizations with clinical documentation, HIPAA compliance and patient triage?",
        "What smart factory and predictive maintenance solutions does Econz offer for manufacturing?",
        # Query matching legacy PDF case studies
        "Tell me about Econz Google Workspace productivity enablement case study.",
    ]

    print("=" * 70)
    print("RUNNING RETRIEVAL VERIFICATION (Single Unified Collection)")
    print("=" * 70)

    for q in queries:
        print(f"\nQuery: {q}")
        r = retrieve(q, top_k=10, top_n=4)
        print(f"Retrieved {len(r.chunks)} chunks:")
        for i, c in enumerate(r.chunks, 1):
            score = c.get('rerank_score') or c.get('score', 0.0)
            print(f"  {i}. [{c.get('industry', 'N/A')}] {c.get('filename')} | type: {c.get('doc_type')} | score: {score:.3f}")

    print("\n" + "=" * 70)
    print("TESTING FULL RUN_PIPELINE ON NEW BFSI QUERY")
    print("=" * 70)
    res = run_pipeline("What are Econz AI fraud detection and banking compliance capabilities in BFSI?")
    print(f"Pipeline status verdict: {res.retrieval_verdict}")
    print(f"Related files returned: {len(res.related_files)}")
    for f in res.related_files:
        print(f" - {f.get('filename')} ({f.get('industry')})")
    out_text = res.output.get("raw_text", str(res.output)) if isinstance(res.output, dict) else str(res.output)
    print(f"Output preview (first 250 chars):\n{out_text[:250]}...")
    print("\nVerification complete!")

if __name__ == "__main__":
    test_queries()
