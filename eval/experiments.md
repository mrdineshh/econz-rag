# Cost and speed experiments (Phase 6)

All runs: `scripts/run_conversation_eval.py` against the real-library rebuild (738 chunks, 93 documents, real Gemini models),
26 cases x 2 runs unless stated. "Baseline" = revision 39f79fd. Tokens are as reported by the API; a large share of input
tokens is served from the provider's cache and billed lower (see `tokens_in_cached` in the reports). Latency was measured with
other runs sometimes in parallel, so differences of about 10% are within run-to-run noise.

| Run | Change | Gate | Calls/turn | Input tok/turn | Output tok/turn | Seconds/turn |
|---|---|---|---|---|---|---|
| Baseline | none | PASS 52/52 (critical 16/16) | 3.14 | 8,873 | 1,236 | 11.1 |
| E1 | list chunks 600 chars, budget 24,000 (12 list cases) | 24/24 | -4% | -18% | -15% | n/a |
| E3 | one ideas reviewer instead of three (8 ideas cases x 3) | 24/24 (critical 9/9) | -10% | -5% | -17% | n/a |
| E6 | list 900/36,000 + one reviewer | PASS 52/52 | -6% | -6% | -9% | +8% (noise) |
| **E8** | **E6 as the new defaults** | **PASS 52/52 (critical 16/16)** | **-9%** | **-9%** | **-12%** | **-4%** |
| E7 | E8 + `gemini-3.1-flash-lite` for the small calls | 51/52, one flaky major case | -3% | -3% | -11% | -7% |

## Reranker experiments (retrieval only)
`scripts/run_eval.py` on `eval/retrieval_gold.json`, 39 cases, local Qdrant index, hybrid search on. MRR = how high the correct
chunk ranks; recall@8 = it is in the top 8. Single runs (the reranker call is at temperature 0); differences under about 0.02 MRR
are within what one case can change.

| Setting | recall@8 | MRR | ms/query |
|---|---|---|---|
| Hybrid fusion order (the default, `RERANKER=none`) | 1.000 | 0.790 | 1,298 |
| Vector only (`HYBRID_SEARCH=false`) | 0.949 | 0.797 | 1,210 |
| LLM reranker, 12 candidates x 260 chars (the old setting) | 0.974 | 0.825 | 2,637 |
| **LLM reranker, 12 x 600 chars** | **1.000** | **0.918** | 2,564 |
| LLM reranker, 12 x 1000 chars | 1.000 | 0.893 | 2,620 |
| LLM reranker, 20 x 600 chars | 0.974 | 0.912 | 2,693 |
| LLM reranker, 8 x 600 chars | 1.000 | 0.905 | 2,409 |
| LLM reranker, 12 x 600, blended with fusion order (k=5) | 1.000 | 0.875 | 2,703 |
| LLM reranker, 12 x 600, skip the call when the leader is >= 1.15x the next | 1.000 | 0.918 | 2,344 (4 of 39 skipped) |
| same, skip at >= 1.05x | 1.000 | 0.863 | 2,030 (13 of 39 skipped) |

Google Ranking API (`RERANKER=vertex`, Discovery Engine `rank`, project testing-vaishnavi, global endpoint; calls from this machine,
0 fallbacks in every run). Direct timing, one client, 12 records of 600 characters: fast model 161 ms median, default model 321 ms.

| Setting | recall@8 | MRR | ms/query |
|---|---|---|---|
| fast, 12 x 600 chars | 1.000 | 0.889 | 1,317 |
| default, 12 x 600 chars | 1.000 | 0.889 | 1,584 |
| fast, 12 x 1500 | 1.000 | 0.902 | 1,293 |
| fast, 20 x 600 | 1.000 | 0.884 | 1,274 |
| fast, 20 x 1500 | 1.000 | 0.897 | 1,345 |
| fast, 30 x 1000 | 1.000 | 0.874 | 1,317 |
| fast, 12 x 3000 | 1.000 | 0.908 | 1,307 |
| default, 12 x 1500 | 1.000 | 0.914 | 1,485 |
| **fast, 8 x 1500 (the defaults)** | **1.000** | **0.921** | **1,281 (1,350 on the confirming run)** |

The Ranking API ties the Gemini reranker on ranking (0.921 against 0.918) at no added search time (about 1.3 s with or without it,
against about 2.5 s for the Gemini reranker). The spread among these settings (0.87 to 0.92) is within what a few cases change.
Cost was not measured: the prices found were unverified (see the conversation notes); read the billing page after a trial.

Not measured: the local cross-encoder (`RERANKER=cross`): this development machine blocks the PyTorch DLL (Windows Application
Control), so it is unit-tested with a fake model only. The conversation gate has not been run with `RERANKER=llm`.

## Decisions
- **Adopted:** list chunks 900 chars / budget 36,000 (the 600/24,000 setting listed one or two fewer items in some lists);
  one ideas reviewer (three reviews gave no measurable consistency gain); small-talk shortcut (a bare "thanks" went from 1 model
  call, 3,326 tokens, 1.4 s to 0 calls); embedding batch cache and embedding timing.
- **Not adopted:** `gemini-3.1-flash-lite` for the small calls. One run sent the misspelt query "whats the use cases for helthcare
  indusrty" to the ideas path instead of the library answer, and that model showed no provider-side cache hits on the large
  understanding prompt (the current model serves ~91% of it from cache), so it is not clearly cheaper per call. Revisit with real
  prices (`GEMINI_PRICE_*` variables) and a repeat of the gate.
- **Dropped:** replacing the claim-labelling call (it never appears in the per-turn data) and skipping the model planner (about
  220 tokens per turn).
- **Findings:** `gemini-2.5-flash-lite` is no longer available to new keys; 3.x models reject a thinking budget (HTTP 400), so
  `thinking_kwargs(model)` now sends it only to 2.5 Flash models. The production model `gemini-2.5-flash` may be retired the same
  way: plan a migration and a gate run.
