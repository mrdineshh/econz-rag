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
