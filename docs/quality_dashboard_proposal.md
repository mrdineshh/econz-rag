# Operational quality dashboard: proposal

A proposal only. Nothing here is built, and it must never show a number that is not read from real data.

## Where each number really comes from
| Dashboard item | Real source today | Gap |
|---|---|---|
| Evaluation pass rate, critical failures, consistency | latest `eval/runs/conversation_*.json` (`gate.totals`, `gate.by_severity`, `gate.failing`, `gate.flaky`) | reports live on the machine that ran the gate, not in the image: they must be stored somewhere the admin API can read (a table, or a Cloud Storage object written by the release script) |
| Real-library test results | the same report (`metadata.knowledge_base`) | needs a staging run against the production snapshot |
| Intent classification accuracy | `scripts/run_turn_reader_eval.py` (38 labelled messages) | not stored; add a JSON output step |
| Retrieval quality | `eval/retrieval_gold.json` + `scripts/run_eval.py` | not stored |
| Grounding and citation failures | `validation` block per turn in the report; production: answers with `UNSUPPORTED` claims | not counted in production yet |
| p50 / p95 latency, model calls, tokens | `[turn_trace]` log line per production turn; `gate.latency`, `gate.cost` offline | production percentiles need a log-based metric or a table of traces |
| User feedback trend | `/api/feedback` ratings (feedback_store) | already stored; needs a daily rollup |
| Reviewer resolution status | `answer_reviews.workflow` (`review_store.workflow_counts()`) | ready |
| Current revision, prompt fingerprint, active knowledge-base version | `K_REVISION`, `run_metadata.prompt_fingerprint()`, Qdrant point count | expose through one admin endpoint |
| Deployment status | `gcloud run services describe` (traffic split) | read from Cloud Run, not the app |

## Smallest useful first version (admin only, read-only)
1. `GET /api/admin/quality` returning: current revision and prompt fingerprint; workflow counts; open reviews by category; feedback up/down counts for 7 and 30 days; and the last stored gate report summary (verdict, clean rate, critical, flaky cases, latency and cost percentiles, date, revision it ran on).
2. One panel in the existing administration area showing those numbers with their dates, and "no data yet" where a source is empty. No hardcoded values, no estimated numbers.
3. The release script uploads the gate report summary when a gate passes, so the panel's evaluation figures are always from a real run.

## Not in the first version
Production latency percentiles (need a metric or table), retrieval-quality trends, and per-intent accuracy over time. They need the sources above to exist first.
