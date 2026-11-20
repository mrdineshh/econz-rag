# Release runbook: from a change to production

Nothing in this runbook deploys by itself. Every step that changes the live service needs a person to run it and approve it.

## 0. What a release must carry
Record these with every release (the evaluation report already holds them):
- application revision (Cloud Run revision name) and the code fingerprint (`python -m src.evaluation.run_metadata`)
- model names and settings, prompt fingerprint, evaluation-set hash (all in the `metadata` block of the report)
- knowledge-base version: Qdrant point count and embedding version (`knowledge_base` in the report)
- retrieval configuration (`HYBRID_SEARCH`, `RERANKER`, `RERANK_CANDIDATES`)

## 1. The pipeline
Development -> unit tests -> integration tests -> 47-case release gate -> real-library evaluation -> staging -> live smoke
test (the 12 steps plus the ingestion steps below) -> controlled production deployment -> monitoring.

| Step | Command | Passes when |
|---|---|---|
| Unit tests, offline and production settings | `scripts\release_check.ps1 -SkipGate -SkipFrontend` | 0 failures in both profiles |
| Frontend | `npm test` and `npm run build` in `frontend/` | 0 failures |
| Release gate | `python scripts\run_conversation_eval.py` (with `--library` when not on the production machine) | `RELEASE GATE: PASS`: critical 100%, overall >= 95%, every case run twice |
| Deploy check | `python scripts\check_release_gate.py` | a complete passing gate run on EXACTLY this code, less than 24 h old |
| Staging revision (no traffic) | `scripts\deploy_cloud_run.ps1 -NoTraffic` (checks the gate itself) | revision deployed, 0% traffic, health check `ok`, reachable at the `candidate---` URL the script prints |
| Live smoke test | the checklist below, on the candidate URL | every step as expected |
| Go live | the exact command the script prints (`gcloud run services update-traffic econz-rag-assistant --to-revisions=<new revision>=100 ...`) | traffic 100% on the new revision |
| Monitoring | Cloud Run logs: `[turn_trace]` lines (latency, model calls, tokens per turn), errors, 4xx/5xx | no error spike; p95 latency in line with the gate report |

The real-library evaluation must run against a production-equivalent snapshot. The local run uses a rebuild of the library (738
chunks from 43 PDFs and the 311 manifest chunks) and ignores metadata filters, so it is evidence, not proof: run the same gate
against the staging revision with the production knowledge base before going live.

## 2. The 12-step live smoke test (sign in as a normal user, then as the administrator)
1. Sign in; the page loads with no error; sign out and in again.
2. `[QA] tell me about fraud detection use cases for banks`: library answer with sources, no "Generated" label, name + one line per item, ends with a specific question.
3. `[QA] A space tourism company wants to plan orbital launch schedules with AI.`: labelled ideas or "contact the administrator", never delivered work.
4. New chat: ask to find a relevant use case, then paste the DCGC programme text: not refused, no summary of your own text.
5. `[QA] make a presentation for a space tourism company on launch scheduling with AI`: refused with the "ask for ideas first" message, no deck.
6. Attach a small file and ask for a use case: the file is used; "make it shorter" keeps using it.
7. `[QA] give me some use cases for the hospital industry`, then `more details on <one item>`: no "Generated" label on the detail.
8. Thumbs-down an answer and write what you expected (a few words about something the library covers). Ask a similar question a minute later: the answer follows it. Write an expectation the library does not hold: it appears in Use case requests as "Rated an answer not useful" (the Answer reviews screen was removed from the menu; the stored ratings and the review routes remain). `FEEDBACK_LEARNING=false` switches this off.
9. Report a bug with a screenshot; it appears in Bugs with the image.
10. Requests lists the uncovered topics once each.
11. Reload mid-conversation: history returns; phone-width layout works.
12. Note any answer over 20 s, any error or toast. Compare latency with the gate report.
Add `[QA]` to every test message so the rows can be found and removed afterwards.

Knowledge ingestion (administrator only; run once per release that touches it):
13. Context panel -> Administrator -> Knowledge ingestion opens; the industries list shows the bucket's folders.
14. Attach a small Markdown file WITH a header: it is stored under `sources/<industry>/` (check in the bucket), with no change to its bytes.
15. Attach one with NO header: the panel asks for the details with suggestions; after confirming, the stored file starts with the header you confirmed and the panel lists what was added.
16. Attach a PDF: refused with "Only Markdown". Attach the same name again: refused unless "Replace" is ticked.
17. Press Ingest all: status shows Running; when it ends a toast and a badge appear; the result card names the new file and chunk counts. (The FIRST run from a new service lists every existing file as new: nothing is re-embedded for unchanged content.)
18. Press Make live, then ask a question about the new file's content: it is answered from it. Roll back: the question is no longer answered from it.
19. Restart check (optional): after Make live, deploy any new revision; the ingested content is still answered (the live index is read back from the bucket at start-up).

## 3. Rollback
The deploy script prints the revision that was live before it ran, as a ready-to-use command. Keep that revision until the new one has run cleanly for a day:
`gcloud run services update-traffic econz-rag-assistant --to-revisions=<previous revision>=100 --region=asia-south1 --project=testing-vaishnavi`
Database changes made by a release are additive (new columns / tables only, created on first use: for example `ingestion_runs`), so a rollback never needs a data change.
An index made live from the admin panel is NOT part of a revision: it is recorded in the bucket (`ingestion/current_index.json`) and every revision that has this feature loads it at start-up. Rolling the revision back does not undo it; use "Roll back" in the Knowledge ingestion panel. If a new image carries a rebuilt index you want to take effect, roll the panel back to the image index first (the recorded index otherwise wins).

## 3b. Settings the deploy script sets
- `RERANKER` (default `vertex`, parameter `-Reranker`): the deploy replaces ALL environment settings, so anything set by hand is lost. The script lists what it would remove and waits 8 seconds before continuing. `roles/discoveryengine.viewer` is granted to the service account for `vertex`.
- CPU is THROTTLED by default (the cheaper setting, chosen by the owner); an ingestion from the panel still completes (about 3 minutes). `-AlwaysCpu` keeps the CPU allocated all the time and costs more (roughly $40-70 a month at list prices).
- `-Promote` deploys with no traffic, checks the new revision is ready and answers requests, then moves 100% of the traffic to it and removes every tag (a tagged revision stays warm and billed). `-SkipGateCheck` skips the release-gate check and prints a warning: use it only for a change that does not touch how answers are written, and record why.
- Daily allowance per user (counted by India-time calendar day, stored in the database table `deliverable_usage`): `DELIVERABLE_PPT_PER_DAY` (default 5 new presentations), `DELIVERABLE_DOC_PER_DAY` (default 3 new documents), `DELIVERABLE_REVISIONS_PER_ITEM` (default 10 revisions or regenerations of one item a day); 0 switches a limit off. The same request again, a chat edit of the deck just made and the Revise / Regenerate buttons are free (revisions are capped per item); a failed build gives its slot back. The deploy script replaces all environment settings, so a value set by hand is lost: put any change in the script. Smoke test: make 5 decks, the 6th is refused with the "resets at midnight" message and no model call is spent; `GET /api/deliverable/usage` shows what is left.
- Attached material the library has nothing close to: the administrator's Use case requests inbox shows a short brief of it (written by the utility model; the file text is NOT stored) with the file names. A person can choose "Send this to the team as a proposed new case": only then is the text kept, for 15 days whether or not the use case is added (`RETENTION_DAYS` in `src/storage/request_store.py`), deleted whenever the inbox is read after that; the brief and request stay.
- When the administrator makes an ingested index live, users are told which use cases are new (name and industry): a toast on opening the app, and "New in the library" (last 15 days) in the Context panel; one that matches something they asked for says so. The FIRST run from a new service announces nothing (it lists every existing file as new). Rolling back removes that run's notices. Smoke test: ingest and make live a new file, then sign in as a normal user.
- The image carries `scripts/` (the ingestion command). `artifacts/` and `eval/` are not uploaded.

## 4. Things this runbook does NOT do
It does not deploy, change infrastructure, touch the knowledge base or production data, or switch accounts. Those need an explicit decision each time.
The gate cannot catch a defect in a path no case covers: add a case (see `eval/review_candidates/README.md`) whenever a real answer disappoints.
