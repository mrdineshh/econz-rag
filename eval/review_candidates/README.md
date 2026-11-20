# Review candidates

Reviewer feedback becomes a regression test in four steps. Nothing a reviewer writes is added to the knowledge base.

1. In the admin panel (or the API) mark the answer correct / wrong with a note, then **triage** it:
   `POST /api/admin/reviews/{id}/triage` with a category (incorrect_retrieval, incorrect_query_interpretation,
   missing_conversation_context, unsupported_claims, incorrect_citations, poor_response_structure,
   deliverable_generation_failure, performance_issue, ui_issue, other), an assignee and what was done.
2. `GET /api/admin/reviews/{id}/test-candidate` returns a DRAFT evaluation case. Save it here as `review_{id}.json`.
   It has `needs_expectation: true`: write the `expect` block (what the right answer must contain and must not contain).
3. Move the completed case into `eval/conversation_gold.json` (a case with `needs_expectation` or a `TODO` in its `expect`
   is rejected by the gate), then `POST /api/admin/reviews/{id}/test-added` with the case id.
4. Run `python scripts/run_conversation_eval.py`. When the case passes, close the review with
   `POST /api/admin/reviews/{id}/close` naming the report file. A review cannot be closed before a test was added.
