import test from 'node:test';
import assert from 'node:assert/strict';
import {
  checkLocalFile, describeRun, elapsed, failureLine, fileKind, finishedToast, ingestionBadge, pipelineStatus, storedSummary,
} from '../src/lib/ingestion.js';

test('a Markdown, PDF or Word file can be added; anything else cannot', () => {
  assert.equal(checkLocalFile({ name: 'cases.md', size: 500 }), '');
  assert.equal(checkLocalFile({ name: 'CASES.MD', size: 500 }), '');
  assert.equal(checkLocalFile({ name: 'FIN-001.pdf', size: 14_000 }), '');                  // a PDF is converted to a draft first
  assert.match(checkLocalFile({ name: 'sheet.xlsx', size: 500 }), /Only PDF, Word, PowerPoint, Markdown or text files.*\.xlsx/);
  assert.equal(checkLocalFile({ name: 'guide.docx', size: 14_000 }), '');
  assert.match(checkLocalFile({ name: 'guide.doc', size: 14_000 }), /Save As.*\.docx/);
  assert.match(checkLocalFile({ name: 'noext', size: 500 }), /Only PDF, Word/);
  assert.match(checkLocalFile({ name: 'a.md', size: 0 }), /empty/);
  assert.match(checkLocalFile({ name: 'a.md', size: 2_000_000 }), /2\.0 MB.*limit is 1 MB/);   // Markdown stays at 1 MB
  assert.equal(checkLocalFile({ name: 'a.pdf', size: 9_000_000 }), '');
  assert.match(checkLocalFile({ name: 'a.pdf', size: 12_000_000 }), /12\.0 MB.*limit is 10 MB/);
});

test('filenames with special characters are allowed and only path-traversal / hidden names are rejected', () => {
  // Normal filenames with parentheses, ampersands, commas, etc. are sanitized on the server.
  assert.equal(checkLocalFile({ name: 'Econz (2024).pdf', size: 14_000 }), '');
  assert.equal(checkLocalFile({ name: 'Sales & Marketing.pdf', size: 14_000 }), '');
  assert.equal(checkLocalFile({ name: 'Report, Final.pdf', size: 14_000 }), '');
  assert.equal(checkLocalFile({ name: 'file@v2.pdf', size: 14_000 }), '');
  assert.equal(checkLocalFile({ name: 'Econz 2024.pdf', size: 14_000 }), '');
  // Folder paths and hidden files are still rejected.
  assert.match(checkLocalFile({ name: '../secret.pdf', size: 14_000 }), /plain name/);
  assert.match(checkLocalFile({ name: 'folder/secret.pdf', size: 14_000 }), /plain name/);
  assert.match(checkLocalFile({ name: '.hidden.pdf', size: 14_000 }), /plain name/);
});

test('the kind of a file is read from its name', () => {
  assert.equal(fileKind('a.MD'), 'markdown');
  assert.equal(fileKind('FIN-001_x.PDF'), 'pdf');
  assert.equal(fileKind('a.docx'), 'word');
  assert.equal(fileKind('a.doc'), '');
  assert.equal(fileKind('a.pptx'), 'slides');
  assert.equal(fileKind('a.txt'), 'text');
  assert.equal(fileKind(), '');
});

test('a run is described in plain words', () => {
  const applied = { status: 'succeeded', mode: 'apply', result: 'APPLIED (candidate index ready)',
    summary: { files: { new: ['doc_a'], changed: ['doc_b', 'doc_c'] }, chunks: { new: 11 } } };
  assert.equal(describeRun(applied), 'Library update finished: 1 new document, 2 updated.');
  assert.match(describeRun({ status: 'succeeded', mode: 'apply', result: 'NOTHING TO APPLY', summary: {} }), /nothing new to add/);
  assert.match(describeRun({ status: 'succeeded', mode: 'check', result: 'CHANGES FOUND', summary: { files: { new: ['a', 'b'] }, chunks: { new: 3 } } }),
    /Preview finished: 2 new documents\./);
  assert.equal(describeRun({ status: 'failed', error: 'The database dry-run failed.\nmore', result: 'STOPPED' }), 'Update stopped: The database dry-run failed.');
  assert.equal(describeRun(null), '');
});

test('the toast announces a run that finished since the last look, once', () => {
  const done = { unseen: 1, latest: { id: 7, status: 'succeeded', mode: 'apply', result: 'APPLIED', summary: { files: { new: ['x'] }, chunks: { new: 2 } } } };
  assert.match(finishedToast(done, { unseen: 0, latest: { id: 6, status: 'succeeded' } }), /1 new document/);
  assert.equal(finishedToast(done, done), '');                                              // already announced
  assert.equal(finishedToast({ unseen: 0, latest: { ...done.latest, id: 8 } }, done), '');  // a finished run the admin already saw
  assert.match(finishedToast(done, null), /Library update finished/);                            // the first look mentions what is waiting
  assert.equal(finishedToast({ unseen: 0, latest: done.latest }, null), '');
  assert.equal(finishedToast({ unseen: 1, latest: { id: 9, status: 'running' } }, null), '');
  assert.match(finishedToast({ unseen: 1, latest: { id: 9, status: 'failed', error: 'boom' } }, { latest: { id: 8, status: 'succeeded' } }), /stopped: boom/);
  assert.equal(finishedToast({ unseen: 0, latest: null }, null), '');
});

test('elapsed time reads as minutes and seconds', () => {
  const now = Date.parse('2026-11-18T10:05:05Z');
  assert.equal(elapsed('2026-11-18T10:03:00Z', now), '2 min 05 s');
  assert.equal(elapsed('2026-11-18T10:05:00Z', now), '5 s');
  assert.equal(elapsed('2026-11-18 10:05:00', now), '5 s');                                 // the database writes a space, not a T
  assert.equal(elapsed('nonsense', now), '');
});

test('a failed run shows the real reason, not the background note about a first ingestion', () => {
  const stored = { status: 'failed', error: 'There is no earlier ingested state to compare with, so everything counts as new.\nPhase 4 failed (0 point(s) failed). The baseline was not moved.' };
  assert.equal(failureLine(stored), 'Phase 4 failed (0 point(s) failed). The baseline was not moved.');       // a run stored before the server put the reason first
  const fresh = { status: 'failed', error: 'Building the search index stopped: Reconciliation mismatch\nThere is no earlier ingested state to compare with.' };
  assert.equal(describeRun(fresh), 'Update stopped: Building the search index stopped: Reconciliation mismatch');
  assert.equal(failureLine({ error: 'There is no earlier ingested state to compare with.' }), 'There is no earlier ingested state to compare with.');   // only that: better than nothing
  assert.equal(failureLine({ result: 'STOPPED' }), 'STOPPED');
  assert.equal(failureLine(null), 'it failed');
});

test('the status strip says what is happening, then what is waiting, then what failed, otherwise that nothing is', () => {
  const now = Date.parse('2026-11-24T10:05:00Z');
  const running = pipelineStatus({ running: { started_at: '2026-11-24T10:03:00Z' }, runs: [] }, now);
  assert.deepEqual([running.tone, running.label], ['busy', 'Updating']);
  assert.match(running.detail, /2 min 00 s/);
  const ready = pipelineStatus({ candidate: { status: 'succeeded', mode: 'apply', summary: { files: { new: ['a'] }, chunks: { new: 10 } } }, runs: [] }, now);
  assert.deepEqual([ready.tone, ready.label], ['ready', 'Waiting to publish']);
  assert.match(ready.detail, /1 new document/);
  const bad = pipelineStatus({ runs: [{ status: 'failed', error: 'Building the search index stopped: x' }] }, now);
  assert.deepEqual([bad.tone, bad.detail], ['bad', 'Building the search index stopped: x']);
  assert.equal(pipelineStatus({ runs: [{ status: 'succeeded' }] }, now).tone, 'idle');
  assert.equal(pipelineStatus(null, now).tone, 'idle');
  assert.equal(pipelineStatus({ running: { started_at: '2026-11-24T10:03:00Z' }, candidate: {}, runs: [{ status: 'failed' }] }, now).tone, 'busy');   // running wins
});

test('what is stored in the bucket is shown with its path, its tag and what the server did', () => {
  const s = storedSummary({ object_name: 'sources/human-resource-management-hrm/hr.md', metadata: { industry: 'Human Resource Management (HRM)' }, header_added: ['title', 'tags'], replaced: true });
  assert.deepEqual(s, { path: 'sources/human-resource-management-hrm/hr.md', industry: 'Human Resource Management (HRM)', note: 'replaced the earlier copy, header added (2 fields)' });
  assert.deepEqual(storedSummary({ object_name: 'sources/bfsi/a.md', header_added: ['title'], original_stored: 'originals/bfsi/a.pdf' }).note, 'header added (1 field), original PDF kept');
  assert.deepEqual(storedSummary({}), { path: '', industry: '', note: '' });
});

test('the ingestion row pill says running, then ready to go live, then how many finished, otherwise nothing', () => {
  assert.deepEqual(ingestionBadge({ running: true, candidate_ready: true, unseen: 3 }), { text: 'Running', label: 'A library update is running' });
  assert.equal(ingestionBadge({ candidate_ready: true, unseen: 3 }).text, 'Ready to publish');
  assert.equal(ingestionBadge({ unseen: 3 }).text, '3 finished');
  assert.equal(ingestionBadge({ unseen: 0 }), null);
  assert.equal(ingestionBadge(null), null);
});

