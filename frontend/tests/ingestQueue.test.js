import test from 'node:test';
import assert from 'node:assert/strict';
import {
  activityRow, addItems, changeRows, clearItems, fileSize, makeItem, nextReady, patchItem, prettyDocName, queueCounts, removeItem,
  reviewRun, statCards, statusTone, stepStates, autoHeader, canRetry, conversionNotes, nextQueued, queueItems, needsLook, loadAutoPublish, saveAutoPublish, runDetails,
} from '../src/lib/ingestQueue.js';

const f = (name, size = 1000) => ({ name, size });

test('file sizes read the way people say them', () => {
  assert.deepEqual([0, 812, 245_000, 1_800_000].map(fileSize), ['0 B', '812 B', '245 KB', '1.8 MB']);
});

test('a file the pipeline can never take is a problem from the start, with the reason; the others are ready', () => {
  assert.equal(makeItem(f('cases.md'), 1).status, 'ready');
  assert.equal(makeItem(f('guide.pdf', 500_000), 2).kind, 'pdf');
  const bad = makeItem(f('sheet.xlsx'), 3);
  assert.equal(bad.status, 'error');
  assert.match(bad.note, /Only PDF, Word/);
  assert.equal(makeItem(f('empty.md', 0), 4).status, 'error');
  assert.equal(makeItem(f('huge.md', 2_000_000), 5).status, 'error');
});

test('adding files keeps their order, numbers them, and never adds the same file twice', () => {
  const first = addItems([], [f('a.md'), f('b.pdf')], 1);
  assert.deepEqual(first.items.map((i) => [i.id, i.name]), [[1, 'a.md'], [2, 'b.pdf']]);
  assert.equal(first.nextId, 3);
  const again = addItems(first.items, [f('a.md'), f('c.md')], first.nextId);
  assert.deepEqual(again.items.map((i) => i.name), ['a.md', 'b.pdf', 'c.md']);
  assert.equal(again.skipped, 1);
  assert.equal(addItems(first.items, [f('a.md', 999)], 3).items.length, 3);             // same name, different file: added
});

test('the list is worked through in order, one file at a time, and "Clear all" leaves the file being worked on', () => {
  let items = addItems([], [f('a.md'), f('b.md'), f('c.md')], 1).items;
  assert.equal(nextReady(items).name, 'a.md');
  items = patchItem(items, 1, { status: 'stored' });
  items = patchItem(items, 2, { status: 'needs-details' });
  assert.equal(nextReady(items).name, 'c.md');
  assert.deepEqual(queueCounts(items), { total: 3, ready: 1, stored: 1, waiting: 1, problems: 0, working: 0 });
  assert.deepEqual(clearItems(items).map((i) => i.name), ['b.md']);                      // the one waiting for the administrator stays
  assert.deepEqual(removeItem(items, 3).map((i) => i.id), [1, 2]);
  assert.equal(nextReady(patchItem(items, 3, { status: 'error' })), null);
});

test('status chips have a tone', () => {
  assert.deepEqual(['ready', 'stored', 'storing', 'needs-details', 'needs-review', 'error', 'skipped'].map(statusTone),
    ['ok', 'ok', 'busy', 'warn', 'warn', 'bad', 'muted']);
});

test('a document id reads as a name', () => {
  assert.equal(prettyDocName('doc_human_resource_management_hrm_hr_recruitment_agent_use_case'), 'Human resource management hrm hr recruitment agent use case');
  assert.equal(prettyDocName('doc_bfsi_use_cases'), 'Bfsi use cases');
  assert.equal(prettyDocName(''), '');
});

const preview = { id: 3, mode: 'check', status: 'succeeded', result: 'CHANGES FOUND',
  summary: { new_files: ['doc_a_new', 'doc_b_new'], changed_files: ['doc_c_changed'], invalid: ['x'], files: { unchanged: 48 } } };

test('the review shows a waiting ingestion first, then the latest preview that found changes, and nothing once they were ingested', () => {
  const candidate = { id: 5, mode: 'apply', status: 'succeeded', summary: { new_files: ['doc_z'] } };
  assert.equal(reviewRun({ candidate, runs: [preview] }), candidate);
  assert.equal(reviewRun({ runs: [preview] }), preview);
  assert.equal(reviewRun({ runs: [{ id: 4, mode: 'apply', status: 'succeeded', result: 'APPLIED' }, preview] }), null);              // already taken in
  assert.equal(reviewRun({ runs: [{ id: 4, mode: 'check', status: 'failed' }, preview] }), preview);                              // a failed run says nothing
  assert.equal(reviewRun({ runs: [{ id: 4, mode: 'check', status: 'running' }, preview] }), null);
  assert.equal(reviewRun({ runs: [{ id: 4, mode: 'check', status: 'succeeded', result: 'NO CHANGES' }] }), null);
  assert.equal(reviewRun(null), null);
});

test('the review table lists what is new and what will be replaced, how many are unchanged, and says "ready to publish" for a finished ingestion', () => {
  const t = changeRows(preview);
  assert.deepEqual(t.rows.map((r) => [r.name, r.change, r.status]),
    [['A new', 'New', 'Will be added'], ['B new', 'New', 'Will be added'], ['C changed', 'Updated', 'Will be replaced']]);
  assert.deepEqual([t.unchanged, t.invalid], [48, 1]);
  assert.equal(changeRows({ ...preview, mode: 'apply' }).rows[0].status, 'Ready to publish');
  assert.deepEqual(changeRows(null), { rows: [], unchanged: 0, invalid: 0 });
});

test('the three steps move from adding, to updating, to publishing', () => {
  const states = (args) => stepStates(args).map((s) => s.state).join(',');
  assert.equal(states({}), 'active,todo,todo');
  assert.equal(states({ items: patchItem(addItems([], [f('a.md')], 1).items, 1, { status: 'stored' }) }), 'done,active,todo');
  assert.equal(states({ status: { runs: [preview] } }), 'done,active,todo');                                       // a preview found changes
  assert.equal(states({ status: { runs: [preview] }, stale: true }), 'active,todo,todo');                           // files were added after it: not up to date
  assert.equal(states({ status: { running: { id: 1 } } }), 'done,active,todo');
  assert.equal(states({ status: { candidate: { id: 2 } } }), 'done,done,active');
  assert.deepEqual(stepStates({}).map((s) => s.label), ['Add files', 'Update', 'Publish']);
});

test('the figures at the top say live, ingesting, ready to publish or needing attention', () => {
  const status = { documents: 51, live: { points: 1525 } };
  const [docs, points, state] = statCards(status, 'idle');
  assert.deepEqual([docs.value, points.value, state.value, state.tone], ['51', '1,525', 'Live', 'ok']);
  assert.deepEqual(['busy', 'ready', 'bad'].map((t) => statCards(status, t)[2].value), ['Ingesting', 'Ready to publish', 'Needs attention']);
  assert.equal(statCards({ documents: null, live: {} }, 'idle')[0].value, '-');                                       // unknown, not a made-up zero
});

test('a run in the activity list says what happened and how it ended', () => {
  const ok = activityRow({ id: 15, mode: 'apply', status: 'succeeded', result: 'APPLIED', finished_at: '2026-11-18T12:04:00Z', summary: { files: { new: ['a'] }, chunks: { new: 4 } } });
  assert.deepEqual([ok.title, ok.tone, ok.pill], ['Library update #15', 'ok', 'Success']);
  const bad = activityRow({ id: 14, mode: 'apply', status: 'failed', error: 'Building the search index stopped: x' });
  assert.deepEqual([bad.tone, bad.pill, bad.text], ['bad', 'Failed', 'Update stopped: Building the search index stopped: x']);
  assert.equal(activityRow({ id: 9, mode: 'check', status: 'succeeded', result: 'NO CHANGES' }).pill, 'Preview');
  assert.equal(activityRow({ id: 1, mode: 'apply', status: 'running' }).text, 'In progress...');
});

test('a file with nothing to review gets a complete header, keeping what was suggested', () => {
  assert.deepEqual(autoHeader({}, 'Pulse_guide.docx', '2026-11-27'),
    { title: 'Pulse guide', doc_type: 'technical-overview', primary_audience: 'Sales', tags: '', last_updated: '2026-11-27' });
  const h = autoHeader({ title: 'T', doc_type: 'use-cases', primary_audience: 'ISR', tags: ['a', 'b'], last_updated: '2026-01-01' }, 'x.md');
  assert.deepEqual([h.title, h.doc_type, h.primary_audience, h.tags, h.last_updated], ['T', 'use-cases', 'ISR', 'a, b', '2026-01-01']);
});

test('only what the conversion check flagged is noted on the file', () => {
  assert.deepEqual(conversionNotes({ fidelity: { status: 'ok' } }), []);
  assert.deepEqual(conversionNotes({ fidelity: { status: 'review', reasons: ['Numbers differ'] } }), ['Check before publishing: Numbers differ']);
  assert.equal(conversionNotes({ fidelity: { status: 'unverified', reasons: [] } }).length, 1);
});

test('a queued file keeps the industry it was queued with, and only a sendable failure can be retried', () => {
  const added = addItems([], [f('a.md'), f('b.xlsx')], 1).items;
  assert.equal(nextQueued(added), null);                                   // no industry chosen yet: nothing is sent
  const queued = queueItems(added, 'bfsi', true);
  assert.deepEqual([nextQueued(queued).industry, nextQueued(queued).replace], ['bfsi', true]);
  assert.equal(queueItems(queued, 'retail')[0].industry, 'bfsi');           // changing the dropdown does not re-tag it
  assert.equal(canRetry(queued[1]), false);                                 // wrong type: retrying cannot help
  assert.equal(canRetry({ status: 'error', file: f('a.md') }), true);
});
test('only a conversion that could not be verified holds the publish step', () => {
  assert.equal(needsLook({ fidelity: { status: 'review', unsupported_numbers: [] } }), false);     // e.g. pictures not copied
  assert.equal(needsLook({ fidelity: { status: 'unverified' } }), true);                          // a scan
  assert.equal(needsLook({ fidelity: { status: 'review', unsupported_numbers: ['37'] } }), true);  // a number the original does not have
  assert.equal(needsLook({}), false);
});

test('automatic publishing is on until this browser turns it off', () => {
  const box = new Map();
  const storage = { getItem: (k) => box.get(k) ?? null, setItem: (k, v) => box.set(k, v) };
  assert.equal(loadAutoPublish(storage), true);
  saveAutoPublish(false, storage);
  assert.equal(loadAutoPublish(storage), false);
});

test('a run is detailed by document name, with why a file was skipped', () => {
  const groups = runDetails({ summary: { new_files: ['doc_bfsi_fraud'], changed_files: [], invalid: [{ file: 'sources/bfsi/x.md', errors: ['no sections'] }] } });
  assert.deepEqual(groups, [{ label: 'New documents', items: ['Bfsi fraud'] }, { label: 'Skipped (fix and add again)', items: ['x.md: no sections'] }]);
  assert.deepEqual(runDetails(null), []);
});
