import test from 'node:test';
import assert from 'node:assert/strict';
import {
  checkLocalFile, describeRun, elapsed, fidelityHeadline, fileKind, finishedToast, headerFormFrom, headerGaps,
} from '../src/lib/ingestion.js';

test('a Markdown file or a PDF can be added; anything else cannot', () => {
  assert.equal(checkLocalFile({ name: 'cases.md', size: 500 }), '');
  assert.equal(checkLocalFile({ name: 'CASES.MD', size: 500 }), '');
  assert.equal(checkLocalFile({ name: 'FIN-001.pdf', size: 14_000 }), '');                  // a PDF is converted to a draft first
  assert.match(checkLocalFile({ name: 'deck.pptx', size: 500 }), /Only Markdown \(\.md\) or PDF files.*\.pptx/);
  assert.match(checkLocalFile({ name: 'noext', size: 500 }), /Only Markdown/);
  assert.match(checkLocalFile({ name: 'a.md', size: 0 }), /empty/);
  assert.match(checkLocalFile({ name: 'a.md', size: 2_000_000 }), /2\.0 MB.*limit is 1 MB/);   // Markdown stays at 1 MB
  assert.equal(checkLocalFile({ name: 'a.pdf', size: 9_000_000 }), '');
  assert.match(checkLocalFile({ name: 'a.pdf', size: 12_000_000 }), /12\.0 MB.*limit is 10 MB/);
});

test('the kind of a file is read from its name', () => {
  assert.equal(fileKind('a.MD'), 'markdown');
  assert.equal(fileKind('FIN-001_x.PDF'), 'pdf');
  assert.equal(fileKind('a.docx'), '');
  assert.equal(fileKind(), '');
});

test('the review screen says in one line how well the draft matches the PDF', () => {
  const ok = fidelityHeadline({ status: 'ok', precision: 0.996, coverage: 0.998 });
  assert.equal(ok.tone, 'ok');
  assert.match(ok.text, /100% of its words are from the PDF and 100% of the PDF's words/);
  assert.equal(fidelityHeadline({ status: 'review', reasons: ['x'] }).tone, 'warn');
  const unverified = fidelityHeadline({ status: 'unverified' });
  assert.equal(unverified.tone, 'warn');
  assert.match(unverified.text, /could not be checked.*scan/);
});

test('a run is described in plain words', () => {
  const applied = { status: 'succeeded', mode: 'apply', result: 'APPLIED (candidate index ready)',
    summary: { files: { new: ['doc_a'], changed: ['doc_b', 'doc_c'] }, chunks: { new: 11 } } };
  assert.equal(describeRun(applied), 'Ingestion finished: 1 new file, 11 new chunks, 2 changed. It is ready to make live.');
  assert.match(describeRun({ status: 'succeeded', mode: 'apply', result: 'NOTHING TO APPLY', summary: {} }), /nothing new/);
  assert.match(describeRun({ status: 'succeeded', mode: 'check', result: 'CHANGES FOUND', summary: { files: { new: ['a', 'b'] }, chunks: { new: 3 } } }),
    /Preview finished: 2 new files, 0 changed files, 3 new chunks/);
  assert.equal(describeRun({ status: 'failed', error: 'The database dry-run failed.\nmore', result: 'STOPPED' }), 'Ingestion stopped: The database dry-run failed.');
  assert.equal(describeRun(null), '');
});

test('the toast announces a run that finished since the last look, once', () => {
  const done = { unseen: 1, latest: { id: 7, status: 'succeeded', mode: 'apply', result: 'APPLIED', summary: { files: { new: ['x'] }, chunks: { new: 2 } } } };
  assert.match(finishedToast(done, { unseen: 0, latest: { id: 6, status: 'succeeded' } }), /1 new file, 2 new chunks/);
  assert.equal(finishedToast(done, done), '');                                              // already announced
  assert.equal(finishedToast({ unseen: 0, latest: { ...done.latest, id: 8 } }, done), '');  // a finished run the admin already saw
  assert.match(finishedToast(done, null), /Ingestion finished/);                            // the first look mentions what is waiting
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

test('the header form is filled from the suggestion and reports what is still empty', () => {
  const form = headerFormFrom({ title: 'Airline cases', doc_type: '', primary_audience: 'Sales', tags: ['a', 'b'], last_updated: '2026-11-18' });
  assert.deepEqual(form, { title: 'Airline cases', doc_type: '', primary_audience: 'Sales', tags: 'a, b', last_updated: '2026-11-18' });
  assert.deepEqual(headerGaps(form, ['doc_type', 'title', 'tags']), ['document type']);       // tags may be empty; the type may not
  assert.deepEqual(headerGaps({ ...form, doc_type: 'use-cases' }, ['doc_type', 'title']), []);
  assert.deepEqual(headerFormFrom(), { title: '', doc_type: '', primary_audience: '', tags: '', last_updated: '' });
});
