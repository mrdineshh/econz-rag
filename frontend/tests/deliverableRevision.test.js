import test from 'node:test';
import assert from 'node:assert/strict';
import {
  NOT_VALID_MESSAGE, applyRevisionResult, filesForVersion, filesFromResult, revisionTypeFor,
} from '../src/lib/deliverableRevision.js';
import { addVersion, currentVersion, initVersions } from '../src/lib/pitchVersions.js';

const OK = (content, files = {}) => ({
  deliverable: { type: 'DOCUMENT', format: 'json', content },
  validation: { status: 'PASS', issues: [] },
  files: { pptx_filename: null, pptx_url: null, docx_filename: null, docx_url: null, drive: { connected: false }, ...files },
});

test('a one-pager is revised and regenerated as a one-pager, other types as themselves', () => {
  assert.equal(revisionTypeFor('DOCUMENT', { _format: 'one_pager' }), 'ONE_PAGER');
  assert.equal(revisionTypeFor('DOCUMENT', { executive_summary: 'x' }), 'DOCUMENT');
  assert.equal(revisionTypeFor('EMAIL', { _format: 'one_pager' }), 'EMAIL');
  assert.equal(revisionTypeFor('PRESENTATION', {}), 'PRESENTATION');
  assert.equal(revisionTypeFor('DOCUMENT', undefined), 'DOCUMENT');
});

test('the rebuilt files are read from the server result', () => {
  assert.deepEqual(filesFromResult(OK({}, { docx_filename: 'a.docx' })), { pptxFile: null, docxFile: 'a.docx', drive: { connected: false } });
  assert.deepEqual(filesFromResult({}), { pptxFile: null, docxFile: null, drive: null });
});

test('a validated revision becomes the new current version, with its files and note', () => {
  const hist = initVersions({ body: 'old' });
  const next = applyRevisionResult(hist, OK({ body: 'new' }, { docx_filename: 'new.docx' }), 'revise', 'shorter');
  const v = currentVersion(next);
  assert.deepEqual(v.content, { body: 'new' });
  assert.equal(v.kind, 'ai-revision');
  assert.equal(v.note, 'shorter');
  assert.equal(v.files.docxFile, 'new.docx');
  assert.equal(next.versions.length, 2);
  assert.deepEqual(hist.versions.length, 1);                        // the input history is not mutated
});

test('a regeneration is labelled as such', () => {
  const next = applyRevisionResult(initVersions({}), OK({ body: 'fresh' }), 'regenerate');
  assert.equal(currentVersion(next).kind, 'regenerated');
});

test('a result that is not validated changes nothing and says the draft was kept', () => {
  const hist = initVersions({ body: 'old' });
  for (const bad of [
    { deliverable: { content: { body: 'x' } }, validation: { status: 'FAIL' } },
    { deliverable: {}, validation: { status: 'PASS' } },
    {},
    null,
  ]) {
    assert.throws(() => applyRevisionResult(hist, bad, 'revise', 'x'), { message: NOT_VALID_MESSAGE });
  }
  assert.match(NOT_VALID_MESSAGE, /kept/);
});

test('the original version uses the turn\'s own files; a later one uses its own', () => {
  const hist = addVersion(initVersions({}), { b: 1 }, 'ai-revision', '', { docxFile: 'new.docx' });
  const original = { docxFile: 'original.docx' };
  assert.equal(filesForVersion(hist.versions[0], original).docxFile, 'original.docx');
  assert.equal(filesForVersion(hist.versions[1], original).docxFile, 'new.docx');
  assert.deepEqual(filesForVersion({ id: 'v2' }, original), {});      // a version with no files shows none
});

test('addVersion without files keeps the existing shape (pitch history is unchanged)', () => {
  const next = addVersion(initVersions({}), { a: 1 }, 'edited', 'note');
  assert.deepEqual(next.versions[1], { id: 'v2', content: { a: 1 }, kind: 'edited', note: 'note' });
});
