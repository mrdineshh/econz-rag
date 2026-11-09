import test from 'node:test';
import assert from 'node:assert/strict';
import {
  IMAGE_ACCEPT, MAX_IMAGES, MAX_IMAGE_BYTES, bugContext, formatWhen, imageProblem, reportProblem, toRequestImages,
} from '../src/lib/bugReport.js';

const img = (name, type = 'image/png', size = 1000) => ({ name, type, size });

test('screenshots in the usual formats are accepted', () => {
  for (const [name, type] of [['a.png', 'image/png'], ['b.jpg', 'image/jpeg'], ['c.gif', 'image/gif'], ['d.webp', 'image/webp']]) {
    assert.equal(imageProblem(img(name, type)), '', name);
  }
  assert.ok(IMAGE_ACCEPT.includes('image/png') && IMAGE_ACCEPT.includes('.webp'));
});

test('a pasted image has no file name but still has a type', () => {
  assert.equal(imageProblem({ name: '', type: 'image/png', size: 500 }), '');
});

test('other files, empty files and oversized files get a readable reason', () => {
  assert.match(imageProblem(img('notes.pdf', 'application/pdf')), /not a PNG, JPEG, GIF or WebP/);
  assert.match(imageProblem(img('drawing.svg', 'image/svg+xml')), /not a PNG/);       // SVG can carry script
  assert.match(imageProblem(img('a.png', 'image/png', 0)), /empty/);
  assert.match(imageProblem(img('big.png', 'image/png', MAX_IMAGE_BYTES + 1)), /larger than 4 MB/);
});

test('no more than the limit, counting what is already attached and the current batch', () => {
  assert.equal(imageProblem(img('a.png'), MAX_IMAGES - 1, 0), '');
  assert.match(imageProblem(img('a.png'), MAX_IMAGES, 0), /up to 3 images/);
  assert.match(imageProblem(img('a.png'), 1, 2), /up to 3 images/);
});

test('a report needs a few words, and not while an image is still loading', () => {
  assert.match(reportProblem('bad'), /Describe what went wrong/);
  assert.match(reportProblem('   '), /Describe what went wrong/);
  assert.equal(reportProblem('The send button does nothing'), '');
  assert.match(reportProblem('x'.repeat(4001)), /under 4000/);
  assert.match(reportProblem('The send button does nothing', true), /finish loading/);
});

test('the context carries only short plain facts about the situation', () => {
  const ctx = bugContext({
    sessionId: 's_1',
    turn: { user_query: 'q'.repeat(500), response: { user_facing: { status_badge: 'Generated use case' } } },
    userAgent: 'Chrome', page: 'https://app/',
  });
  assert.deepEqual(Object.keys(ctx).sort(), ['badge', 'last_query', 'page', 'session_id', 'user_agent']);
  assert.equal(ctx.last_query.length, 300);
  assert.deepEqual(bugContext({}), {});
});

test('only the name and data of finished images are sent', () => {
  const list = [
    { id: 1, name: 'a.png', data_b64: 'QUJD', preview: 'blob:x', size: 3 },
    { id: 2, name: 'loading.png' },
  ];
  assert.deepEqual(toRequestImages(list), [{ name: 'a.png', data_b64: 'QUJD' }]);
});

test('dates from either database are shown, and nonsense is not', () => {
  assert.notEqual(formatWhen('2026-11-03 09:15:02'), '');
  assert.notEqual(formatWhen('2026-11-03T09:15:02+00:00'), '');
  assert.equal(formatWhen(''), '');
  assert.equal(formatWhen('not a date'), '');
});
