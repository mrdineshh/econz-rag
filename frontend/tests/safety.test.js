import test from 'node:test';
import assert from 'node:assert/strict';
import { safeHref } from '../src/lib/safeHref.js';
import { describeError, classifyFailure, HttpError } from '../src/lib/errors.js';
import { consumeSSE, StreamInterruptedError } from '../src/lib/sse.js';

test('safeHref allows web, mail and same-site links only', () => {
  for (const ok of ['https://a.b/c?d=1', 'http://a.b', 'mailto:x@y.z', '/docs/page', '#top', '?q=1']) {
    assert.equal(safeHref(ok), ok, ok);
  }
});

test('safeHref rejects script-capable and obfuscated schemes', () => {
  for (const bad of [
    'javascript:alert(1)', 'JaVaScRiPt:alert(1)', '  javascript:alert(1)', 'java\nscript:alert(1)', 'java\tscript:alert(1)',
    'data:text/html;base64,AAAA', 'vbscript:msgbox(1)', 'file:///etc/passwd', '//evil.example/x', 'example.com/x', '', null, undefined, 42,
  ]) {
    assert.equal(safeHref(bad), null, String(bad));
  }
});

test('describeError turns FastAPI 422 lists and objects into readable text', () => {
  assert.equal(describeError('Nope'), 'Nope');
  assert.equal(describeError([{ loc: ['body', 'query'], msg: 'String should have at most 8000 characters' }]),
    'String should have at most 8000 characters');
  assert.equal(describeError([{ msg: 'a' }, { msg: 'b' }]), 'a; b');
  assert.equal(describeError({ message: 'x' }), 'x');
  assert.equal(describeError(undefined, 'fallback'), 'fallback');
  assert.equal(describeError({}, 'fallback'), 'fallback');
  assert.ok(!describeError([{ weird: 1 }], 'fb').includes('[object'));
});

test('network failures are told apart from server errors', () => {
  assert.equal(classifyFailure(new TypeError('Failed to fetch')).kind, 'offline');
  const server = classifyFailure(new HttpError(429, 'Too many requests in progress.'));
  assert.equal(server.kind, 'server');
  assert.equal(server.message, 'Too many requests in progress.');
  const withIssues = Object.assign(new Error('Validation failed'), { issues: ['i1'] });
  assert.deepEqual(classifyFailure(withIssues).issues, ['i1']);
});

test('a silent connection is reported as interrupted instead of hanging forever', async () => {
  const hung = { body: { getReader: () => ({ read: () => new Promise(() => {}), cancel: async () => {} }) } };
  const started = Date.now();
  await assert.rejects(consumeSSE(hung, () => {}, { idleTimeoutMs: 30 }),
    (e) => e instanceof StreamInterruptedError && /stopped responding/.test(e.message));
  assert.ok(Date.now() - started < 1000);
});
