import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createSSEParser, consumeSSE, StreamError, StreamInterruptedError, StreamCancelledError,
} from '../src/lib/sse.js';

const enc = new TextEncoder();
const frame = (event, data) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;

function responseFrom(pieces) {
  let i = 0;
  return {
    body: {
      getReader() {
        return {
          async read() {
            if (i >= pieces.length) return { done: true, value: undefined };
            return { done: false, value: enc.encode(pieces[i++]) };
          },
          async cancel() {},
        };
      },
    },
  };
}

test('parser yields the same events no matter how the bytes are split', () => {
  const wire = frame('meta', { id: 1 }) + ': keepalive\n\n' + frame('delta', { text: 'Héllo' }) + frame('result', { ok: true });
  const reference = [];
  const p0 = createSSEParser((e) => reference.push(e));
  p0.push(wire); p0.flush();
  assert.equal(reference.length, 3);

  for (const size of [1, 2, 3, 5, 8, 13]) {
    const got = [];
    const p = createSSEParser((e) => got.push(e));
    for (let i = 0; i < wire.length; i += size) p.push(wire.slice(i, i + size));
    p.flush();
    assert.deepEqual(got, reference, `chunk size ${size}`);
  }
});

test('parser handles CRLF line endings and multi-line data', () => {
  const got = [];
  const p = createSSEParser((e) => got.push(e));
  p.push('event: delta\r\ndata: line1\r\ndata: line2\r\n\r\n');
  p.flush();
  assert.deepEqual(got, [{ event: 'delta', data: 'line1\nline2' }]);
});

test('consumeSSE delivers deltas in order and resolves with the result payload', async () => {
  const seen = [];
  const res = responseFrom([
    frame('meta', { stream_id: 'x' }),
    frame('status', { stage: 'generating', label: 'Writing' }),
    frame('delta', { text: 'Hello ' }),
    frame('delta', { text: 'world' }),
    frame('result', { response: { chat_response: 'Hello world' } }),
  ]);
  const result = await consumeSSE(res, (e) => seen.push(e));
  assert.deepEqual(seen.map((e) => e.event), ['meta', 'status', 'delta', 'delta']);
  assert.equal(seen.filter((e) => e.event === 'delta').map((e) => e.data.text).join(''), 'Hello world');
  assert.equal(result.response.chat_response, 'Hello world');
});

test('first delta is delivered before the rest of the stream has even been read', async () => {
  let secondPieceRead = false;
  let firstDeltaSeenBeforeSecondRead = false;
  const pieces = [frame('delta', { text: 'A' }), frame('result', { done: true })];
  let i = 0;
  const res = { body: { getReader: () => ({
    async read() {
      if (i === 1) secondPieceRead = true;
      return i < pieces.length ? { done: false, value: enc.encode(pieces[i++]) } : { done: true };
    },
    async cancel() {},
  }) } };
  await consumeSSE(res, ({ event }) => {
    if (event === 'delta') firstDeltaSeenBeforeSecondRead = !secondPieceRead;
  });
  assert.ok(firstDeltaSeenBeforeSecondRead);
});

test('a server error event rejects (never resolves as success) and carries its details', async () => {
  const res = responseFrom([frame('delta', { text: 'Part' }), frame('error', { message: 'boom', issues: ['i1'] })]);
  await assert.rejects(consumeSSE(res), (e) => e instanceof StreamError && e.message === 'boom' && e.issues[0] === 'i1');
});

test('a stream cut off without a terminal event is an interruption, not a success', async () => {
  const seen = [];
  const res = responseFrom([frame('delta', { text: 'Part' }), 'event: delta\ndata: {"te']);
  await assert.rejects(consumeSSE(res, (e) => seen.push(e)), (e) => e instanceof StreamInterruptedError);
  assert.deepEqual(seen.map((e) => e.data.text), ['Part']); // what arrived is still available to show
});

test('a cancelled event rejects with StreamCancelledError', async () => {
  await assert.rejects(consumeSSE(responseFrom([frame('cancelled', {})])), (e) => e instanceof StreamCancelledError);
});

test('events after the terminal event are ignored (no cross-turn bleed)', async () => {
  const seen = [];
  const res = responseFrom([frame('result', { n: 1 }) + frame('delta', { text: 'LATE' })]);
  const result = await consumeSSE(res, (e) => seen.push(e));
  assert.deepEqual(result, { n: 1 });
  assert.equal(seen.length, 0);
});
