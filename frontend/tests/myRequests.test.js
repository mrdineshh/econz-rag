import test from 'node:test';
import assert from 'node:assert/strict';
import { unseenHandled, handledIds, handledToast, statusChip } from '../src/lib/myRequests.js';

const rows = [
  { id: 1, request: 'Hospital waiting times', status: 'handled', note: 'Added under Healthcare.' },
  { id: 2, request: 'Warehouse routes', status: 'open', note: '' },
  { id: 3, request: 'Airline baggage tracking', status: 'handled', note: '' },
];

test('only handled requests the person has not seen count as new', () => {
  assert.deepEqual(unseenHandled(rows, []).map((r) => r.id), [1, 3]);
  assert.deepEqual(unseenHandled(rows, [1]).map((r) => r.id), [3]);
  assert.deepEqual(unseenHandled(rows, [1, 3]), []);
  assert.deepEqual(unseenHandled(null, null), []);
  assert.deepEqual(handledIds(rows), [1, 3]);
});

test('the toast names one handled request with its note, or counts several', () => {
  assert.equal(handledToast([rows[0]]), 'Your request "Hospital waiting times" has been added to the library. Added under Healthcare.');
  assert.equal(handledToast([rows[2]]), 'Your request "Airline baggage tracking" has been added to the library.');
  assert.match(handledToast([rows[0], rows[2]]), /^2 of your requests have been added/);
  assert.equal(handledToast([]), '');
  assert.ok(handledToast([{ request: 'x'.repeat(200), note: 'y'.repeat(200) }]).length < 170);
});

test('each row shows Waiting or Added to library', () => {
  assert.deepEqual(statusChip(rows[0]), { text: 'Added to library', tone: 'on' });
  assert.deepEqual(statusChip(rows[1]), { text: 'Waiting', tone: 'off' });
});