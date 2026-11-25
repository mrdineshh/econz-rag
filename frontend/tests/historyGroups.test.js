import test from 'node:test';
import assert from 'node:assert/strict';
import { GROUP_ORDER, filterSessions, groupFor, groupSessions } from '../src/lib/historyGroups.js';

const now = new Date(2026, 10, 24, 15, 0, 0);                         // 24 Nov 2026, 3 pm (local time)
const at = (daysAgo, hour = 12) => new Date(2026, 10, 24 - daysAgo, hour, 0, 0).toISOString();

test('days are counted on the calendar: late last night is Yesterday, not Today', () => {
  assert.equal(groupFor(at(0, 1), now), 'Today');
  assert.equal(groupFor(new Date(2026, 10, 23, 23, 59).toISOString(), now), 'Yesterday');
  assert.equal(groupFor(at(1), now), 'Yesterday');
  assert.equal(groupFor(at(2), now), 'Previous 7 days');
  assert.equal(groupFor(at(7), now), 'Previous 7 days');
  assert.equal(groupFor(at(8), now), 'Previous 30 days');
  assert.equal(groupFor(at(30), now), 'Previous 30 days');
  assert.equal(groupFor(at(31), now), 'Older');
});

test('a chat with no date, or an unreadable one, is Today (it was just started here)', () => {
  assert.equal(groupFor(undefined, now), 'Today');
  assert.equal(groupFor('', now), 'Today');
  assert.equal(groupFor('not a date', now), 'Today');
});

test('the groups come in reading order, empty ones are left out, and each keeps the server order', () => {
  const sessions = [
    { id: 'a', updatedAt: at(40) }, { id: 'b', updatedAt: at(0) }, { id: 'c', updatedAt: at(3) },
    { id: 'd', updatedAt: at(0, 9) }, { id: 'e' }, { id: 'f', updatedAt: at(1) },
  ];
  const groups = groupSessions(sessions, now);
  assert.deepEqual(groups.map((g) => g.label), ['Today', 'Yesterday', 'Previous 7 days', 'Older']);
  assert.deepEqual(groups[0].items.map((s) => s.id), ['b', 'd', 'e']);          // the order given is the order shown
  assert.deepEqual(groups.map((g) => g.items.length), [3, 1, 1, 1]);
  assert.deepEqual(groupSessions([], now), []);
  assert.deepEqual(GROUP_ORDER, ['Today', 'Yesterday', 'Previous 7 days', 'Previous 30 days', 'Older']);
});

test('searching conversations matches every typed word in any order and any case', () => {
  const list = [{ title: 'Remote patient monitoring pitch' }, { title: 'Fraud detection use cases' }, { title: 'HR automation ideas' }];
  assert.equal(filterSessions(list, '').length, 3);
  assert.equal(filterSessions(list, '  ').length, 3);
  assert.deepEqual(filterSessions(list, 'PITCH remote').map((s) => s.title), ['Remote patient monitoring pitch']);
  assert.deepEqual(filterSessions(list, 'use fraud').map((s) => s.title), ['Fraud detection use cases']);
  assert.deepEqual(filterSessions(list, 'banking'), []);
  assert.deepEqual(filterSessions(null, 'x'), []);
});
