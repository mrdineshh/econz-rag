import test from 'node:test';
import assert from 'node:assert/strict';
import { BUG_FILTERS, REQUEST_TYPES, filterBugs, filterRequests, matchesSearch } from '../src/lib/adminPage.js';

test('a search needs every word, in any order and any case, and an empty search matches everything', () => {
  assert.equal(matchesSearch('', 'anything'), true);
  assert.equal(matchesSearch('  ', 'anything'), true);
  assert.equal(matchesSearch('HEALTH rural', 'Telehealth for rural clinics'), true);
  assert.equal(matchesSearch('rural dental', 'Telehealth for rural clinics'), false);
  assert.equal(matchesSearch('x', null, undefined), false);
});

const requests = [
  { id: 1, request: 'Telehealth for rural clinics', user_name: 'Asha', user_email: 'asha@econz.net', outcome: 'declined', material_brief: '', material_names: '', admin_note: '' },
  { id: 2, request: 'Tea estate picker app', user_name: 'Ravi', user_email: 'ravi@econz.net', outcome: 'proposed', material_brief: 'A brief from Sundarban Tea Estates', material_names: 'brief.pdf', admin_note: 'Looks good' },
  { id: 3, request: 'Hotel housekeeping', user_name: 'Asha', user_email: 'asha@econz.net', outcome: 'ideas', material_brief: '', material_names: '', admin_note: '' },
];

test('requests can be searched by what was asked, who asked, the brief of an attached file and the note, and filtered by what the person was told', () => {
  const ids = (q, t) => filterRequests(requests, q, t).map((r) => r.id);
  assert.deepEqual(ids('', 'all'), [1, 2, 3]);
  assert.deepEqual(ids('tea', 'all'), [2]);
  assert.deepEqual(ids('sundarban', 'all'), [2]);                      // the brief
  assert.deepEqual(ids('brief.pdf', 'all'), [2]);                      // the file name
  assert.deepEqual(ids('asha', 'all'), [1, 3]);
  assert.deepEqual(ids('looks good', 'all'), [2]);                     // the administrator's note
  assert.deepEqual(ids('asha', 'ideas'), [3]);
  assert.deepEqual(ids('', 'proposed'), [2]);
  assert.deepEqual(ids('zzz', 'all'), []);
  assert.deepEqual(REQUEST_TYPES.map(([k]) => k), ['all', 'declined', 'ideas', 'feedback', 'proposed', 'no_match']);
});

const bugs = [
  { id: 12, description: 'The send button does nothing', user_email: 'asha@econz.net', images: [{ id: 1 }], context: { last_query: 'give me use cases' } },
  { id: 13, description: 'Page is slow', user_email: 'ravi@econz.net', images: [], context: {} },
];

test('bug reports are found by number, description, reporter or the last question, and can be filtered by screenshots', () => {
  const ids = (q, k) => filterBugs(bugs, q, k).map((b) => b.id);
  assert.deepEqual(ids('12', 'all'), [12]);
  assert.deepEqual(ids('#13', 'all'), [13]);
  assert.deepEqual(ids('send button', 'all'), [12]);
  assert.deepEqual(ids('ravi', 'all'), [13]);
  assert.deepEqual(ids('use cases', 'all'), [12]);
  assert.deepEqual(ids('', 'shots'), [12]);
  assert.deepEqual(ids('', 'noshots'), [13]);
  assert.deepEqual(BUG_FILTERS.map(([k]) => k), ['all', 'shots', 'noshots']);
});
