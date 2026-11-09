import test from 'node:test';
import assert from 'node:assert/strict';
import { ratingLabel, reviewHeadline, sourcesLine, verdictLabel } from '../src/lib/reviews.js';

test('what the user pressed is shown in plain words', () => {
  assert.equal(ratingLabel('up'), 'Helpful');
  assert.equal(ratingLabel('down'), 'Not helpful');
});

test('where a review stands', () => {
  assert.equal(verdictLabel('pending'), 'Waiting for review');
  assert.equal(verdictLabel('correct'), 'Confirmed correct');
  assert.equal(verdictLabel('wrong'), 'Marked wrong');
  assert.equal(verdictLabel(undefined), 'Waiting for review');
});

test('the headline says who found the answer helpful or not', () => {
  assert.equal(reviewHeadline({ user_email: 'asha@econz.net', user_rating: 'down' }), 'asha@econz.net found this not helpful');
  assert.equal(reviewHeadline({ user_email: 'asha@econz.net', user_rating: 'up' }), 'asha@econz.net found this helpful');
  assert.equal(reviewHeadline({ user_rating: 'up' }), 'A user found this helpful');
  assert.equal(reviewHeadline(), 'A user found this not helpful');
});

test('the sources are listed on one line, or not at all', () => {
  assert.equal(sourcesLine(['Healthcare use cases', 'Population Health']), 'Sources: Healthcare use cases; Population Health');
  assert.equal(sourcesLine([]), '');
  assert.equal(sourcesLine(undefined), '');
  assert.equal(sourcesLine(['', 'A']), 'Sources: A');
});
