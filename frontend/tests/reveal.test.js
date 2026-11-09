import test from 'node:test';
import assert from 'node:assert/strict';
import {
  advanceReveal, wordsPerTick, commonPrefixLength, countWords, sliceSegmentsByWords,
} from '../src/lib/reveal.js';

const SAMPLE = [
  '### Heading',
  '',
  'First paragraph with **bold** text and a [link](https://example.com).',
  '',
  '- bullet one',
  '- bullet two   (extra  spaces)',
  '',
  '1. numbered',
  '',
  '| Col A | Col B |',
  '|---|---|',
  '| a | b |',
  '',
  'Unicode: café — “quotes” 日本語 🎙️',
  '',
].join('\n');

function revealAll(text, stepWords = 1) {
  let len = 0;
  const frames = [];
  for (let guard = 0; guard < 10000 && len < text.length; guard++) {
    const next = advanceReveal(text, len, stepWords, true);
    assert.ok(next > len, 'reveal must always make progress');
    len = next;
    frames.push(text.slice(0, len));
  }
  return frames;
}

test('word-by-word reveal preserves every character of the final text', () => {
  const frames = revealAll(SAMPLE);
  assert.equal(frames.at(-1), SAMPLE);
  // every frame is a prefix of the next => nothing duplicated, reordered or dropped
  for (let i = 1; i < frames.length; i++) assert.ok(frames[i].startsWith(frames[i - 1]));
});

test('reveal advances roughly one word at a time', () => {
  const frames = revealAll(SAMPLE);
  const words = countWords(SAMPLE);
  assert.equal(frames.length, words);
  assert.equal(countWords(frames[0]), 1);
  assert.equal(countWords(frames[9]), 10);
});

test('paragraph and list structure appears together with its first word', () => {
  const frames = revealAll('Intro.\n\nSecond paragraph.\n\n- item');
  assert.ok(frames.some((f) => f === 'Intro.\n\nSecond'));
  assert.ok(frames.every((f) => !f.endsWith('\n')), 'whitespace is never shown without a following word');
});

test('a partially streamed word is not revealed until it is complete', () => {
  // stream is mid-word: "wor" may still become "world"
  assert.equal(advanceReveal('Hello wor', 0, 5, false), 'Hello'.length);
  assert.equal(advanceReveal('Hello wor', 5, 5, false), 5);
  // once whitespace follows, the word is complete
  assert.equal(advanceReveal('Hello world ', 5, 5, false), 'Hello world'.length);
  // when the response is final the last word is shown
  assert.equal(advanceReveal('Hello wor', 5, 5, true), 'Hello wor'.length);
});

test('chunks arriving at arbitrary boundaries reveal in order without duplicates or loss', () => {
  const chunks = [];
  for (let i = 0; i < SAMPLE.length; ) {
    const n = 1 + ((i * 7) % 11); // deterministic uneven sizes, often splitting words
    chunks.push(SAMPLE.slice(i, i + n));
    i += n;
  }
  let received = '';
  let len = 0;
  for (const c of chunks) {
    received += c;
    len = advanceReveal(received, len, 1000, false);
    assert.ok(received.startsWith(received.slice(0, len)));
    assert.equal(received.slice(0, len).trimEnd(), received.slice(0, len), 'no dangling whitespace/partial word');
  }
  len = advanceReveal(received, len, 1000, true);
  assert.equal(received.slice(0, len), SAMPLE);
});

test('pace is steady: one word per tick, speeding up only gently for a long backlog', () => {
  assert.equal(wordsPerTick(0), 1);
  assert.equal(wordsPerTick(60), 1);           // ordinary answers: one word at a time
  assert.equal(wordsPerTick(150), 2);
  assert.equal(wordsPerTick(300), 3);
  assert.equal(wordsPerTick(1_000_000), 4);    // never a burst
  // a 400-word answer finishes in about 13 s at 70 ms per tick
  let backlog = 400; let ticks = 0;
  while (backlog > 0 && ticks < 10000) { backlog -= wordsPerTick(backlog); ticks += 1; }
  assert.ok(ticks * 70 < 15000, `took ${ticks * 70} ms`);
});

test('commonPrefixLength lets a replaced final text keep what was already shown', () => {
  assert.equal(commonPrefixLength('Hello wor', 'Hello world'), 9);
  assert.equal(commonPrefixLength('abc', 'xyz'), 0);
});

test('sliceSegmentsByWords shares one word budget and keeps inner whitespace', () => {
  const segs = ['One two three', 'four five', 'six'];
  assert.deepEqual(sliceSegmentsByWords(segs, 0), ['', '', '']);
  assert.deepEqual(sliceSegmentsByWords(segs, 2), ['One two', '', '']);
  assert.deepEqual(sliceSegmentsByWords(segs, 4), ['One two three', 'four', '']);
  assert.deepEqual(sliceSegmentsByWords(segs, 99), segs);
  assert.deepEqual(sliceSegmentsByWords(['a\n\nb  c'], 2), ['a\n\nb']);
});
