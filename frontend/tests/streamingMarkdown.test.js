import test from 'node:test';
import assert from 'node:assert/strict';
import { stabilizePartialMarkdown as s } from '../src/lib/streamingMarkdown.js';

test('complete text passes through unchanged', () => {
  const md = '### Title\n\nSome **bold** and `code` and [link](https://x.y).\n\n- a\n- b\n';
  assert.equal(s(md), md);
});

test('dangling bold is closed so the partial word renders bold instead of showing asterisks', () => {
  assert.equal(s('Intro **Kei'), 'Intro **Kei**');
  assert.equal(s('Intro **'), 'Intro ');            // a bare opener is hidden
});

test('dangling inline code and italic markers are closed or hidden', () => {
  assert.equal(s('Use `fo'), 'Use `fo`');
  assert.equal(s('Use *emph'), 'Use *emph*');
});

test('a half-typed link is hidden until it is complete', () => {
  assert.equal(s('See [the guide'), 'See ');
  assert.equal(s('See [the guide](https://exa'), 'See ');
  assert.equal(s('See [the guide](https://example.com)'), 'See [the guide](https://example.com)');
});

test('only the last line is adjusted; earlier lines are untouched', () => {
  assert.equal(s('keep **this\nand **that'), 'keep **this\nand **that**');
});

test('open code fences are left for the renderer (partial block is fine)', () => {
  const md = 'Before\n```js\nconst a = **1';
  assert.equal(s(md), md);
});

test('a table is held back until header and separator exist, then rows appear when whole', () => {
  assert.equal(s('Intro\n\n| A | B |'), 'Intro\n\n');
  assert.equal(s('Intro\n\n| A | B |\n'), 'Intro\n\n');
  assert.equal(s('Intro\n\n| A | B |\n|---|--'), 'Intro\n\n');
  assert.equal(s('| A | B |\n|---|---|\n'), '| A | B |\n|---|---|\n');
  assert.equal(s('| A | B |\n|---|---|\n| 1 | 2 |'), '| A | B |\n|---|---|\n| 1 | 2 |');
  assert.equal(s('| A | B |\n|---|---|\n| 1 | 2'), '| A | B |\n|---|---|\n');
});

test('empty input', () => {
  assert.equal(s(''), '');
  assert.equal(s(undefined), '');
});

import { stripLegacyMarkers } from '../src/lib/streamingMarkdown.js';

test('saved answers never show the old inline markers', () => {
  const saved = '- **Challenge:** *(not confirmed by the documents)* Needs.\n- **Solution:** Plan. *(inferred)* More. *(inferred)*';
  assert.equal(stripLegacyMarkers(saved), '- **Challenge:** Needs.\n- **Solution:** Plan. More.');
  assert.equal(stripLegacyMarkers('Nothing to remove'), 'Nothing to remove');
  assert.equal(stripLegacyMarkers(null), null);
});

test('an older saved answer loses the list of document names, and nothing else', () => {
  const saved = '### Fraud detection\n- **Outcome:** Fewer losses.\n\n### Also in the knowledge base\n- BFSI One Pager\n- EMAIL-001_Templates.pdf';
  assert.equal(stripLegacyMarkers(saved).trim(), '### Fraud detection\n- **Outcome:** Fewer losses.');
  const kept = stripLegacyMarkers('### Also in the knowledge base\n- A\n\nAsk me for more.');
  assert.equal(kept.trim(), 'Ask me for more.');
});

test('a heading mark that has no words yet is not shown as "###"', () => {
  assert.equal(s('Done.\n\n###'), 'Done.\n\n');
  assert.equal(s('Done.\n\n### Next'), 'Done.\n\n### Next');
});
