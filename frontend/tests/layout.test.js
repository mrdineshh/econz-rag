import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { SIDEBAR_INLINE_MIN, isOverlay, panelChange } from '../src/lib/layout.js';

test('zooming in (a narrower window) folds the sidebar when it would float, and zooming out opens it again', () => {
  assert.deepEqual(panelChange(1920, 1097), { sidebar: null });
  assert.deepEqual(panelChange(1097, 768), { sidebar: false });
  assert.deepEqual(panelChange(768, 1920), { sidebar: true });
});

test('the sidebar is an overlay exactly when it floats over the page', () => {
  assert.equal(isOverlay('sidebar', SIDEBAR_INLINE_MIN), false);
  assert.equal(isOverlay('sidebar', SIDEBAR_INLINE_MIN - 1), true);
});

test('the stylesheet keeps the robot fixed and small, slim scrollbars, and no leftover drag rules', () => {
  const css = fs.readFileSync(new URL('../src/index.css', import.meta.url), 'utf8');
  assert.doesNotMatch(css, /is-dragging|is-floating|cursor: grab/);
  assert.match(css, /\.composer-robot \{ position: static;/);
  assert.doesNotMatch(css, /^\* \{ scrollbar-width/m);
  assert.match(css, /::-webkit-scrollbar-button \{ display: none;/);
  assert.match(css, /@supports not selector\(::-webkit-scrollbar\) \{ \* \{ scrollbar-width: thin;/);
  assert.match(css, /\.panel-scrim \{ position: absolute; inset: 0;/);
});

test('the width in the code is the width of the media query in the stylesheet', () => {
  const css = fs.readFileSync(new URL('../src/index.css', import.meta.url), 'utf8').replace(/\r\n/g, '\n');
  assert.match(css, new RegExp(`@media \\(max-width: ${SIDEBAR_INLINE_MIN - 1}px\\) \\{\\s*\\.sidebar \\{ position: absolute`));
});
