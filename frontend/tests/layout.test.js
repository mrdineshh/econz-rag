import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { CONTEXT_INLINE_MIN, SIDEBAR_INLINE_MIN, isOverlay, panelChange } from '../src/lib/layout.js';

test('zooming in (a narrower window) closes the panel that would start to float, and zooming out opens it again', () => {
  assert.deepEqual(panelChange(1920, 1536), { context: null, sidebar: null });              // 125%: both still fit in the row
  assert.deepEqual(panelChange(1536, 1097), { context: false, sidebar: null });             // 175%: the right panel would float: closed
  assert.deepEqual(panelChange(1097, 768), { context: null, sidebar: false });              // 250%: the sidebar would float too
  assert.deepEqual(panelChange(768, 1920), { context: true, sidebar: true });               // back to 100%: both fit again
  assert.deepEqual(panelChange(1400, 1500), { context: null, sidebar: null });              // a resize that crosses nothing changes nothing
  assert.deepEqual(panelChange(1920, 640), { context: false, sidebar: false });             // one big jump closes both
});

test('a panel is an overlay exactly when it floats over the page', () => {
  assert.equal(isOverlay('context', CONTEXT_INLINE_MIN), false);
  assert.equal(isOverlay('context', CONTEXT_INLINE_MIN - 1), true);
  assert.equal(isOverlay('sidebar', SIDEBAR_INLINE_MIN), false);
  assert.equal(isOverlay('sidebar', SIDEBAR_INLINE_MIN - 1), true);
});

test('the stylesheet keeps the robot fixed and small, thin scrollbars, and no leftover drag rules', () => {
  const css = fs.readFileSync(new URL('../src/index.css', import.meta.url), 'utf8');
  assert.doesNotMatch(css, /is-dragging|is-floating|cursor: grab/);                        // the robot is not movable
  assert.match(css, /\.composer-robot \{ position: static;/);                              // it sits in the chat box's row, not above it
  assert.doesNotMatch(css, /^\* \{ scrollbar-width/m);                                     // that rule makes Chrome draw its own bar with arrows
  assert.match(css, /::-webkit-scrollbar-button \{ display: none;/);                       // our slim bar has no arrow buttons
  assert.match(css, /@supports not selector\(::-webkit-scrollbar\) \{ \* \{ scrollbar-width: thin;/);   // other browsers get a slim bar too
  assert.match(css, /\.thread, \.context-panel, \.history-list, \.admin-page, \.profile-panel \{ scrollbar-gutter: stable; \}/);
  assert.match(css, /\.panel-scrim \{ position: absolute; inset: 0;/);                     // a floating panel dims the page behind it
  assert.match(css, /--teal-500: #1da497/);                                                // the brand teal is unchanged, with shades beside it
  assert.match(css, /--navy-900: #001f3e/);
});

test('the widths in the code are the widths of the media queries in the stylesheet', () => {
  const css = fs.readFileSync(new URL('../src/index.css', import.meta.url), 'utf8');
  assert.match(css, new RegExp(`@media \\(max-width: ${CONTEXT_INLINE_MIN - 1}px\\) \\{\\s*\\.context-panel \\{`));
  assert.match(css, new RegExp(`@media \\(max-width: ${SIDEBAR_INLINE_MIN - 1}px\\) \\{\\s*\\.sidebar \\{ position: absolute`));
});
