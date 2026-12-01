import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { THEME_KEY, applyTheme, loadTheme, resolveTheme } from '../src/lib/theme.js';

const read = (p) => fs.readFileSync(new URL(p, import.meta.url), 'utf8');
const css = read('../src/index.css').replace(/\r\n/g, '\n');
const html = read('../index.html');
const main = read('../src/main.jsx');

test('light is the default; dark applies only when the person chooses it, or chooses to follow the device', () => {
  assert.equal(resolveTheme('light', true), 'light');                          // a device in dark mode does not override the choice
  assert.equal(resolveTheme('dark', false), 'dark');
  assert.equal(resolveTheme('system', true), 'dark');
  assert.equal(resolveTheme('system', false), 'light');
  assert.equal(loadTheme({ getItem: () => null }), 'light');
  assert.equal(loadTheme({ getItem: () => 'nonsense' }), 'light');
});

test('the choice is remembered and applied to the page', () => {
  const box = new Map();
  const doc = { documentElement: { dataset: {} } };
  applyTheme('dark', { storage: { setItem: (k, v) => box.set(k, v) }, doc, win: {} });
  assert.equal(box.get(THEME_KEY), 'dark');
  assert.equal(doc.documentElement.dataset.theme, 'dark');
});

test('the page sets the theme before first paint, and the stylesheet never switches by itself', () => {
  assert.match(html, /localStorage\.getItem\('econz\.theme'\)/);
  assert.match(css, /:root\[data-theme='dark'\] \{/);
  assert.doesNotMatch(css, /prefers-color-scheme/);
});

test('the fonts come with the app: nothing is fetched from Google, so the type is the same for everyone', () => {
  assert.doesNotMatch(html, /fonts\.googleapis|fonts\.gstatic/);
  assert.doesNotMatch(css, /@import|https?:\/\/fonts\./);
  assert.match(main, /@fontsource-variable\/manrope/);
  assert.match(main, /@fontsource-variable\/inter/);                                  // the fallback
  assert.match(css, /--font-sans: 'Manrope Variable', 'Inter Variable'/);
});

test('the stylesheet is one design system, solid and without blur, with a light and a dark value for the main colours', () => {
  const system = css.slice(css.indexOf('THE DESIGN SYSTEM'));
  assert.ok(system.length > 0 && css.trimEnd().endsWith(system.trimEnd()));
  assert.match(system, /\* \{ -webkit-backdrop-filter: none !important; backdrop-filter: none !important; \}/);
  for (const token of ['--ui-bg', '--ui-surface', '--ui-text', '--ui-accent']) {
    assert.equal((system.match(new RegExp(`^\\s*${token}:`, 'gm')) || []).length, 2, `${token} has a light and a dark value`);
  }
});
