import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';

const read = (p) => fs.readFileSync(new URL(p, import.meta.url), 'utf8');
const css = read('../src/index.css');
const html = read('../index.html');
const main = read('../src/main.jsx');

test('the app declares itself light only, so no browser or extension dark mode can recolour it', () => {
  assert.match(html, /<meta name="color-scheme" content="only light"/);
  assert.match(css, /:root \{ color-scheme: light; \}/);
  assert.doesNotMatch(css, /prefers-color-scheme/);                         // and it never switches to a second theme by itself
});

test('the fonts come with the app: nothing is fetched from Google, so the type is the same for everyone', () => {
  assert.doesNotMatch(html, /fonts\.googleapis|fonts\.gstatic/);
  assert.doesNotMatch(css, /@import|https?:\/\/fonts\./);
  assert.match(main, /@fontsource-variable\/inter/);
  assert.match(main, /@fontsource\/jetbrains-mono\/400\.css/);
  assert.match(css, /--font-sans: 'Inter Variable', 'Inter'/);
});

test('the blue canvas is solid, and the theme block is the last thing in the stylesheet', () => {
  const theme = css.slice(css.indexOf('THE THEME: one blue for everyone'));
  assert.ok(theme.length > 0 && css.trimEnd().endsWith(theme.trimEnd()));
  assert.match(theme, /body \{\s*background-color: #d6e5f0;/);              // an opaque colour under the gradients
  assert.match(theme, /html \{ background-color: #d9e7f1; \}/);
  assert.match(theme, /\* \{ -webkit-backdrop-filter: none !important; backdrop-filter: none !important; \}/);   // no blur: no panel depends on what is behind it
});

test('the panels are solid white, not translucent', () => {
  for (const name of ['--glass', '--glass-strong', '--bg-card', '--bg-sidebar', '--bg-surface']) {
    assert.match(css, new RegExp(`${name}: #ffffff`), `${name} should be solid white`);
  }
});

test('the meta theme colour of the installed app is the brand navy', () => {
  assert.match(html, /<meta name="theme-color" content="#001f3e"/);
});
