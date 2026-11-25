import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const SRC = new URL('../src/', import.meta.url);
const RAW = /#[0-9a-fA-F]{3,8}\b|rgba?\([^)]*\)/g;

test('every colour in a stylesheet rule is a token (only token definitions and the theme block hold raw values)', () => {
  const lines = fs.readFileSync(new URL('index.css', SRC), 'utf8').split(/\r?\n/);
  const theme = lines.findIndex((l) => l.includes('THE THEME: one blue'));
  assert.ok(theme > 0);
  const offenders = [];
  lines.slice(0, theme).forEach((line, i) => {
    if (/^\s*--[\w-]+\s*:/.test(line)) return;                // a token definition
    const found = line.match(RAW);
    if (found) offenders.push(`line ${i + 1}: ${found.join(' ')}`);
  });
  assert.deepEqual(offenders, [], `raw colours found; add a token and use var(--name):\n${offenders.join('\n')}`);
});

test('every var(--token) used in the stylesheet is defined', () => {
  const css = fs.readFileSync(new URL('index.css', SRC), 'utf8');
  const defined = new Set([...css.matchAll(/(--[\w-]+)\s*:/g)].map((m) => m[1]));
  const missing = [...new Set([...css.matchAll(/var\((--[\w-]+)/g)].map((m) => m[1]))].filter((n) => !defined.has(n));
  assert.deepEqual(missing, []);
});

test('components hold no raw colours except the brand logos, the mascot palette and the one favicon-style illustration set', () => {
  const allowed = new Set(['BrandLogos.jsx', 'Robot.jsx']);
  const offenders = [];
  const walk = (dir) => {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) walk(full);
      else if (/\.(jsx|js)$/.test(entry.name) && !allowed.has(entry.name)) {
        const found = fs.readFileSync(full, 'utf8').match(RAW);
        if (found) offenders.push(`${entry.name}: ${found.slice(0, 3).join(' ')}`);
      }
    }
  };
  walk(new URL('./', SRC).pathname.replace(/^\/([A-Za-z]:)/, '$1').replace(/%20/g, ' '));
  assert.deepEqual(offenders, []);
});
