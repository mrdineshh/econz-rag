import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

import { BRAND } from '../src/lib/brand.js';
import { LOGO_PATHS } from '../src/lib/brandPaths.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const read = (file) => fs.readFileSync(path.join(ROOT, file), 'utf8');

function filesUnder(dir) {
  return fs.readdirSync(path.join(ROOT, dir), { withFileTypes: true }).flatMap((entry) => {
    const file = `${dir}/${entry.name}`;
    return entry.isDirectory() ? filesUnder(file) : [file];
  });
}
const SOURCES = [...filesUnder('src').filter((f) => /\.(js|jsx|css)$/.test(f)), 'index.html', 'public/manifest.webmanifest', 'public/favicon.svg'];

test('the product is named once, and the page, the installed app and the tab icon agree with it', () => {
  assert.equal(BRAND.name, 'Repository AI');
  const html = read('index.html');
  assert.match(html, /<title>Repository AI<\/title>/);
  assert.match(html, /<link rel="icon" type="image\/svg\+xml" href="\/favicon\.svg" \/>/);
  const manifest = JSON.parse(read('public/manifest.webmanifest'));
  assert.equal(manifest.name, BRAND.name);
  assert.equal(manifest.short_name, BRAND.name);
  for (const icon of manifest.icons) assert.ok(fs.existsSync(path.join(ROOT, 'public', icon.src)), icon.src);
});

test('the tab icon is drawn from the same shapes as the logo in the app', () => {
  const favicon = read('public/favicon.svg');
  assert.ok(favicon.includes(LOGO_PATHS.markInk));
  assert.ok(favicon.includes(LOGO_PATHS.markSpark));
});

test('no old product name or old logo is left anywhere in the frontend', () => {
  const offenders = SOURCES.filter((f) => /econz[ _-]?(ai|intelligence|enterprise intelligence)|econz-logo/i.test(read(f)));
  assert.deepEqual(offenders, []);
  assert.equal(fs.existsSync(path.join(ROOT, 'public/econz-logo.png')), false);
});

test('there is no decorative sparkle or star: the only one is the logo\'s own', () => {
  const offenders = SOURCES.filter((f) => /name="sparkle"|sparkle:|badge-sparkle|robot-success-spark|[✨✦✧★⭐🌟]/u.test(read(f)));
  assert.deepEqual(offenders, []);
});

test('the brand palette is defined once, as tokens', () => {
  const css = read('src/index.css');
  for (const [token, value] of [['coral', '#e9654b'], ['charcoal', '#17171b'], ['white', '#ffffff'], ['off-white', '#f7f6f4']]) {
    assert.match(css, new RegExp(`--brand-${token}: ${value};`));
  }
  assert.match(css, /--ui-accent: var\(--brand-coral\);/);
});
