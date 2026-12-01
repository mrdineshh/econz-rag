/**
 * src/lib/theme.js
 * Light, dark, or "follow my device". The choice is kept in this browser; index.html applies it before the first paint so the page
 * never flashes the other theme. Every colour comes from tokens in index.css, so a theme is only a set of token values.
 */

export const THEME_KEY = 'econz.theme';
export const THEME_CHOICES = [
  { value: 'light', label: 'Light', icon: 'sun' },
  { value: 'dark', label: 'Dark', icon: 'moon' },
  { value: 'system', label: 'System', icon: 'screen' },
];

export function resolveTheme(choice, prefersDark = false) {
  if (choice === 'dark') return 'dark';
  if (choice === 'system') return prefersDark ? 'dark' : 'light';
  return 'light';
}

export function loadTheme(storage = globalThis.localStorage) {
  try {
    const saved = storage?.getItem(THEME_KEY);
    return THEME_CHOICES.some((t) => t.value === saved) ? saved : 'light';
  } catch {
    return 'light';
  }
}

export function applyTheme(choice, { storage = globalThis.localStorage, doc = globalThis.document, win = globalThis.window } = {}) {
  try { storage?.setItem(THEME_KEY, choice); } catch { /* private window: the choice lasts until the tab closes */ }
  if (!doc) return 'light';
  const theme = resolveTheme(choice, Boolean(win?.matchMedia?.('(prefers-color-scheme: dark)').matches));
  doc.documentElement.dataset.theme = theme;
  return theme;
}
