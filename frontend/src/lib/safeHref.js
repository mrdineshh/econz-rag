/**
 * src/lib/safeHref.js
 * Link targets come from model output and knowledge-base text, so they are untrusted.
 * Only web, mail and same-site-relative links may become clickable; anything else
 * (`javascript:`, `data:`, `vbscript:`, …) is rejected and shown as plain text instead.
 */

const ALLOWED_PROTOCOLS = new Set(['http:', 'https:', 'mailto:']);

/**
 * @param {string} href
 * @returns {string | null} the href when safe, otherwise null
 */
export function safeHref(href) {
  if (typeof href !== 'string') return null;
  // Browsers ignore ASCII whitespace/control characters inside the scheme ("java\nscript:").
  const cleaned = href.replace(/[\u0000- \u007f-\u009f]/g, '');
  if (!cleaned) return null;

  // Same-site relative reference: "/path", "#anchor", "?q" — but not protocol-relative "//host".
  if ((cleaned.startsWith('/') && !cleaned.startsWith('//')) || cleaned.startsWith('#') || cleaned.startsWith('?')) {
    return href.trim();
  }

  const scheme = /^([a-zA-Z][a-zA-Z0-9+.-]*):/.exec(cleaned);
  if (!scheme) return null; // "example.com/x" style or "//host": not trusted as a link
  return ALLOWED_PROTOCOLS.has(`${scheme[1].toLowerCase()}:`) ? href.trim() : null;
}
