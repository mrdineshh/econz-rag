/**
 * src/lib/layout.js
 * When the window gets narrower (a small screen, or the browser zoomed in: 200% zoom halves the width in CSS pixels), the sidebar must
 * stop sharing the row with the conversation and become an overlay, or the page is squeezed. This width is the same as the media query
 * in index.css.
 */

export const SIDEBAR_INLINE_MIN = 1000;     // from this width the conversation list sits in the row; below it, it floats over the page

/** What to do with the sidebar when the width goes from `before` to `after`: { sidebar } true (open), false (close) or null (leave it). */
export function panelChange(before, after) {
  const cross = (min) => {
    if (before >= min && after < min) return false;
    if (before < min && after >= min) return true;
    return null;
  };
  return { sidebar: cross(SIDEBAR_INLINE_MIN) };
}

/** Whether an open sidebar is floating over the conversation at this width (so a click outside should close it). */
export function isOverlay(panel, width) {
  return panel === 'sidebar' && width < SIDEBAR_INLINE_MIN;
}
