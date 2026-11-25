/**
 * src/lib/layout.js
 * When the window gets narrower (the screen is small, or the browser is zoomed in: 200% zoom halves the width in CSS pixels), the side panels
 * must stop sharing the row with the conversation and become overlays instead, or the page is squeezed and things overlap. These widths are the
 * same as the media queries in index.css.
 */

export const CONTEXT_INLINE_MIN = 1280;     // from this width the right-hand panel sits in the row; below it, it floats over the page
export const SIDEBAR_INLINE_MIN = 1000;     // the same for the conversation list on the left

/**
 * What to do with the two panels when the width goes from `before` to `after`: { context, sidebar }, each true (open it), false (close it) or
 * null (leave it as the person left it). A panel is closed when it would start to float, and opened again when it fits in the row once more.
 */
export function panelChange(before, after) {
  const cross = (min) => {
    if (before >= min && after < min) return false;
    if (before < min && after >= min) return true;
    return null;
  };
  return { context: cross(CONTEXT_INLINE_MIN), sidebar: cross(SIDEBAR_INLINE_MIN) };
}

/** Whether a panel that is open is floating over the conversation at this width (so a click outside should close it). */
export function isOverlay(panel, width) {
  return width < (panel === 'sidebar' ? SIDEBAR_INLINE_MIN : CONTEXT_INLINE_MIN);
}
