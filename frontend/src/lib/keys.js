/**
 * src/lib/keys.js
 * Keyboard rules shared by the text boxes.
 */

/** Enter sends; Shift+Enter (a new line) and Enter while an input method is composing do not. */
export function isSubmitKey(e) {
  return e.key === 'Enter' && !e.shiftKey && !e.nativeEvent?.isComposing && !e.isComposing;
}
