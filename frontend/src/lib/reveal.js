/**
 * src/lib/reveal.js
 * Pure helpers for revealing text progressively, about one word at a time.
 *
 * The reveal is a *display* concern: it never changes the text, only how much of it is shown.
 * Invariant (tested): the revealed string is always a prefix of the target, so once the reveal
 * finishes the output is character-for-character identical to the final response.
 */

const WORD = /\s*\S+/g;

/** Number of words in a string. */
export function countWords(text) {
  return (text.match(/\S+/g) || []).length;
}

/**
 * Advance the reveal by up to `words` complete words.
 *
 * A word counts as complete only if followed by whitespace (the stream may still be in the
 * middle of it) — unless `final` is true, in which case everything is complete.
 * Leading whitespace (spaces, newlines, paragraph breaks) is revealed together with the word
 * that follows it, so paragraph/list structure appears exactly when its first word does.
 * Once the end is reached on a `final` text, trailing whitespace is included.
 *
 * @returns {number} new revealed length (>= shownLen, <= text.length)
 */
export function advanceReveal(text, shownLen, words = 1, final = false) {
  let len = Math.min(Math.max(shownLen, 0), text.length);
  WORD.lastIndex = len;
  let advanced = 0;
  let m;
  while (advanced < words && (m = WORD.exec(text)) !== null) {
    const end = m.index + m[0].length;
    const complete = final || end < text.length;
    if (!complete) break;
    len = end;
    advanced += 1;
  }
  if (final && len < text.length && !/\S/.test(text.slice(len))) {
    len = text.length; // only trailing whitespace remains: finish together with the last word
  }
  return len;
}

/**
 * Words to reveal per tick. One word per tick (a steady, readable pace) for ordinary answers;
 * only a long unrevealed backlog speeds it up, and in small steps (at most 4 words per tick), so
 * the text always reads as typing rather than appearing in bursts.
 */
export function wordsPerTick(backlogWords) {
  if (backlogWords <= 60) return 1;
  if (backlogWords <= 150) return 2;
  if (backlogWords <= 300) return 3;
  return 4;
}

/** Length of the longest common prefix of two strings. */
export function commonPrefixLength(a, b) {
  const n = Math.min(a.length, b.length);
  let i = 0;
  while (i < n && a.charCodeAt(i) === b.charCodeAt(i)) i += 1;
  return i;
}

/**
 * Take at most `limit` words from a list of text segments, preserving the original
 * whitespace inside each segment. Used to reveal structured content (pitch sections) with
 * one shared word budget.
 *
 * @returns {string[]} visible text per segment (same length/order as `segments`)
 */
export function sliceSegmentsByWords(segments, limit) {
  let remaining = limit;
  return segments.map((seg) => {
    if (remaining <= 0) return '';
    const total = countWords(seg);
    if (total <= remaining) {
      remaining -= total;
      return seg;
    }
    const len = advanceReveal(seg, 0, remaining, true);
    remaining = 0;
    return seg.slice(0, len).replace(/\s+$/, '');
  });
}
