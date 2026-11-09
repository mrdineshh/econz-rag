/**
 * src/lib/reviews.js
 * Wording for the administrator's answer reviews: what the user said about an answer, and where the review stands.
 */

/** "Helpful" / "Not helpful" for what the user pressed. */
export function ratingLabel(rating) {
  return rating === 'up' ? 'Helpful' : 'Not helpful';
}

/** Where the administrator's review stands. */
export function verdictLabel(status) {
  if (status === 'correct') return 'Confirmed correct';
  if (status === 'wrong') return 'Marked wrong';
  return 'Waiting for review';
}

/** "asha@econz.net found this not helpful", or "A user found this helpful" when the address is unknown. */
export function reviewHeadline({ user_email: email, user_rating: rating } = {}) {
  return `${email || 'A user'} found this ${rating === 'up' ? 'helpful' : 'not helpful'}`;
}

/** The answer's sources as one line, or '' when there are none. */
export function sourcesLine(sources = []) {
  const list = (sources || []).filter(Boolean);
  if (!list.length) return '';
  return `Sources: ${list.join('; ')}`;
}
