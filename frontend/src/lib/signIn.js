/**
 * src/lib/signIn.js
 * The small, testable rules behind the sign-in page: which accounts are welcome, what to say when sign-in
 * does not work, and whether someone probably has a saved session. No Firebase in here.
 */

/** Thrown after sign-in when the chosen account is not from an allowed email domain. */
export class DomainNotAllowedError extends Error {
  constructor(domains = []) {
    super('This account is not from an allowed email domain.');
    this.name = 'DomainNotAllowedError';
    this.domains = domains;
  }
}

/** True when `email` is at one of `domains` (exact domain, any case). An empty list allows everyone. */
export function emailAllowed(email, domains = []) {
  if (!domains.length) return true;
  const text = String(email || '').trim().toLowerCase();
  const at = text.lastIndexOf('@');
  return at > 0 && domains.map((d) => d.toLowerCase()).includes(text.slice(at + 1));
}

const SILENT = new Set(['auth/popup-closed-by-user', 'auth/cancelled-popup-request', 'auth/user-cancelled']);

/**
 * What to tell the person when sign-in did not finish. '' means say nothing: closing the Google window
 * yourself is not an error.
 */
export function signInMessage(err, domains = []) {
  if (err instanceof DomainNotAllowedError || err?.name === 'DomainNotAllowedError') {
    const list = (err.domains?.length ? err.domains : domains).map((d) => `@${d}`).join(' or ');
    return list ? `Please sign in with your Econz account (${list}).` : 'Please sign in with your Econz account.';
  }
  const code = err?.code || '';
  if (SILENT.has(code)) return '';
  if (code === 'auth/popup-blocked') return 'Your browser blocked the sign-in window. Allow pop-ups for this site, then try again.';
  if (code === 'auth/network-request-failed') return "Couldn't reach the sign-in service. Check your connection and try again.";
  if (code === 'auth/unauthorized-domain') return "This address isn't authorised for sign-in yet. Please contact the administrator.";
  if (code === 'auth/too-many-requests') return 'Too many attempts. Please wait a moment and try again.';
  if (/not configured|unavailable|could not reach the server/i.test(err?.message || '')) {
    return 'Sign-in is temporarily unavailable. Please contact the administrator.';
  }
  return "Sign-in didn't work. Please try again, or contact the administrator.";
}

const SESSION_HINT_KEY = 'econz:had-session';

function hintStore(storage) {
  return storage || (typeof localStorage !== 'undefined' ? localStorage : null);
}

/**
 * Whether this browser probably holds a signed-in session. Firebase keeps the real one in IndexedDB, which
 * cannot be read quickly, so the app leaves its own marker (see rememberSession). Used only to choose what to
 * show while the real check finishes: a returning user sees a spinner, a new visitor sees the sign-in page
 * straight away instead of waiting.
 */
export function likelySignedIn(storage) {
  try {
    return hintStore(storage)?.getItem(SESSION_HINT_KEY) === '1';
  } catch {
    return false;                                // storage can be blocked (private windows): a new visitor
  }
}

/** Record that someone is signed in (or not) so the next visit knows what to expect. Never throws. */
export function rememberSession(signedIn, storage) {
  try {
    const store = hintStore(storage);
    if (!store) return;
    if (signedIn) store.setItem(SESSION_HINT_KEY, '1');
    else store.removeItem(SESSION_HINT_KEY);
  } catch {
    /* a blocked store just means no hint */
  }
}
