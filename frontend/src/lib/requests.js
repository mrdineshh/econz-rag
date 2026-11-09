/**
 * src/lib/requests.js
 * Small helpers for the administrator's "use case requests" inbox: who is waiting, how to answer them,
 * and what to say when new ones arrive.
 */

/** "Asha (asha@econz.net)", "asha@econz.net", or "A user" when nothing is known. */
export function whoIsWaiting({ user_name: name, user_email: email } = {}) {
  if (name && email) return `${name} (${email})`;
  return name || email || 'A user';
}

/** A ready-to-send email to the person who asked, or '' when there is no address to send to. */
export function requestMailto({ user_name: name, user_email: email, request } = {}) {
  if (!email) return '';
  const first = (name || '').trim().split(/\s+/)[0] || 'there';
  const subject = 'Your Econz Intelligence use case request';
  const body = `Hi ${first},\n\nYou asked Econz Intelligence for a use case on:\n"${(request || '').trim()}"\n\n`;
  return `mailto:${email}?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`;
}

/** The line shown when the administrator opens the app or when the count goes up. '' when there is nothing to say. */
export function waitingToast(count, previous = null) {
  if (!count) return '';
  if (previous === null) return count === 1 ? '1 use case request is waiting for you' : `${count} use case requests are waiting for you`;
  const added = count - previous;
  if (added <= 0) return '';
  return added === 1 ? 'A new use case request is waiting for you' : `${added} new use case requests are waiting for you`;
}

/** "Asked 3 times" / "Also asked by 2 others", or '' when it is a single, single-person request. */
export function demandNote({ asked_count: times = 1, also_asked_by: others = 0 } = {}) {
  const parts = [];
  if (times > 1) parts.push(`Asked ${times} times`);
  if (others > 0) parts.push(`also asked by ${others} ${others === 1 ? 'other person' : 'other people'}`);
  if (!parts.length) return '';
  const text = parts.join(', ');
  return text.charAt(0).toUpperCase() + text.slice(1);
}
