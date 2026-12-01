/**
 * src/lib/requests.js
 * Small helpers for the administrator's "use case requests" inbox: who is waiting, how to answer them,
 * and what to say when new ones arrive.
 */

import { BRAND } from './brand.js';

/** "Asha (asha@econz.net)", "asha@econz.net", or "A user" when nothing is known. */
export function whoIsWaiting({ user_name: name, user_email: email } = {}) {
  if (name && email) return `${name} (${email})`;
  return name || email || 'A user';
}

/** A ready-to-send email to the person who asked, or '' when there is no address to send to. */
export function requestMailto({ user_name: name, user_email: email, request } = {}) {
  if (!email) return '';
  const first = (name || '').trim().split(/\s+/)[0] || 'there';
  const subject = `Your ${BRAND.name} use case request`;
  const body = `Hi ${first},\n\nYou asked ${BRAND.name} for a use case on:\n"${(request || '').trim()}"\n\n`;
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

const nameAndIndustry = ({ title, industry }) => (industry ? `${title} (${industry})` : title);

/**
 * What to tell a user when use cases were added to the library: their names and industries. A use case that matches something the person
 * asked for is said first. '' when nothing is new.
 */
export function noticeToast(newItems = []) {
  const items = Array.isArray(newItems) ? newItems.filter((n) => n && n.title) : [];
  if (!items.length) return '';
  const mine = items.filter((n) => n.asked_by_you);
  const shown = (mine.length ? mine : items).slice(0, 2).map(nameAndIndustry).join(', ');
  const more = (mine.length ? items.length - Math.min(mine.length, 2) : items.length - 2);
  const tail = more > 0 ? ` and ${more} more` : '';
  if (mine.length) {
    return `${mine.length === 1 ? 'A use case you asked for is now in the library' : 'Use cases you asked for are now in the library'}: ${shown}${tail}`;
  }
  return `New in the library: ${shown}${tail}`;
}

/** "5 Dec" for the day the kept text is deleted, or '' when there is none. */
export function keptUntil(iso) {
  if (!iso) return '';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleDateString(undefined, { day: 'numeric', month: 'short' });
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
