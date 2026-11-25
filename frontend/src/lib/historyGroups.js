/**
 * src/lib/historyGroups.js
 * The conversation list, grouped the way people look for things: Today, Yesterday, the last week, the last month, then older. The order the
 * server gave (newest first) is kept inside each group. A conversation with no date (one just started in the browser) is "Today".
 */

export const GROUP_ORDER = ['Today', 'Yesterday', 'Previous 7 days', 'Previous 30 days', 'Older'];

const DAY = 24 * 60 * 60 * 1000;

function startOfDay(date) {
  return new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();
}

/** Which group a date belongs to, counted in calendar days from `now` (so 23:59 yesterday is Yesterday, not Today). */
export function groupFor(when, now = new Date()) {
  const date = when instanceof Date ? when : new Date(when);
  if (!when || Number.isNaN(date.getTime())) return 'Today';
  const days = Math.floor((startOfDay(now) - startOfDay(date)) / DAY);
  if (days <= 0) return 'Today';
  if (days === 1) return 'Yesterday';
  if (days <= 7) return 'Previous 7 days';
  if (days <= 30) return 'Previous 30 days';
  return 'Older';
}

/** [{ label, items }] in display order, only the groups that have something in them. */
export function groupSessions(sessions = [], now = new Date()) {
  const buckets = new Map(GROUP_ORDER.map((label) => [label, []]));
  for (const session of sessions) buckets.get(groupFor(session.updatedAt, now)).push(session);
  return GROUP_ORDER.filter((label) => buckets.get(label).length).map((label) => ({ label, items: buckets.get(label) }));
}

/** Conversations whose name contains every word typed (any order, any case). An empty search keeps them all. */
export function filterSessions(sessions, query) {
  const words = String(query || '').toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return sessions;
  return (sessions || []).filter((s) => {
    const title = String(s?.title || '').toLowerCase();
    return words.every((w) => title.includes(w));
  });
}

/** The search box only earns its space once there is a list to search. */
export const SEARCH_MIN_SESSIONS = 6;
