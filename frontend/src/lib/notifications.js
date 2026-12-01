/**
 * src/lib/notifications.js
 * The pure parts of notifications: what is new since the last look, when it happened, where a click goes, and the desktop pop-up.
 * Desktop pop-ups only appear while the app is open in a tab (it may be in the background).
 */

/** Items that arrived since the last look: unread, and not seen by this page before. The first look announces nothing. */
export function newArrivals(items, knownIds) {
  if (!knownIds) return [];
  return (items || []).filter((n) => !n.read && !knownIds.has(n.id));
}

export function idsOf(items) {
  return new Set((items || []).map((n) => n.id));
}

/** "just now", "5 min ago", "3 h ago", "2 days ago", then the date. Times without a zone are UTC (the server stores UTC). */
export function timeAgo(value, now = Date.now()) {
  if (!value) return '';
  const text = String(value).replace(' ', 'T');
  const at = new Date(/(Z|[+-]\d\d:?\d\d)$/.test(text) ? text : `${text}Z`);
  if (Number.isNaN(at.getTime())) return '';
  const minutes = Math.max(0, Math.round((now - at.getTime()) / 60000));
  if (minutes < 1) return 'just now';
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  const days = Math.round(hours / 24);
  if (days <= 7) return `${days} day${days === 1 ? '' : 's'} ago`;
  return at.toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' });
}

/** "console:requests" -> { view: 'console', tab: 'requests' }. Anything unknown goes nowhere. */
export function linkTarget(link) {
  const [view, tab] = String(link || '').split(':');
  if (view === 'console' && ['ingestion', 'requests', 'bugs', 'users', 'health'].includes(tab)) return { view, tab };
  if (view === 'profile' && ['account', 'requests'].includes(tab)) return { view, tab };
  return null;
}

export const KIND_ICONS = Object.freeze({ request: 'inbox', bug: 'bug', resolved: 'check', health: 'pulse', role: 'shield', summary: 'chart' });

export function desktopSupported(scope = globalThis) {
  return typeof scope.Notification === 'function';
}

/** 'granted' | 'denied' | 'default' | 'unsupported'. */
export function desktopPermission(scope = globalThis) {
  return desktopSupported(scope) ? scope.Notification.permission : 'unsupported';
}

export async function askDesktopPermission(scope = globalThis) {
  if (!desktopSupported(scope)) return 'unsupported';
  try {
    return await scope.Notification.requestPermission();
  } catch {
    return desktopPermission(scope);
  }
}

/** Show up to three pop-ups (a burst of many becomes one summary). Returns how many were shown. Never throws. */
export function showDesktop(arrivals, { onClick, scope = globalThis } = {}) {
  if (!arrivals.length || desktopPermission(scope) !== 'granted') return 0;
  const list = arrivals.length > 3
    ? [{ id: 'many', title: `${arrivals.length} new notifications`, body: 'Open Repository AI to read them.' }]
    : arrivals;
  let shown = 0;
  for (const n of list) {
    try {
      const popup = new scope.Notification(n.title, { body: n.body || '', icon: '/icon-192.png', tag: `repository-ai-${n.id}` });
      popup.onclick = () => { scope.focus?.(); onClick?.(n); popup.close?.(); };
      shown += 1;
    } catch { /* some browsers refuse outside a service worker: the in-app list still has it */ }
  }
  return shown;
}
