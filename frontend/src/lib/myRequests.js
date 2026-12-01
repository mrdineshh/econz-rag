/**
 * src/lib/myRequests.js
 *
 * What a person sees about the use cases they asked for: which ones the team has handled since they last looked, the one-line toast that says so,
 * and the status chip for each row. The "seen" list is a per-browser convenience (the requests themselves live on the server).
 */

const SEEN_KEY = 'econz.seenHandledRequests';

export function loadSeen() {
  try {
    const raw = JSON.parse(localStorage.getItem(SEEN_KEY) || '[]');
    return Array.isArray(raw) ? raw.filter((n) => Number.isInteger(n)) : [];
  } catch { return []; }
}

export function saveSeen(ids) {
  try { localStorage.setItem(SEEN_KEY, JSON.stringify([...new Set(ids)].slice(-200))); } catch { /* private window: it just shows as new again */ }
}

/** The handled requests this person has not looked at yet. */
export function unseenHandled(requests = [], seen = []) {
  const known = new Set(seen);
  return (requests || []).filter((r) => r && r.status === 'handled' && !known.has(r.id));
}

export function handledIds(requests = []) {
  return (requests || []).filter((r) => r && r.status === 'handled').map((r) => r.id);
}

/** One line for a toast: what was handled, and the team's note when there is one. */
export function handledToast(unseen = []) {
  if (!unseen.length) return '';
  const short = (s) => { const t = String(s || '').replace(/\s+/g, ' ').trim(); return t.length > 60 ? `${t.slice(0, 57).trimEnd()}...` : t; };
  if (unseen.length === 1) {
    const r = unseen[0];
    return `Your request "${short(r.request)}" has been added to the library.${r.note ? ` ${short(r.note)}` : ''}`;
  }
  return `${unseen.length} of your requests have been added to the library. Open "My requests" to read them.`;
}

export function statusChip(request) {
  return request?.status === 'handled' ? { text: 'Added to library', tone: 'on' } : { text: 'Waiting', tone: 'off' };
}
/** How a request reached the team, as the person sees it. */
export const SOURCE_LABELS = { automatic: 'Logged automatically', sent: 'Sent by you', rating: 'From your rating' };
