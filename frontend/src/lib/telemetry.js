/**
 * src/lib/telemetry.js
 * The web app's own problems, sent to system health: crashes and code errors, failed or very slow server calls, and the last few clicks
 * before them. Only control names are kept for clicks (never typed text, never conversation names); the server removes anything private again.
 */

const MAX_CLICKS = 8;
const SLOW_MS = 20000;
const LIMIT_PER_PAGE = 25;
const REPORT_PATH = '/api/health/client';
// Calls that are slow by nature (answers, file reading, ingestion): their time is measured on the server.
const SLOW_BY_NATURE = /\/api\/(generate|deliverable|attachments|admin\/ingestion|admin\/health|conversation)/;

const clicks = [];
let sent = 0;
let send = null;
const seen = new Set();

/** A short, content-free name for what was clicked. */
export function clickLabel(el) {
  if (!el?.closest) return '';
  const target = el.closest('button, a, [role="button"], [role="tab"], [role="menuitem"], input, textarea, select, summary');
  if (!target) return '';
  const tag = target.tagName.toLowerCase();
  if (target.closest('.history-list, .thread-inner .markdown-content, .suggest-list')) return `${tag} in ${target.closest('.history-list') ? 'chat history' : 'conversation'}`;
  const name = target.getAttribute('aria-label') || target.id || target.getAttribute('title')
    || (tag === 'button' || target.getAttribute('role') ? (target.textContent || '').trim() : '') || target.className.toString().split(' ')[0] || '';
  return `${tag} "${String(name).replace(/\s+/g, ' ').slice(0, 40)}"`;
}

export function noteClick(label) {
  if (!label) return;
  clicks.push(label);
  while (clicks.length > MAX_CLICKS) clicks.shift();
}

export function recentClicks() {
  return [...clicks];
}

/** One report, unless the same one was already sent from this page. Never throws, never reports itself. */
export function report(kind, message, detail = '') {
  const key = `${kind}|${String(message).slice(0, 120)}`;
  if (!send || sent >= LIMIT_PER_PAGE || seen.has(key)) return false;
  seen.add(key);
  sent += 1;
  Promise.resolve(send({
    kind, message: String(message || '').slice(0, 300), detail: String(detail || '').slice(0, 2000),
    page: typeof window !== 'undefined' ? window.location.pathname : '', clicks: recentClicks(),
  })).catch(() => {});
  return true;
}

export function resetTelemetry() {
  clicks.length = 0;
  seen.clear();
  sent = 0;
  send = null;
}

/** Start listening. `getToken` gives the signed-in person's token; nothing is sent while signed out. */
export function startTelemetry(getToken, scope = window) {
  const plainFetch = scope.fetch.bind(scope);
  send = async (body) => {
    const token = await getToken();
    if (!token) return;
    await plainFetch(REPORT_PATH, { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` }, body: JSON.stringify(body), keepalive: true });
  };
  const onClick = (e) => noteClick(clickLabel(e.target));
  const onError = (e) => { if (e.message && e.message !== 'Script error.') report('web_error', e.message, e.error?.stack || `${e.filename}:${e.lineno}`); };
  const onReject = (e) => {
    const reason = e.reason;
    if (reason?.name === 'AbortError') return;
    report('web_error', reason?.message || String(reason), reason?.stack || '');
  };
  scope.addEventListener('click', onClick, true);
  scope.addEventListener('error', onError);
  scope.addEventListener('unhandledrejection', onReject);

  scope.fetch = async (input, init) => {
    const url = typeof input === 'string' ? input : input?.url || '';
    const watched = url.includes('/api/') && !url.includes(REPORT_PATH);
    const started = Date.now();
    const path = watched ? url.replace(/^https?:\/\/[^/]+/, '').split('?')[0].replace(/\/[0-9a-zA-Z_-]{12,}(?=\/|$)/g, '/:id').replace(/\/\d+(?=\/|$)/g, '/:id') : '';
    const method = (init?.method || 'GET').toUpperCase();
    try {
      const res = await plainFetch(input, init);
      if (watched && res.status >= 500) report('request_failed', `${method} ${path} answered ${res.status}`);
      else if (watched && Date.now() - started > SLOW_MS && !SLOW_BY_NATURE.test(path)) report('web_slow', `${method} ${path} took more than ${SLOW_MS / 1000} seconds`);
      return res;
    } catch (err) {
      if (watched && err?.name !== 'AbortError' && scope.navigator?.onLine !== false) report('request_failed', `${method} ${path} could not reach the server`, err?.message);
      throw err;
    }
  };

  return () => {
    scope.fetch = plainFetch;
    scope.removeEventListener('click', onClick, true);
    scope.removeEventListener('error', onError);
    scope.removeEventListener('unhandledrejection', onReject);
    send = null;
  };
}
