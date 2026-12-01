/**
 * src/lib/api.js
 * All fetch() calls to the FastAPI backend, centralized in one module.
 *
 * Security:
 *   - Every request that touches user-owned data sends an Authorization header
 *     with a fresh Firebase ID token.
 *   - The backend verifies the token server-side and uses the uid it extracts.
 *   - user_id is NEVER sent in the request body.
 */

import { FirebaseAuth } from './firebaseAuth.js';
import { consumeSSE } from './sse.js';
import { HttpError, describeError } from './errors.js';
import { fileToBase64 } from './attachments.js';

const API_BASE =
  typeof window !== 'undefined' && window.location.protocol.startsWith('http')
    ? window.location.origin
    : 'http://127.0.0.1:8000';

export { API_BASE };

/**
 * Returns an Authorization header object with a fresh Firebase ID token.
 * Falls back to an empty object if the user is not signed in.
 */
async function authHeader() {
  const token = await FirebaseAuth.getIdToken();
  if (!token) return {};
  return { Authorization: `Bearer ${token}` };
}

// ── Who am I, bug reports ─────────────────────────────────────────────────────

/** The signed-in user and role from the server: { uid, email, is_admin }. The server decides the role. */
export async function fetchMe() {
  const res = await fetch(`${API_BASE}/api/me`, { headers: { ...(await authHeader()) } });
  if (!res.ok) throw new Error(`Could not load your account (${res.status}).`);
  return res.json();
}

async function jsonOrThrow(res, fallback) {
  if (res.ok) return res.json();
  const err = await res.json().catch(() => ({}));
  throw new HttpError(res.status, describeError(err.detail, fallback));
}

/** Report a bug. `images` are [{ name, data_b64 }]. Resolves with { id, status }. */
export async function submitBugReport({ description, context = {}, images = [] }) {
  const res = await fetch(`${API_BASE}/api/bugs`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...(await authHeader()) },
    body: JSON.stringify({ description, context, ...(images.length ? { images } : {}) }),
  });
  return jsonOrThrow(res, `The bug report could not be sent (${res.status}).`);
}

/** Administrator: the reports (status = open | resolved | all) with { counts: { open, resolved } }. */
export async function fetchAdminBugs(status = 'open') {
  const res = await fetch(`${API_BASE}/api/admin/bugs?status=${encodeURIComponent(status)}`, {
    headers: { ...(await authHeader()) },
  });
  return jsonOrThrow(res, `Could not load the bug reports (${res.status}).`);
}

/** Administrator: how many bug reports and use case requests are waiting. { open_bugs, open_requests } */
export async function fetchAdminSummary() {
  const res = await fetch(`${API_BASE}/api/admin/summary`, { headers: { ...(await authHeader()) } });
  return jsonOrThrow(res, `Could not load the admin summary (${res.status}).`);
}

/** Administrator: use cases people asked for that the library does not have (status = open | handled | all). */
export async function fetchAdminRequests(status = 'open') {
  const res = await fetch(`${API_BASE}/api/admin/requests?status=${encodeURIComponent(status)}`, {
    headers: { ...(await authHeader()) },
  });
  return jsonOrThrow(res, `Could not load the requests (${res.status}).`);
}

/** Administrator: mark a request handled or open again, with an optional note. */
export async function setRequestStatus(requestId, status, note = '') {
  const res = await fetch(`${API_BASE}/api/admin/requests/${requestId}/status`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...(await authHeader()) },
    body: JSON.stringify({ status, note }),
  });
  return jsonOrThrow(res, `Could not update the request (${res.status}).`);
}

/**
 * The person chose to send their attached material to the team as a proposed new case. Resolves with { id, kept_days }.
 * `attachments` are the files as they were sent with the question: [{ name, text }].
 */
export async function submitMaterial(attachments, question = '') {
  const res = await fetch(`${API_BASE}/api/requests/submit-material`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...(await authHeader()) },
    body: JSON.stringify({ attachments: attachments.map(({ name, text }) => ({ name, text })), question }),
  });
  return jsonOrThrow(res, `Your material could not be sent (${res.status}).`);
}

/** Use cases added to the library: { new: [...], recent: [...] }, each { id, title, industry, added_at, asked_by_you }. */
export async function fetchNotices() {
  const res = await fetch(`${API_BASE}/api/notices`, { headers: { ...(await authHeader()) } });
  return jsonOrThrow(res, `Could not load what's new (${res.status}).`);
}

/** What became of the use cases this person asked for (their own only): waiting, or handled with the team's note. */
export async function fetchProfile() {
  const res = await fetch(`${API_BASE}/api/profile`, { headers: { ...(await authHeader()) } });
  return jsonOrThrow(res, `Could not load your profile (${res.status}).`);
}

export async function saveProfile(jobRole) {
  const res = await fetch(`${API_BASE}/api/profile`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json', ...(await authHeader()) },
    body: JSON.stringify({ job_role: jobRole }),
  });
  return jsonOrThrow(res, `Could not save your profile (${res.status}).`);
}

export async function fetchMyRequests() {
  const res = await fetch(`${API_BASE}/api/requests/mine`, { headers: { ...(await authHeader()) } });
  return jsonOrThrow(res, `Could not load your requests (${res.status}).`);
}

/** The person has seen what was added so far. */
export async function markNoticesSeen() {
  const res = await fetch(`${API_BASE}/api/notices/seen`, { method: 'POST', headers: { ...(await authHeader()) } });
  return jsonOrThrow(res, `Could not save that (${res.status}).`);
}

// ── Knowledge ingestion (administrator) ───────────────────────────────────────

async function adminPost(path, body, fallback) {
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...(await authHeader()) },
    body: JSON.stringify(body || {}),
  });
  return jsonOrThrow(res, fallback);
}

/** Everything the ingestion panel shows: industries, the run in progress, recent runs, the result waiting, the live index. */
export async function fetchIngestion() {
  const res = await fetch(`${API_BASE}/api/admin/ingestion`, { headers: { ...(await authHeader()) } });
  return jsonOrThrow(res, `Could not load the ingestion status (${res.status}).`);
}

/** The small poll: { running, unseen, candidate_ready, latest }. */
export async function fetchIngestionSummary() {
  const res = await fetch(`${API_BASE}/api/admin/ingestion/summary`, { headers: { ...(await authHeader()) } });
  return jsonOrThrow(res, `Could not load the ingestion summary (${res.status}).`);
}

/**
 * Store an attached Markdown file in the bucket. Resolves with { stored: true, ... } or, for a file with no usable header,
 * { stored: false, needs_header: true, missing, suggested }: send it again with `header` to confirm.
 */
export async function uploadSource({ filename, industry, text, replace = false, header = null, original = null }) {
  return adminPost('/api/admin/ingestion/upload', {
    filename, industry, text, replace, ...(header ? { header } : {}),
    // the PDF a reviewed draft was converted from, kept in the bucket beside the document for reference
    ...(original ? { original_pdf_name: original.name, original_pdf_b64: original.b64 } : {}),
  }, 'The file could not be stored.');
}

/**
 * Convert a PDF to a Markdown DRAFT for review (nothing is stored). Resolves with { markdown, header, fidelity, pages, markdown_filename,
 * industry }: the draft, a suggested header, and how well the draft matches the PDF.
 */
export async function convertPdfSource({ filename, industry, pdfBase64 }) {
  return adminPost('/api/admin/ingestion/pdf/convert', { filename, industry, pdf_b64: pdfBase64 }, 'The PDF could not be converted.');
}

/** Start the real ingestion in the background. mode = 'apply' (database + candidate index) or 'check' (preview only). */
export async function runIngestion(mode = 'apply', publish = false) {
  return adminPost('/api/admin/ingestion/run', { mode, publish }, 'The ingestion could not be started.');
}

export async function fetchIngestionRun(runId) {
  const res = await fetch(`${API_BASE}/api/admin/ingestion/runs/${runId}`, { headers: { ...(await authHeader()) } });
  return jsonOrThrow(res, `Could not load the run (${res.status}).`);
}

export async function markIngestionSeen(runId) {
  return adminPost(`/api/admin/ingestion/runs/${runId}/seen`, {}, 'Could not update the run.');
}

/** Make a finished run's index the one the service searches. */
export async function promoteIngestion(runId) {
  return adminPost('/api/admin/ingestion/promote', { run_pk: runId }, 'The index could not be made live.');
}

export async function rollbackIngestion() {
  return adminPost('/api/admin/ingestion/rollback', {}, 'The roll back failed.');
}

/** Administrator: answers users rated (status = pending | correct | wrong | all; rating = any | up | down). */
export async function fetchAdminReviews(status = 'pending', rating = 'any') {
  const query = `status=${encodeURIComponent(status)}&rating=${encodeURIComponent(rating)}`;
  const res = await fetch(`${API_BASE}/api/admin/reviews?${query}`, { headers: { ...(await authHeader()) } });
  return jsonOrThrow(res, `Could not load the answer reviews (${res.status}).`);
}

/** Administrator: say whether an answer was right (verdict = correct | wrong | pending), with an optional note. */
export async function setReviewVerdict(reviewId, verdict, note = '') {
  const res = await fetch(`${API_BASE}/api/admin/reviews/${reviewId}/verdict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...(await authHeader()) },
    body: JSON.stringify({ verdict, note }),
  });
  return jsonOrThrow(res, `Could not save the verdict (${res.status}).`);
}

/**
 * Administrator: a screenshot as an object URL (revoke it when done). The browser cannot send the
 * Authorization header with a plain <img src>, so the bytes are fetched with it and shown from memory.
 */
export async function fetchBugImageUrl(bugId, imageId) {
  const res = await fetch(`${API_BASE}/api/admin/bugs/${bugId}/images/${imageId}`, {
    headers: { ...(await authHeader()) },
  });
  if (!res.ok) throw new HttpError(res.status, `Could not load the screenshot (${res.status}).`);
  return URL.createObjectURL(await res.blob());
}

/** Administrator: mark a report resolved or open again, with an optional note. */
export async function setBugStatus(bugId, status, note = '') {
  const res = await fetch(`${API_BASE}/api/admin/bugs/${bugId}/status`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...(await authHeader()) },
    body: JSON.stringify({ status, note }),
  });
  return jsonOrThrow(res, `Could not update the report (${res.status}).`);
}

// ── Feedback ──────────────────────────────────────────────────────────────────

export async function sendFeedback({ sessionId, turnNumber, rating, reason = '' }) {
  const res = await fetch(`${API_BASE}/api/feedback`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...(await authHeader()) },
    body: JSON.stringify({ session_id: sessionId, turn_number: turnNumber, rating, reason }),
  });
  if (!res.ok) throw new Error(`Feedback failed: ${res.status}`);
  return res.json();
}

// ── Sessions ──────────────────────────────────────────────────────────────────

export async function fetchSessions() {
  const res = await fetch(`${API_BASE}/api/sessions`, {
    headers: { ...(await authHeader()) },
  });
  if (!res.ok) throw new Error(`Failed to fetch sessions: ${res.status}`);
  return res.json();
}

export async function fetchSessionHistory(sessionId) {
  const res = await fetch(`${API_BASE}/api/sessions/${sessionId}`, {
    headers: { ...(await authHeader()) },
  });
  if (!res.ok) throw new Error(`Failed to fetch session ${sessionId}: ${res.status}`);
  return res.json();
}

export async function deleteSession(sessionId) {
  const res = await fetch(`${API_BASE}/api/sessions/${sessionId}`, {
    method: 'DELETE',
    headers: { ...(await authHeader()) },
  });
  if (!res.ok) throw new Error(`Failed to delete session ${sessionId}: ${res.status}`);
  return res.json();
}

export async function renameSession(sessionId, title) {
  const headers = {
    'Content-Type': 'application/json',
    ...(await authHeader()),
  };
  // Try PATCH first, fall back to POST rename endpoint
  let res = await fetch(`${API_BASE}/api/sessions/${sessionId}`, {
    method: 'PATCH',
    headers,
    body: JSON.stringify({ title }),
  });
  if (!res.ok) {
    res = await fetch(`${API_BASE}/api/sessions/${sessionId}/rename`, {
      method: 'POST',
      headers,
      body: JSON.stringify({ title }),
    });
  }
  if (!res.ok) throw new Error(`Failed to rename session ${sessionId}: ${res.status}`);
  return res.json();
}

// ── Generation ────────────────────────────────────────────────────────────────

/**
 * Throws a readable HttpError unless es is a successful event stream. A 200 that is not
 * text/event-stream (e.g. a proxy returning an HTML page) is an error, not an empty answer.
 */
async function assertStream(res, fallbackMessage) {
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new HttpError(res.status, describeError(err.detail, fallbackMessage));
  }
  const type = res.headers?.get?.('content-type') || '';
  if (!type.includes('text/event-stream')) {
    throw new HttpError(res.status, 'The server returned an unexpected response. Please try again.');
  }
}

/**
 * Streaming variant of generatePitch (Server-Sent Events over POST).
 *
 * onEvent receives non-terminal events: { event: 'meta'|'status'|'delta', data }.
 * Resolves with the same payload generatePitch returns. Rejects with StreamError (server-side
 * failure), StreamInterruptedError (connection cut before a terminal event), StreamCancelledError,
 * or the fetch AbortError when `signal` is aborted — an unfinished stream is never a success.
 */
export async function generatePitchStream({ query, sessionId, history = [], attachments = [], signal, onEvent }) {
  const res = await fetch(`${API_BASE}/api/generate/stream`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
      ...(await authHeader()),
    },
    body: JSON.stringify({
      query, session_id: sessionId, history,
      ...(attachments.length ? { attachments } : {}),
    }),
    signal,
  });
  await assertStream(res, `Generation failed (${res.status}).`);
  return consumeSSE(res, onEvent);
}

/**
 * Read one attached file into text on the server (documents, slides, PDFs, images, emails).
 * Resolves with { name, kind, text, chars, truncated }; rejects with an Error whose message is
 * safe to show to the user.
 */
export async function extractAttachment(file, { signal } = {}) {
  const res = await fetch(`${API_BASE}/api/attachments/extract`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...(await authHeader()) },
    body: JSON.stringify({ name: file.name, data_b64: await fileToBase64(file) }),
    signal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new HttpError(res.status, describeError(err.detail, `${file.name} could not be read (${res.status}).`));
  }
  return res.json();
}

/**
 * Revise (natural-language instruction) or regenerate (from the original request) a generated
 * deliverable. Resolves with { deliverable: {type, format, content}, validation } for a
 * VALIDATED new version; rejects otherwise, in which case the caller keeps its current draft.
 */
export async function reviseDeliverableStream({
  sessionId, action, deliverableType = 'PITCH', originalQuery, chunkIds = [],
  instruction, currentContent, signal, onEvent,
}) {
  const res = await fetch(`${API_BASE}/api/deliverable/revise`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
      ...(await authHeader()),
    },
    body: JSON.stringify({
      session_id: sessionId,
      action,
      deliverable_type: deliverableType,
      original_query: originalQuery,
      chunk_ids: chunkIds,
      // regenerate must start from the original request only — never send the old draft
      instruction: action === 'revise' ? instruction : undefined,
      current_content: action === 'revise' ? currentContent : undefined,
    }),
    signal,
  });
  await assertStream(res, `Request failed (${res.status}).`);
  return consumeSSE(res, onEvent);
}

// ── Source URLs ───────────────────────────────────────────────────────────────

/**
 * Downloads and source documents are protected: the browser cannot send an Authorization header
 * with a plain link, so we ask the authenticated API for a short-lived signed link first and
 * then open it. The tab is opened synchronously (inside the click) so popup blockers allow it.
 */
async function openProtected(kind, filename) {
  const tab = window.open('', '_blank');
  try {
    const res = await fetch(`${API_BASE}/api/links/${kind}/${encodeURIComponent(filename)}`, {
      headers: { ...(await authHeader()) },
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(describeError(err.detail, `Could not open the file (${res.status}).`));
    }
    const { url } = await res.json();
    const target = /^https?:/i.test(url) ? url : `${API_BASE}${url}`;
    if (tab) {
      tab.opener = null;
      tab.location.href = target;
    } else {
      window.open(target, '_blank', 'noopener');
    }
  } catch (err) {
    if (tab) tab.close();
    throw err;
  }
}

/** Save a generated file. The bytes are fetched and handed to the browser, so no pop-up or new tab is involved. */
export async function openDownload(filename) {
  const link = await fetch(`${API_BASE}/api/links/download/${encodeURIComponent(filename)}`, { headers: { ...(await authHeader()) } });
  const { url } = await jsonOrThrow(link, `Could not download the file (${link.status}).`);
  const res = await fetch(/^https?:/i.test(url) ? url : `${API_BASE}${url}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(describeError(err.detail, `Could not download the file (${res.status}).`));
  }
  const objectUrl = URL.createObjectURL(await res.blob());
  const anchor = document.createElement('a');
  anchor.href = objectUrl;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(objectUrl), 10000);
}

export function openSource(filename) {
  return openProtected('source', filename);
}

// ── Google Drive Integration ─────────────────────────────────────────────────

export async function fetchDriveStatus() {
  const res = await fetch(`${API_BASE}/api/drive/status`, {
    headers: { ...(await authHeader()) },
  });
  if (!res.ok) throw new Error(`Failed to fetch Drive status: ${res.status}`);
  return res.json();
}

export async function getDriveAuthUrl(loginHint) {
  const params = new URLSearchParams();
  if (loginHint) params.set('login_hint', loginHint);
  const res = await fetch(`${API_BASE}/api/drive/auth-url?${params.toString()}`, {
    headers: { ...(await authHeader()) },
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Failed to get Drive auth URL: ${res.status}`);
  }
  return res.json();
}

export async function disconnectDrive() {
  const res = await fetch(`${API_BASE}/api/drive/disconnect`, {
    method: 'POST',
    headers: { ...(await authHeader()) },
  });
  if (!res.ok) throw new Error(`Failed to disconnect Drive: ${res.status}`);
  return res.json();
}

export async function uploadDeliverableToDrive({ deliverableType, filename }) {
  const res = await fetch(`${API_BASE}/api/drive/upload-deliverable`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(await authHeader()),
    },
    body: JSON.stringify({ deliverable_type: deliverableType, filename }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Drive upload failed: ${res.status}`);
  }
  return res.json();
}

/**
 * Open OAuth popup and wait for authentication completion message.
 */
export async function connectGoogleDrive(loginHint) {
  const { auth_url } = await getDriveAuthUrl(loginHint);
  if (!auth_url) throw new Error('No authorization URL returned');

  const width = 520;
  const height = 640;
  const left = window.screenX + (window.outerWidth - width) / 2;
  const top = window.screenY + (window.outerHeight - height) / 2;

  const popup = window.open(
    auth_url,
    'GoogleDriveConnect',
    `width=${width},height=${height},left=${left},top=${top},status=no,resizable=yes`
  );

  if (!popup) {
    throw new Error('Popup blocked. Please allow popups for this site to connect Google Drive.');
  }

  return new Promise((resolve, reject) => {
    const messageHandler = (event) => {
      // Ignore messages from other origins / windows: anyone could otherwise fake "connected".
      if (event.origin !== window.location.origin || event.source !== popup) return;
      if (event.data?.type === 'DRIVE_AUTH_SUCCESS') {
        window.removeEventListener('message', messageHandler);
        clearInterval(checkClosed);
        resolve(event.data);
      } else if (event.data?.type === 'DRIVE_AUTH_ERROR') {
        window.removeEventListener('message', messageHandler);
        clearInterval(checkClosed);
        reject(new Error(event.data.error || 'Google Drive authorization failed'));
      }
    };

    window.addEventListener('message', messageHandler);

    const checkClosed = setInterval(() => {
      if (popup.closed) {
        clearInterval(checkClosed);
        window.removeEventListener('message', messageHandler);
        // Check drive status immediately in case message was missed
        fetchDriveStatus()
          .then((status) => {
            if (status.connected) resolve(status);
            else reject(new Error('Drive authorization was cancelled'));
          })
          .catch(reject);
      }
    }, 800);
  });
}

