/**
 * src/lib/ingestQueue.js
 * The Knowledge ingestion page's own logic, with no React and no network so it can be tested: the list of files the administrator has
 * selected (each with its own status), the table of what an ingestion would change, and where the three steps stand.
 */

import { checkLocalFile, describeRun, fileKind } from './ingestion.js';

/** "812 B", "245 KB", "1.8 MB". */
export function fileSize(bytes = 0) {
  if (!bytes) return '0 B';
  if (bytes < 1000) return `${bytes} B`;
  if (bytes < 1_000_000) return `${Math.round(bytes / 1000)} KB`;
  return `${(bytes / 1e6).toFixed(1)} MB`;
}

export const STATUS_TEXT = {
  ready: 'Ready', storing: 'Working...', stored: 'Stored', 'needs-details': 'Needs details', 'needs-review': 'Needs review',
  error: 'Problem', skipped: 'Skipped', live: 'Published',
};

/** The tone a status chip takes: ok | warn | bad | busy | muted. */
export function statusTone(status) {
  return { ready: 'ok', stored: 'ok', storing: 'busy', 'needs-details': 'warn', 'needs-review': 'warn', error: 'bad', skipped: 'muted', live: 'ok' }[status] || 'muted';
}

/** One selected file. A file that can never be sent (wrong type, empty, too big) is a problem from the start, with the reason. */
export function makeItem(file, id) {
  const problem = checkLocalFile(file);
  return { id, file, name: file.name, size: file.size || 0, kind: fileKind(file.name), status: problem ? 'error' : 'ready', note: problem, path: '' };
}

/** Add files to the list. A file already in it (same name and size) is not added twice. Returns { items, nextId, skipped }. */
export function addItems(items, files, nextId = 1) {
  const out = [...items];
  let id = nextId;
  let skipped = 0;
  for (const file of Array.from(files || [])) {
    if (out.some((i) => i.name === file.name && i.size === (file.size || 0) && i.status !== 'skipped')) { skipped += 1; continue; }
    out.push(makeItem(file, id));
    id += 1;
  }
  return { items: out, nextId: id, skipped };
}

export const patchItem = (items, id, patch) => items.map((i) => (i.id === id ? { ...i, ...patch } : i));
export const removeItem = (items, id) => items.filter((i) => i.id !== id);
export const nextReady = (items) => items.find((i) => i.status === 'ready') || null;

/** Give every waiting file that has no industry yet the one chosen NOW, so changing the dropdown later cannot re-tag a queued file. */
export const queueItems = (items, industry, replace = false) =>
  items.map((i) => (i.status === 'ready' && !i.industry ? { ...i, industry, replace } : i));
export const nextQueued = (items) => items.find((i) => i.status === 'ready' && i.industry) || null;

/** A failed file can be tried again unless it can never be sent (wrong type, empty, too big). */
export const canRetry = (item) => item.status === 'error' && !checkLocalFile(item.file);

/**
 * The header written for a file that has none, since there is no review step: the server's suggestions, with a safe value for anything it
 * could not guess. Values already in a file's own header are never replaced by these (the server only adds what is missing).
 */
export function autoHeader(suggested = {}, filename = '', today = new Date().toISOString().slice(0, 10)) {
  const fromName = String(filename).replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim();
  return {
    title: suggested.title || fromName || 'Untitled document',
    doc_type: suggested.doc_type || 'technical-overview',
    primary_audience: suggested.primary_audience || 'Sales',
    tags: Array.isArray(suggested.tags) ? suggested.tags.join(', ') : suggested.tags || '',
    last_updated: suggested.last_updated || today,
  };
}

/** What the old review screen would have flagged about a converted file, as notes on its row. Nothing for a clean conversion. */
export function conversionNotes(draft = {}) {
  const fidelity = draft.fidelity || {};
  if (!fidelity.status || fidelity.status === 'ok') return [];
  const reasons = fidelity.reasons || [];
  return reasons.length ? reasons.map((r) => `Check before publishing: ${r}`) : ['Check before publishing: the conversion could not be verified.'];
}

/** "Clear all": everything except the file being worked on right now. */
export function clearItems(items) {
  return items.filter((i) => ['storing', 'needs-details', 'needs-review'].includes(i.status));
}

export function queueCounts(items) {
  const count = (...s) => items.filter((i) => s.includes(i.status)).length;
  return { total: items.length, ready: count('ready'), stored: count('stored'), waiting: count('needs-details', 'needs-review'), problems: count('error'), working: count('storing') };
}

/** "doc_human_resource_management_hrm_hr_recruitment_agent_use_case" -> "Human resource management hrm hr recruitment agent use case". */
export function prettyDocName(id = '') {
  const text = String(id).replace(/^doc_/, '').replace(/[_-]+/g, ' ').trim();
  return text ? text.charAt(0).toUpperCase() + text.slice(1) : String(id);
}

const asList = (v) => (Array.isArray(v) ? v : []);

/**
 * The run whose changes the review table shows: a finished ingestion that is waiting to be published, otherwise the latest preview that found
 * changes and has not been ingested since. null when there is nothing to review.
 */
export function reviewRun(status) {
  if (status?.candidate) return status.candidate;
  for (const run of status?.runs || []) {
    if (run.status === 'running') return null;
    if (run.status !== 'succeeded') continue;                       // a failed run says nothing about what would change
    return run.mode === 'check' && run.result === 'CHANGES FOUND' ? run : null;       // an ingestion after it already took those changes in
  }
  return null;
}

/** The rows of the review table: { rows: [{ name, id, change, status }], unchanged, invalid }. */
export function changeRows(run) {
  const summary = run?.summary || {};
  const waiting = run?.mode === 'apply';                             // an ingestion that is ready to be published
  const rows = [
    ...asList(summary.new_files).map((id) => ({ id, name: prettyDocName(id), change: 'New', status: waiting ? 'Ready to publish' : 'Will be added' })),
    ...asList(summary.changed_files).map((id) => ({ id, name: prettyDocName(id), change: 'Updated', status: waiting ? 'Ready to publish' : 'Will be replaced' })),
  ];
  const files = summary.files || {};
  return { rows, unchanged: Number.isFinite(files.unchanged) ? files.unchanged : 0, invalid: asList(summary.invalid).length };
}

/** The three steps and where each stands: [{ n, label, state: 'done' | 'active' | 'todo' }]. */
export function stepStates({ items = [], status = null, stale = false } = {}) {
  const labels = ['Add files', 'Update', 'Publish'];
  const counts = queueCounts(items);
  let current = 1;
  if (counts.stored > 0 || (reviewRun(status) && !stale)) current = 2;
  if (status?.running) current = 2;
  if (status?.candidate) current = 3;
  return labels.map((label, i) => ({ n: i + 1, label, state: i + 1 < current ? 'done' : i + 1 === current ? 'active' : 'todo' }));
}

/** The three figures at the top: [{ key, value, label, sub, tone }]. */
export function statCards(status, pipelineTone = 'idle') {
  const num = (n) => (Number.isFinite(n) ? n.toLocaleString('en-US') : '-');
  const state = { idle: 'Live', busy: 'Ingesting', ready: 'Ready to publish', bad: 'Needs attention' }[pipelineTone] || 'Live';
  return [
    { key: 'documents', value: num(status?.documents), label: 'Documents', sub: 'Markdown files in the bucket', tone: 'info' },
    { key: 'points', value: num(status?.live?.points), label: 'Indexed points', sub: 'In the live index', tone: 'info' },
    { key: 'state', value: state, label: 'Index status', sub: '', tone: pipelineTone === 'bad' ? 'bad' : pipelineTone === 'idle' ? 'ok' : 'warn' },
  ];
}

/** A run for the activity list: { id, title, when, tone: ok | bad | muted, pill, text }. */
export function activityRow(run) {
  const failed = run.status === 'failed';
  const running = run.status === 'running';
  return {
    id: run.id,
    title: `${run.mode === 'check' ? 'Preview' : 'Library update'} #${run.id}`,
    when: run.finished_at || run.started_at || '',
    tone: failed ? 'bad' : running ? 'muted' : 'ok',
    pill: failed ? 'Failed' : running ? 'Running' : run.mode === 'check' ? 'Preview' : 'Success',
    text: running ? 'In progress...' : describeRun(run),
  };
}

/** A converted file whose accuracy could not be confirmed: it must not be published without a person looking. */
export function needsLook(draft = {}) {
  const fidelity = draft.fidelity || {};
  return fidelity.status === 'unverified' || (fidelity.unsupported_numbers || []).length > 0;
}

/** "Add to the assistant automatically": on unless this person turned it off on this browser. */
const AUTO_KEY = 'econz.autoPublish';
export function loadAutoPublish(storage = globalThis.localStorage) {
  try { return storage?.getItem(AUTO_KEY) !== 'off'; } catch { return true; }
}
export function saveAutoPublish(on, storage = globalThis.localStorage) {
  try { storage?.setItem(AUTO_KEY, on ? 'on' : 'off'); } catch { /* the choice lasts until the tab closes */ }
}

/** What a run did, by document name: [{ label, items }], only the groups that have something. */
export function runDetails(run) {
  const summary = run?.summary || {};
  const groups = [
    { label: 'New documents', items: asList(summary.new_files).map(prettyDocName) },
    { label: 'Updated documents', items: asList(summary.changed_files).map(prettyDocName) },
    {
      label: 'Skipped (fix and add again)',
      items: asList(summary.invalid).map((i) => `${String(i.file || i.document || i).split('/').pop()}: ${(i.errors || []).join('; ') || 'could not be read'}`),
    },
  ];
  return groups.filter((g) => g.items.length);
}
