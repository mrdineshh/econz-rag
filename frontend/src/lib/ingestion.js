/**
 * src/lib/ingestion.js
 * Small helpers for the administrator's "Knowledge ingestion" panel: checking an attached file before it is sent, and saying in plain
 * words what a run did. No network here; the calls are in api.js.
 */

export const MAX_SOURCE_BYTES = 1_000_000;
export const MAX_PDF_BYTES = 10_000_000;

/** 'markdown', 'pdf', or '' for anything else. */
export function fileKind(name = '') {
  if (/\.md$/i.test(name)) return 'markdown';
  if (/\.pdf$/i.test(name)) return 'pdf';
  return '';
}

// Mirrors the server-side FILENAME_RE in src/ingestion/web_sources.py:
//   ^[A-Za-z0-9][A-Za-z0-9._ \-]{0,118}$
// A plain file name: letters, digits, spaces, dots, dashes and underscores only. No folders, no special chars.
const FILENAME_RE = /^[A-Za-z0-9][A-Za-z0-9._ \-]{0,118}$/;

/**
 * '' when the file can be sent, otherwise why not (the server checks again; this only saves a round trip).
 * A Markdown file is stored as it is; a PDF is first converted to a Markdown draft that the administrator reviews.
 */
export function checkLocalFile({ name = '', size = 0 } = {}) {
  const kind = fileKind(name);
  if (!kind) {
    const ext = name.includes('.') ? name.split('.').pop().toLowerCase() : '';
    return `Only Markdown (.md) or PDF files can be added${ext ? `; this is a .${ext} file` : ''}. Other formats are not supported.`;
  }
  if (!size) return 'The file is empty.';
  const limit = kind === 'pdf' ? MAX_PDF_BYTES : MAX_SOURCE_BYTES;
  if (size > limit) return `The file is ${(size / 1e6).toFixed(1)} MB; the limit is ${limit / 1e6} MB.`;
  if (!name || name.includes('/') || name.includes('\\') || name.includes('..') || name.startsWith('.')) {
    return 'The file name must be a plain name with no folders.';
  }
  return '';
}

/** One line on how well a converted draft matches its PDF, for the review screen: { tone: 'ok' | 'warn', text }. */
export function fidelityHeadline(fidelity = {}) {
  const pct = (v) => `${Math.round((v || 0) * 100)}%`;
  if (fidelity.status === 'unverified') return { tone: 'warn', text: 'This draft could not be checked against the PDF (it has no readable text, for example a scan). Read it carefully against the original.' };
  if (fidelity.status === 'ok') return { tone: 'ok', text: `The draft matches the PDF: ${pct(fidelity.precision)} of its words are from the PDF and ${pct(fidelity.coverage)} of the PDF's words are in it.` };
  return { tone: 'warn', text: 'Check the points below against the original before approving.' };
}

const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

/**
 * The line that says why a run failed. The note "no earlier ingested state" is background, never the reason: runs stored before the server
 * put the real reason first still carry it as their first line, so it is skipped here too.
 */
export function failureLine(run) {
  const lines = String(run?.error || '').split('\n').map((l) => l.trim()).filter(Boolean);
  const reason = lines.find((l) => !/^There is no earlier ingested state/i.test(l));
  return reason || lines[0] || run?.result || 'it failed';
}

/** The small pill on the Knowledge ingestion row: what needs the administrator's attention, or null when nothing does. */
export function ingestionBadge(summary) {
  if (summary?.running) return { text: 'Running', label: 'An ingestion is running' };
  if (summary?.candidate_ready) return { text: 'Ready to go live', label: 'Ready to make live' };
  if (summary?.unseen > 0) return { text: `${summary.unseen} finished`, label: `${summary.unseen} finished` };
  return null;
}

/** "1,525 points" style count, or '' when unknown. */
const points = (n) => (Number.isFinite(n) ? `${n.toLocaleString('en-US')} points` : '');

/** The index users are searching now, in a few words. */
export function liveLabel(live) {
  if (live?.source === 'candidate') return `Ingested run ${live.run_id}${points(live.points) ? ` (${points(live.points)})` : ''}`;
  return `Built-in index${points(live?.points) ? ` (${points(live.points)})` : ''}`;
}

/**
 * The one-line state of the whole pipeline for the top of the panel: { tone: 'idle' | 'busy' | 'ready' | 'bad', label, detail }.
 * Order of importance: something running, something waiting to go live, the last run failed, otherwise nothing to do.
 */
export function pipelineStatus(status, now = Date.now()) {
  if (status?.running) {
    const since = elapsed(status.running.started_at, now);
    return { tone: 'busy', label: 'Ingesting', detail: since ? `Running for ${since}. You can close this panel.` : 'Running. You can close this panel.' };
  }
  if (status?.candidate) return { tone: 'ready', label: 'Ready to make live', detail: describeRun(status.candidate) };
  const latest = (status?.runs || [])[0];
  if (latest?.status === 'failed') return { tone: 'bad', label: 'Last ingestion stopped', detail: failureLine(latest) };
  return { tone: 'idle', label: 'Nothing waiting', detail: 'Add a file, then ingest it.' };
}

/** The bucket path of what was just stored, and a short line on what the server did to it. */
export function storedSummary(result = {}) {
  const added = Array.isArray(result.header_added) ? result.header_added.length : 0;
  const bits = [];
  if (result.replaced) bits.push('replaced the earlier copy');
  if (added) bits.push(`header added (${added} field${added === 1 ? '' : 's'})`);
  if (result.original_stored) bits.push('original PDF kept');
  return { path: result.object_name || '', industry: result.metadata?.industry || '', note: bits.join(', ') };
}

/** The chips shown for a header the server suggested: only the fields that have a value. */
export function headerChips(form = {}, industry = '') {
  const chips = [];
  if (industry) chips.push(['Industry', industry]);
  if (form.doc_type) chips.push(['Type', form.doc_type]);
  if (form.title) chips.push(['Title', form.title]);
  if (form.primary_audience) chips.push(['Audience', form.primary_audience]);
  if (String(form.tags || '').trim()) chips.push(['Tags', String(form.tags).trim()]);
  return chips;
}

/** What a finished run did, in one sentence for the toast and the run list. */
export function describeRun(run) {
  if (!run) return '';
  const files = run.summary?.files || {};
  const chunks = run.summary?.chunks || {};
  const newFiles = Array.isArray(files.new) ? files.new.length : files.new || 0;
  const changedFiles = Array.isArray(files.changed) ? files.changed.length : files.changed || 0;
  if (run.status === 'failed') return `Ingestion stopped: ${failureLine(run)}`;
  if (run.result === 'NO CHANGES' || run.result === 'NOTHING TO APPLY') return 'Ingestion finished: there was nothing new to ingest.';
  if (run.mode === 'check') {
    return `Preview finished: ${plural(newFiles, 'new file')}, ${plural(changedFiles, 'changed file')}, ${plural(chunks.new || 0, 'new chunk')}.`;
  }
  const parts = [plural(newFiles, 'new file'), plural(chunks.new || 0, 'new chunk')];
  if (changedFiles) parts.push(`${changedFiles} changed`);
  return `Ingestion finished: ${parts.join(', ')}. It is ready to make live.`;
}

/**
 * The line to show when the poll finds a run that finished since the last look, or '' for nothing new.
 * `previous` is the last summary seen (null on the very first look, which announces a waiting result once).
 */
export function finishedToast(summary, previous = null) {
  if (!summary?.latest) return '';
  const latest = summary.latest;
  if (latest.status === 'running') return '';
  if (previous === null) return summary.unseen > 0 ? describeRun(latest) : '';
  const before = previous.latest;
  if (before && before.id === latest.id && before.status === latest.status) return '';
  return summary.unseen > 0 || latest.status === 'failed' ? describeRun(latest) : '';
}

/** "2 min 05 s" style elapsed time since `startedAt` (an ISO string), or '' when it cannot be read. */
export function elapsed(startedAt, now = Date.now()) {
  const start = Date.parse(String(startedAt || '').includes('T') ? startedAt : `${startedAt}Z`.replace(' ', 'T'));
  if (Number.isNaN(start)) return '';
  const total = Math.max(0, Math.round((now - start) / 1000));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return m ? `${m} min ${String(s).padStart(2, '0')} s` : `${s} s`;
}

/** The form values for a file with a missing header: what the server suggested, tags as a comma list. */
export function headerFormFrom(suggested = {}) {
  return {
    title: suggested.title || '',
    doc_type: suggested.doc_type || '',
    primary_audience: suggested.primary_audience || '',
    tags: Array.isArray(suggested.tags) ? suggested.tags.join(', ') : suggested.tags || '',
    last_updated: suggested.last_updated || '',
  };
}

/** The fields still empty in the header form, by their labels: the confirm button stays off until this is empty. */
export function headerGaps(form = {}, missing = []) {
  const labels = { title: 'title', doc_type: 'document type', primary_audience: 'audience', last_updated: 'last updated' };
  return missing.filter((k) => labels[k] && !String(form[k] || '').trim()).map((k) => labels[k]);
}
