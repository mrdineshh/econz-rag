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

/** What a finished run did, in one sentence for the toast and the run list. */
export function describeRun(run) {
  if (!run) return '';
  const files = run.summary?.files || {};
  const chunks = run.summary?.chunks || {};
  const newFiles = Array.isArray(files.new) ? files.new.length : files.new || 0;
  const changedFiles = Array.isArray(files.changed) ? files.changed.length : files.changed || 0;
  if (run.status === 'failed') return `Ingestion stopped: ${run.error ? run.error.split('\n')[0] : run.result || 'it failed'}`;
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
