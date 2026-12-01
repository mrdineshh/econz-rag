/**
 * src/lib/ingestion.js
 * Small helpers for the administrator's "Knowledge ingestion" panel: checking an attached file before it is sent, and saying in plain
 * words what a run did. No network here; the calls are in api.js.
 */

export const MAX_SOURCE_BYTES = 1_000_000;
export const MAX_PDF_BYTES = 10_000_000;

/** 'markdown', 'pdf', 'word' (.docx), 'slides' (.pptx), 'text' (.txt), or '' for anything else. */
export function fileKind(name = '') {
  if (/\.md$/i.test(name)) return 'markdown';
  if (/\.pdf$/i.test(name)) return 'pdf';
  if (/\.docx$/i.test(name)) return 'word';
  if (/\.pptx$/i.test(name)) return 'slides';
  if (/\.txt$/i.test(name)) return 'text';
  return '';
}

// Mirrors the server-side FILENAME_RE in src/ingestion/web_sources.py:
//   ^[A-Za-z0-9][A-Za-z0-9._ \-]{0,118}$
// A plain file name: letters, digits, spaces, dots, dashes and underscores only. No folders, no special chars.
const FILENAME_RE = /^[A-Za-z0-9][A-Za-z0-9._ \-]{0,118}$/;

/**
 * '' when the file can be sent, otherwise why not (the server checks again; this only saves a round trip).
 * A Markdown file is stored as it is; PDF, Word, PowerPoint and text files are converted first.
 */
export function checkLocalFile({ name = '', size = 0 } = {}) {
  const kind = fileKind(name);
  if (!kind) {
    const ext = name.includes('.') ? name.split('.').pop().toLowerCase() : '';
    if (ext === 'doc' || ext === 'ppt') return `Old .${ext} files cannot be read. Open it, use Save As, choose .${ext}x, and add that.`;
    return `Only PDF, Word, PowerPoint, Markdown or text files can be added${ext ? `; this is a .${ext} file` : ''}.`;
  }
  if (!size) return 'The file is empty.';
  const limit = kind === 'markdown' ? MAX_SOURCE_BYTES : MAX_PDF_BYTES;
  if (size > limit) return `The file is ${(size / 1e6).toFixed(1)} MB; the limit is ${limit / 1e6} MB.`;
  if (!name || name.includes('/') || name.includes('\\') || name.includes('..') || name.startsWith('.')) {
    return 'The file name must be a plain name with no folders.';
  }
  return '';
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
  if (summary?.running) return { text: 'Running', label: 'A library update is running' };
  if (summary?.candidate_ready) return { text: 'Ready to publish', label: 'Ready to publish' };
  if (summary?.unseen > 0) return { text: `${summary.unseen} finished`, label: `${summary.unseen} finished` };
  return null;
}

/**
 * The one-line state of the whole pipeline for the top of the panel: { tone: 'idle' | 'busy' | 'ready' | 'bad', label, detail }.
 * Order of importance: something running, something waiting to go live, the last run failed, otherwise nothing to do.
 */
export function pipelineStatus(status, now = Date.now()) {
  if (status?.running) {
    const since = elapsed(status.running.started_at, now);
    return { tone: 'busy', label: 'Updating', detail: since ? `Running for ${since}. You can close this panel.` : 'Running. You can close this panel.' };
  }
  if (status?.candidate) return { tone: 'ready', label: 'Waiting to publish', detail: describeRun(status.candidate) };
  const latest = (status?.runs || [])[0];
  if (latest?.status === 'failed') return { tone: 'bad', label: 'Last update stopped', detail: failureLine(latest) };
  return { tone: 'idle', label: 'Nothing waiting', detail: 'Add a file to update the library.' };
}

/** The bucket path of what was just stored, and a short line on what the server did to it. */
export function storedSummary(result = {}) {
  const added = Array.isArray(result.header_added) ? result.header_added.length : 0;
  const bits = [];
  if (result.replaced) bits.push('replaced the earlier copy');
  if (added) bits.push(`header added (${added} field${added === 1 ? '' : 's'})`);
  if (result.original_stored) bits.push(/\.docx$/i.test(result.original_stored) ? 'original Word file kept' : 'original PDF kept');
  return { path: result.object_name || '', industry: result.metadata?.industry || '', note: bits.join(', ') };
}

/** What a finished run did, in one sentence for the toast and the run list. */
export function describeRun(run) {
  if (!run) return '';
  const files = run.summary?.files || {};
  const newFiles = Array.isArray(files.new) ? files.new.length : files.new || 0;
  const changedFiles = Array.isArray(files.changed) ? files.changed.length : files.changed || 0;
  if (run.status === 'failed') return `Update stopped: ${failureLine(run)}`;
  if (run.result === 'NO CHANGES' || run.result === 'NOTHING TO APPLY') return 'Library update finished: there was nothing new to add.';
  const parts = [plural(newFiles, 'new document')];
  if (changedFiles) parts.push(`${changedFiles} updated`);
  return `${run.mode === 'check' ? 'Preview' : 'Library update'} finished: ${parts.join(', ')}.`;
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

