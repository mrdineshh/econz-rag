/**
 * src/components/AdminIngestionPanel.jsx
 * The Knowledge page of the admin console. Add files (.md, .pdf, .docx, .pptx, .txt); each is converted if needed and stored. With
 * "Add to the assistant automatically" on (the default) the library is then updated and published by itself, so answers use the new
 * documents. A file the converter could not verify holds the publish step until the administrator has looked. With it off, Update and
 * Publish are clicks. Everything shown comes from the server; technical detail stays behind "Technical report".
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { Icon } from './Icon.jsx';
import {
  convertPdfSource, fetchIngestion, fetchIngestionRun, markIngestionSeen, promoteIngestion, rollbackIngestion, runIngestion, uploadSource,
} from '../lib/api.js';
import { fileToBase64 } from '../lib/attachments.js';
import { formatWhen } from '../lib/bugReport.js';
import { describeRun, failureLine, pipelineStatus, storedSummary } from '../lib/ingestion.js';
import {
  STATUS_TEXT, activityRow, addItems, autoHeader, canRetry, clearItems, conversionNotes, fileSize, loadAutoPublish, needsLook, nextQueued,
  patchItem, queueCounts, queueItems, removeItem, runDetails, saveAutoPublish, statusTone, stepStates,
} from '../lib/ingestQueue.js';

const NEW_INDUSTRY = '__new';
const KIND_LETTER = { markdown: 'MD', pdf: 'PDF', word: 'DOC', slides: 'PPT', text: 'TXT' };
const STATE_TEXT = { idle: 'Up to date', busy: 'Updating', ready: 'Waiting to publish', bad: 'Needs attention' };
const addLabel = (n) => (n === 1 ? 'Add 1 file' : `Add ${n} files`);

/** Bring a card into view when the flow moves to it (no animation for people who asked for none). */
function reveal(node) {
  if (!node?.scrollIntoView) return;
  const still = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
  node.scrollIntoView({ behavior: still ? 'auto' : 'smooth', block: 'nearest' });
}

/** The text of a button, with a small spinner while its action is going. */
function Busy({ on, text, children }) {
  return on ? <><span className="ingest-spin" aria-hidden="true" />{text}</> : children;
}

/** What one run did, in plain words, with the technical report one more click away. */
function RunDetails({ run }) {
  const [raw, setRaw] = useState(null);
  const details = runDetails(run);
  const load = () => {
    if (raw !== null) return;
    fetchIngestionRun(run.id)
      .then((r) => setRaw(r.report || r.error || 'No report.'))
      .catch((err) => setRaw(err.message || 'Could not load the report.'));
  };
  return (
    <div className="run-details">
      {details.map((group) => (
        <div key={group.label}>
          <strong>{group.label}</strong>
          <ul>{group.items.map((item) => <li key={item}>{item}</li>)}</ul>
        </div>
      ))}
      {!details.length && <p className="muted">No document changed.</p>}
      <details onToggle={(e) => { if (e.currentTarget.open) load(); }}>
        <summary>Technical report</summary>
        <pre className="ingest-report">{raw ?? 'Loading...'}</pre>
      </details>
    </div>
  );
}

export function AdminIngestionPanel({ open, onClose, onChanged, showToast }) {
  const [status, setStatus] = useState(null);
  const [state, setState] = useState('loading');          // loading | ready | error
  const [message, setMessage] = useState('');
  const [industry, setIndustry] = useState('');
  const [newIndustry, setNewIndustry] = useState('');
  const [replace, setReplace] = useState(false);
  const [auto, setAuto] = useState(() => loadAutoPublish());
  const [notice, setNotice] = useState(null);             // { kind: 'error' | 'info', text }
  const [items, setItems] = useState([]);                 // the selected files, each with its own status
  const [wanted, setWanted] = useState(null);             // { publish }: an update to start as soon as nothing else is running
  const [dragOver, setDragOver] = useState(false);
  const [busy, setBusy] = useState('');                   // run | preview | promote | rollback
  const [uploading, setUploading] = useState(false);      // files are being converted and stored
  const [showDetails, setShowDetails] = useState(null);
  const [viewAll, setViewAll] = useState(false);
  const [now, setNow] = useState(() => Date.now());
  const itemsRef = useRef([]);
  const nextIdRef = useRef(1);
  const processingRef = useRef(false);
  const autoRef = useRef(auto);
  const publishRef = useRef(null);

  useEffect(() => { autoRef.current = auto; }, [auto]);
  const setList = (next) => { itemsRef.current = next; setItems(next); };
  const update = (id, patch) => setList(patchItem(itemsRef.current, id, patch));

  const load = useCallback(async () => {
    try {
      const result = await fetchIngestion();
      setStatus(result);
      setState('ready');
      // Opening the page is "looking": finished runs the administrator had not seen are marked seen, which clears the badge.
      const unseen = (result.runs || []).filter((r) => r.status !== 'running' && !r.seen);
      if (unseen.length) {
        await Promise.all(unseen.map((r) => markIngestionSeen(r.id).catch(() => null)));
        onChanged?.();
      }
    } catch (err) {
      setMessage(err.message || 'Could not load the library status.');
      setState('error');
    }
  }, [onChanged]);

  useEffect(() => { if (open) load(); }, [open, load]);

  // While an update is going (or one is waiting to start) the status is read every 3 seconds; otherwise every 20.
  const running = Boolean(status?.running);
  useEffect(() => {
    if (!open && !running && !wanted) return undefined;
    const timer = setInterval(() => { setNow(Date.now()); load(); }, running || wanted ? 3000 : 20000);
    return () => clearInterval(timer);
  }, [open, running, wanted, load]);

  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => { if (e.key === 'Escape') onClose?.(); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  // Tell the app when an update starts or ends, so its badges are not a poll behind.
  useEffect(() => { onChanged?.(); }, [running, onChanged]);

  // Once an update has been published, the files that went into it are done: the steps start again.
  const newest = status?.runs?.[0];
  useEffect(() => {
    if (!newest || newest.mode !== 'apply' || newest.status !== 'succeeded' || !newest.promoted_at || wanted || uploading) return;
    if (itemsRef.current.some((i) => i.status === 'stored')) {
      setList(itemsRef.current.map((i) => (i.status === 'stored' ? { ...i, status: 'live' } : i)));
    }
  }, [newest?.id, newest?.promoted_at, wanted, uploading]);       // eslint-disable-line react-hooks/exhaustive-deps

  const candidate = status?.candidate;
  useEffect(() => { if (open && candidate?.id) reveal(publishRef.current); }, [open, candidate?.id]);

  const act = async (kind, call, done) => {
    setBusy(kind);
    try {
      const result = await call();
      setNotice(null);
      if (done) showToast?.(done(result), 6000);
      await load();
      onChanged?.();
    } catch (err) {
      showToast?.(err.message || 'That did not work.', 7000);
      setNotice({ kind: 'error', text: err.message || 'That did not work.' });
    } finally {
      setBusy('');
    }
  };

  // An automatic update starts as soon as nothing else is running or waiting (files added during a run are not lost).
  useEffect(() => {
    if (!wanted || !status || status.running || status.candidate || busy || uploading) return;
    setWanted(null);
    act('run', () => runIngestion('apply', wanted.publish), () => (wanted.publish ? 'Updating the assistant' : 'Preparing the update'));
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wanted, status, busy, uploading]);

  const industryValue = industry === NEW_INDUSTRY ? newIndustry.trim() : industry;

  // -- The selected files ------------------------------------------------------
  const markStored = (id, result, name, notes = []) => {
    const s = storedSummary(result);
    update(id, {
      status: 'stored', note: [s.industry, s.note].filter(Boolean).join(' · '), warnings: [...notes, ...(result.warnings || [])],
    });
    showToast?.(`${name} was added`);
  };

  /** Store one file. A file with no header gets the suggested one; PDF, Word, PowerPoint and text files are converted first. */
  const storeOne = async (item) => {
    const base = { industry: item.industry, replace: item.replace };
    if (item.kind !== 'markdown') {
      const pdfBase64 = await fileToBase64(item.file);
      const draft = await convertPdfSource({ filename: item.name, industry: item.industry, pdfBase64 });
      update(item.id, { note: 'Converted. Saving...' });
      const original = item.kind === 'pdf' || item.kind === 'word' ? { name: item.name, b64: pdfBase64 } : null;
      const result = await uploadSource({
        ...base, filename: draft.markdown_filename, industry: draft.industry, text: draft.markdown,
        header: autoHeader(draft.header, item.name), original,
      });
      if (result.needs_header) throw new Error(`${result.message} Missing: ${(result.missing || []).join(', ')}.`);
      return { result, notes: conversionNotes(draft), look: needsLook(draft) };
    }
    const text = await item.file.text();
    let result = await uploadSource({ ...base, filename: item.name, text });
    let notes = [];
    if (result.needs_header) {
      const header = autoHeader(result.suggested, item.name);
      result = await uploadSource({ ...base, filename: item.name, text, header });
      if (result.needs_header) throw new Error(`${result.message} Missing: ${(result.missing || []).join(', ')}.`);
      notes = [`A header was added automatically: type ${header.doc_type}.`];
    }
    return { result, notes, look: false };
  };

  /** Convert and store the queued files one after another. One failure does not stop the rest. */
  const processQueue = async () => {
    if (processingRef.current) return;
    processingRef.current = true;
    setUploading(true);
    setNotice(null);
    let stored = 0;
    let look = false;
    try {
      for (;;) {
        const item = nextQueued(itemsRef.current);
        if (!item) break;
        update(item.id, { status: 'storing', note: item.kind === 'pdf' ? 'Converting. A long PDF can take a few minutes.' : '' });
        try {
          const done = await storeOne(item);
          markStored(item.id, done.result, item.name, done.notes);
          stored += 1;
          look = look || done.look;
        } catch (err) {
          update(item.id, { status: 'error', note: err.message || 'The file could not be stored.' });
        }
      }
    } finally {
      processingRef.current = false;
      setUploading(false);
    }
    if (stored) {
      load();
      if (autoRef.current) {
        setWanted({ publish: !look });
        if (look) setNotice({ kind: 'info', text: 'One file could not be fully checked. The update is prepared but not published: look at the note on the file, then press Publish.' });
      }
    }
  };

  const startQueue = () => {
    if (!industryValue) { setNotice({ kind: 'error', text: 'Pick the industry first.' }); return; }
    setList(queueItems(itemsRef.current, industryValue, replace));
    processQueue();
  };

  const addFiles = (fileList) => {
    const { items: next, nextId, skipped } = addItems(itemsRef.current, fileList, nextIdRef.current);
    nextIdRef.current = nextId;
    setList(next);
    setNotice(skipped ? { kind: 'info', text: `${skipped} file${skipped === 1 ? ' is' : 's are'} already in the list.` } : null);
    // With an existing industry already picked, adding a file IS the upload. A new industry name is still being typed: use the button.
    if (industry && industry !== NEW_INDUSTRY) {
      setList(queueItems(itemsRef.current, industry, replace));
      processQueue();
    }
  };

  const retry = (id) => {
    if (!industryValue) { setNotice({ kind: 'error', text: 'Pick the industry first.' }); return; }
    update(id, { status: 'ready', note: '', industry: industryValue, replace });
    processQueue();
  };

  const toggleAuto = (value) => { setAuto(value); saveAutoPublish(value); };

  if (!open) return null;

  const counts = queueCounts(items);
  const waiting = items.filter((i) => i.status === 'ready' && !i.industry).length;
  const live = status?.live;
  const pipeline = pipelineStatus(status, now);
  const steps = stepStates({ items, status, stale: counts.stored > 0 });
  const latest = status?.runs?.[0];
  const activity = (status?.runs || []).slice(0, viewAll ? 10 : 4);
  const locked = Boolean(busy) || uploading || running;
  const toggleDetails = (key) => setShowDetails(showDetails === key ? null : key);

  return (
    <section className="admin-page ingest-page" aria-label="Knowledge ingestion">
      <div className="admin-page-inner">
        {state === 'error' && <p className="bug-error" role="alert">{message} <button type="button" className="pitch-link-btn" onClick={load}>Retry</button></p>}
        {state === 'loading' && !status && <p className="context-empty" role="status">Loading...</p>}

        {status && (
          <>
            <div className={`kb-bar kb-bar--${pipeline.tone}`} role="status">
              <span className="kb-dot" aria-hidden="true" />
              <strong>{STATE_TEXT[pipeline.tone]}</strong>
              <span className="muted">
                {running ? pipeline.detail.replace(/You can close this panel\./, 'You can leave this page.') : `${status.documents ?? '-'} documents in the library`}
              </span>
              <ol className="kb-steps" aria-label="Steps">
                {steps.map((s, i) => (
                  <li key={s.n} className={`kb-step kb-step--${s.state}`} aria-current={s.state === 'active' ? 'step' : undefined}>
                    <span>{s.state === 'done' ? <Icon name="check" size={11} /> : i + 1}</span>{s.label}
                  </li>
                ))}
              </ol>
            </div>

            {pipeline.tone === 'bad' && latest && (
              <div className="ingest-alert" role="alert">
                <Icon name="alert" size={18} />
                <span className="ingest-alert-text"><strong>The last update stopped</strong><span>{failureLine(latest)}</span></span>
                <button type="button" className="pitch-link-btn" onClick={() => toggleDetails('alert')}>{showDetails === 'alert' ? 'Hide details' : 'Details'}</button>
              </div>
            )}
            {pipeline.tone === 'bad' && latest && showDetails === 'alert' && <RunDetails run={latest} />}

            {candidate && (
              <section className="card-v2 publish-card" aria-label="Ready to publish" ref={publishRef}>
                <div>
                  <h3 className="card-v2-title">Ready to publish</h3>
                  <p className="muted">{describeRun(candidate)} The assistant keeps answering from the current library until you publish.</p>
                </div>
                <div className="publish-actions">
                  <button type="button" className="btn-pill" onClick={() => toggleDetails('candidate')}>{showDetails === 'candidate' ? 'Hide details' : 'Details'}</button>
                  <button type="button" className="btn-pill btn-pill--primary" disabled={Boolean(busy)}
                    onClick={() => act('promote', () => promoteIngestion(candidate.id), () => {
                      setList(itemsRef.current.filter((i) => i.status !== 'stored'));
                      return 'Published. The assistant now answers from the new documents.';
                    })}>
                    <Busy on={busy === 'promote'} text="Publishing...">Publish</Busy>
                  </button>
                </div>
                {showDetails === 'candidate' && <RunDetails run={candidate} />}
              </section>
            )}

            <div className="ingest-grid">
              <section className="card-v2" aria-label="Add sources">
                <div className="card-v2-head">
                  <h3 className="card-v2-title">Add documents</h3>
                  <label className="switch" title="Update the assistant as soon as files are added">
                    <input type="checkbox" checked={auto} onChange={(e) => toggleAuto(e.target.checked)} />
                    <span className="switch-track" aria-hidden="true" />
                    Add to the assistant automatically
                  </label>
                </div>

                <div className="ingest-source-row">
                  <label className="field">
                    <span>Industry</span>
                    <select className="input" value={industry} onChange={(e) => setIndustry(e.target.value)} aria-label="Industry">
                      <option value="">Pick the industry</option>
                      {status.industries.map((i) => <option key={i.folder} value={i.folder}>{i.label}</option>)}
                      <option value={NEW_INDUSTRY}>A new industry...</option>
                    </select>
                  </label>
                  {industry === NEW_INDUSTRY && (
                    <label className="field">
                      <span>New industry</span>
                      <input type="text" className="input" value={newIndustry} maxLength={60} placeholder="e.g. Aviation"
                        onChange={(e) => setNewIndustry(e.target.value)} aria-label="New industry name" />
                    </label>
                  )}
                  <label className="ingest-check ingest-replace">
                    <input type="checkbox" checked={replace} onChange={(e) => setReplace(e.target.checked)} /> Replace if it exists
                  </label>
                </div>

                <label
                  className={`ingest-drop${dragOver ? ' is-over' : ''}`}
                  onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={(e) => { e.preventDefault(); setDragOver(false); addFiles(e.dataTransfer?.files); }}
                >
                  <Icon name="upload" size={26} />
                  <span className="ingest-drop-title">Drop files here or <span className="ingest-browse">browse</span></span>
                  <span className="ingest-drop-sub">
                    PDF, Word, PowerPoint, Markdown or text.{' '}
                    {industry && industry !== NEW_INDUSTRY ? 'They upload as soon as you add them.' : 'Pick the industry first to upload on adding.'}
                  </span>
                  <input type="file" multiple accept=".md,.pdf,.docx,.doc,.pptx,.ppt,.txt" className="ingest-file"
                    onChange={(e) => { addFiles(e.target.files); e.target.value = ''; }} />
                </label>

                {items.length > 0 && (
                  <div className="ingest-files">
                    <div className="ingest-files-head">
                      <strong>{items.length} file{items.length === 1 ? '' : 's'}</strong>
                      <button type="button" className="pitch-link-btn" onClick={() => setList(clearItems(itemsRef.current))}>Clear all</button>
                    </div>
                    <ul>
                      {items.map((i) => (
                        <li key={i.id} className="ingest-file-row">
                          <span className={`ingest-kind ingest-kind--${i.kind || 'other'}`} aria-hidden="true">{KIND_LETTER[i.kind] || '?'}</span>
                          <span className="ingest-file-main">
                            <span className="ingest-file-name" title={i.name}>{i.name}</span>
                            <span className="ingest-file-note">{[fileSize(i.size), i.note].filter(Boolean).join(' · ')}</span>
                            {(i.warnings || []).map((w) => <span key={w} className="ingest-file-warn">{w}</span>)}
                          </span>
                          <span className={`chip chip--${statusTone(i.status)}`}>{STATUS_TEXT[i.status]}</span>
                          {canRetry(i) && <button type="button" className="pitch-link-btn" onClick={() => retry(i.id)}>Retry</button>}
                          <button type="button" className="icon-btn" aria-label={`Remove ${i.name}`} disabled={i.status === 'storing'}
                            onClick={() => setList(removeItem(itemsRef.current, i.id))}><Icon name="close" size={14} /></button>
                        </li>
                      ))}
                    </ul>
                    {(waiting > 0 || uploading) && (
                      <div className="ingest-files-actions">
                        <button type="button" className="btn-pill btn-pill--primary" onClick={startQueue} disabled={uploading || !industryValue}>
                          <Busy on={uploading} text="Adding...">{addLabel(waiting)}</Busy>
                        </button>
                        {!uploading && !industryValue && <span className="ingest-hint">Pick the industry first.</span>}
                      </div>
                    )}
                  </div>
                )}

                {notice && <div role={notice.kind === 'error' ? 'alert' : 'status'} className={notice.kind === 'error' ? 'bug-error' : 'ingest-info'}>{notice.text}</div>}

                <div className="ingest-next">
                  <span className="muted">
                    {running ? 'The assistant is being updated.'
                      : wanted ? 'The update starts as soon as the current one is finished.'
                        : auto ? 'New files reach the assistant by themselves. Use this button to run it again.'
                          : 'When your files are added, update the library, then publish.'}
                  </span>
                  <span className="publish-actions">
                    <button type="button" className="pitch-link-btn" disabled={locked} onClick={() => act('preview', () => runIngestion('check'), () => 'Preview started')}>
                      <Busy on={busy === 'preview'} text="Starting...">Preview first</Busy>
                    </button>
                    <button type="button" className={`btn-pill${auto ? '' : ' btn-pill--primary'}`} disabled={locked || Boolean(candidate)}
                      onClick={() => act('run', () => runIngestion('apply', auto), () => 'Updating the library')}>
                      <Busy on={busy === 'run' || running} text="Updating...">Update library</Busy>
                    </button>
                  </span>
                </div>
              </section>

              <aside className="ingest-side">
                <section className="card-v2" aria-label="Live library">
                  <div className="card-v2-head">
                    <h3 className="card-v2-title">Live library</h3>
                    <span className="chip chip--ok">Published</span>
                  </div>
                  <dl className="live-facts">
                    <div><dt>Documents</dt><dd>{status.documents ?? '-'}</dd></div>
                    <div><dt>Last published</dt><dd>{live?.promoted_at ? formatWhen(live.promoted_at) : 'With the app'}</dd></div>
                    {live?.promoted_by && <div><dt>By</dt><dd title={live.promoted_by}>{live.promoted_by.split('@')[0]}</dd></div>}
                  </dl>
                  {live?.source === 'candidate' && (
                    <button type="button" className="btn-pill btn-pill--block" disabled={Boolean(busy)}
                      onClick={() => act('rollback', rollbackIngestion, () => 'The last publish was undone')}>
                      <Busy on={busy === 'rollback'} text="Undoing...">Undo last publish</Busy>
                    </button>
                  )}
                </section>

                <section className="card-v2" aria-label="Recent ingestion activity">
                  <div className="card-v2-head">
                    <h3 className="card-v2-title">Recent updates</h3>
                    {(status.runs || []).length > 4 && <button type="button" className="pitch-link-btn" onClick={() => setViewAll(!viewAll)}>{viewAll ? 'Show less' : 'View all'}</button>}
                  </div>
                  {activity.length === 0 ? (
                    <p className="muted">Nothing has been added from here yet.</p>
                  ) : (
                    <ul className="activity-list">
                      {activity.map((run) => {
                        const a = activityRow(run);
                        return (
                          <li key={a.id} className="activity-row">
                            <span className={`activity-icon activity-icon--${a.tone}`} aria-hidden="true"><Icon name={a.tone === 'bad' ? 'close' : 'check'} size={12} /></span>
                            <span className="activity-text">
                              <strong>{a.title}</strong>
                              <span>{a.when ? formatWhen(a.when) : ''}</span>
                              <span className="activity-detail">{a.text}</span>
                              {a.pill !== 'Running' && <button type="button" className="pitch-link-btn" onClick={() => toggleDetails(a.id)}>{showDetails === a.id ? 'Hide details' : 'Details'}</button>}
                              {showDetails === a.id && <RunDetails run={run} />}
                            </span>
                          </li>
                        );
                      })}
                    </ul>
                  )}
                </section>
              </aside>
            </div>
          </>
        )}
      </div>
    </section>
  );
}

export default AdminIngestionPanel;
