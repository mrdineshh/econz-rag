/**
 * src/components/AdminIngestionPanel.jsx
 * The Knowledge ingestion PAGE (administrators only), in the main area of the app. Three steps: 1 add sources (drop or browse for .md and
 * .pdf files; each is stored in the bucket under sources/<industry>/ and tagged with that industry), 2 review and ingest (what would change,
 * then the real pipeline in the background), 3 publish (make the finished index live, or roll back). Everything shown comes from the server.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { Icon } from './Icon.jsx';
import {
  convertPdfSource, fetchIngestion, fetchIngestionRun, markIngestionSeen, promoteIngestion, rollbackIngestion, runIngestion, uploadSource,
} from '../lib/api.js';
import { fileToBase64 } from '../lib/attachments.js';
import { formatWhen } from '../lib/bugReport.js';
import {
  describeRun, failureLine, fidelityHeadline, headerChips, headerFormFrom, headerGaps, liveLabel, pipelineStatus, storedSummary,
} from '../lib/ingestion.js';
import {
  STATUS_TEXT, activityRow, addItems, changeRows, clearItems, fileSize, nextReady, patchItem, queueCounts, removeItem, reviewRun, statCards,
  statusTone, stepStates,
} from '../lib/ingestQueue.js';

const NEW_INDUSTRY = '__new';
const STAT_ICONS = { documents: 'file', points: 'layers', state: 'check' };

/** The header fields of a source document (title, type, audience, tags, date): shared by the no-header flow and the PDF review. */
function HeaderFields({ form, setForm, docTypes = [] }) {
  return (
    <div className="ingest-fields">
      <label>Title<input type="text" className="admin-note" value={form.title} onChange={(e) => setForm({ ...form, title: e.target.value })} /></label>
      <label>Document type
        <select className="admin-note" value={form.doc_type} onChange={(e) => setForm({ ...form, doc_type: e.target.value })}>
          <option value="">Choose...</option>
          {docTypes.map((t) => <option key={t} value={t}>{t}</option>)}
        </select>
      </label>
      <label>Audience<input type="text" className="admin-note" value={form.primary_audience} onChange={(e) => setForm({ ...form, primary_audience: e.target.value })} /></label>
      <label>Tags (comma separated)<input type="text" className="admin-note" value={form.tags} onChange={(e) => setForm({ ...form, tags: e.target.value })} /></label>
      <label>Last updated<input type="date" className="admin-note" value={form.last_updated} onChange={(e) => setForm({ ...form, last_updated: e.target.value })} /></label>
    </div>
  );
}

function Report({ runId }) {
  const [text, setText] = useState('');
  const [state, setState] = useState('loading');
  useEffect(() => {
    let alive = true;
    fetchIngestionRun(runId)
      .then((run) => { if (alive) { setText(run.report || run.error || 'No report.'); setState('ready'); } })
      .catch((err) => { if (alive) { setText(err.message || 'Could not load the report.'); setState('error'); } });
    return () => { alive = false; };
  }, [runId]);
  return <pre className="ingest-report" aria-busy={state === 'loading'}>{state === 'loading' ? 'Loading...' : text}</pre>;
}

const KIND_LETTER = { markdown: 'M', pdf: 'PDF' };
const addLabel = (n) => (n === 0 ? 'Add files to the bucket' : n === 1 ? 'Add 1 file to the bucket' : `Add ${n} files to the bucket`);
const WORKING = ['storing', 'needs-details', 'needs-review'];

export function AdminIngestionPanel({ open, onClose, onChanged, showToast }) {
  const [status, setStatus] = useState(null);
  const [state, setState] = useState('loading');          // loading | ready | error
  const [message, setMessage] = useState('');
  const [industry, setIndustry] = useState('');
  const [newIndustry, setNewIndustry] = useState('');
  const [replace, setReplace] = useState(false);
  const [notice, setNotice] = useState(null);             // { kind: 'error' | 'info', text }
  const [items, setItems] = useState([]);                 // the selected files, each with its own status
  const [stale, setStale] = useState(false);              // files were added after the last preview: it no longer lists them
  const [dragOver, setDragOver] = useState(false);
  const [pending, setPending] = useState(null);           // a file waiting for the administrator to confirm its header
  const [needs, setNeeds] = useState(null);               // { message, missing, suggested }
  const [editHeader, setEditHeader] = useState(false);    // the header fields are shown only when asked for (or when something is missing)
  const [form, setForm] = useState(headerFormFrom());
  const [busy, setBusy] = useState('');                   // upload | run | promote | rollback
  const [showReport, setShowReport] = useState(null);
  const [viewAll, setViewAll] = useState(false);
  const [now, setNow] = useState(() => Date.now());
  const [draft, setDraft] = useState(null);               // a PDF converted to Markdown, waiting for the administrator's review
  const [draftText, setDraftText] = useState('');         // the Markdown as the administrator is editing it
  const [checked, setChecked] = useState(false);          // "I compared it with the original": required before it can be added
  const [pdfUrl, setPdfUrl] = useState('');               // the original PDF, to open beside the draft
  const itemsRef = useRef([]);
  const nextIdRef = useRef(1);
  const processingRef = useRef(false);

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
      setMessage(err.message || 'Could not load the ingestion status.');
      setState('error');
    }
  }, [onChanged]);

  useEffect(() => { if (open) load(); }, [open, load]);

  // While a run is going the status is read every 3 seconds (real status of the real run); otherwise every 20.
  const running = Boolean(status?.running);
  useEffect(() => {
    if (!open) return undefined;
    const timer = setInterval(() => { setNow(Date.now()); load(); }, running ? 3000 : 20000);
    return () => clearInterval(timer);
  }, [open, running, load]);

  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => { if (e.key === 'Escape') onClose?.(); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  useEffect(() => () => { if (pdfUrl) URL.revokeObjectURL(pdfUrl); }, [pdfUrl]);

  const industryValue = industry === NEW_INDUSTRY ? newIndustry.trim() : industry;

  // ── The selected files ──────────────────────────────────────────────────────
  const addFiles = (fileList) => {
    const { items: next, nextId, skipped } = addItems(itemsRef.current, fileList, nextIdRef.current);
    nextIdRef.current = nextId;
    setList(next);
    setNotice(skipped ? { kind: 'info', text: `${skipped} file${skipped === 1 ? ' is' : 's are'} already in the list.` } : null);
  };

  const markStored = (id, result, name) => {
    const s = storedSummary(result);
    update(id, { status: 'stored', path: s.path, note: [s.industry && `Tagged: ${s.industry}`, s.note].filter(Boolean).join(' · '), warnings: result.warnings || [] });
    setStale(true);
    showToast?.(`${name} was added to the bucket`);
    load();
  };

  /** Store the files one after another. It stops at a file that needs the administrator (a header to confirm, a PDF to review) and goes on after. */
  const processQueue = async () => {
    if (processingRef.current) return;
    if (!industryValue) { setNotice({ kind: 'error', text: 'Pick the industry first.' }); return; }
    processingRef.current = true;
    setBusy('upload');
    setNotice(null);
    try {
      for (;;) {
        const item = nextReady(itemsRef.current);
        if (!item) break;
        update(item.id, { status: 'storing', note: '' });
        try {
          if (item.kind === 'pdf') {
            const pdfBase64 = await fileToBase64(item.file);
            const result = await convertPdfSource({ filename: item.name, industry: industryValue, pdfBase64 });
            setDraft({ ...result, pdfName: item.name, pdfBase64, itemId: item.id });
            setDraftText(result.markdown);
            setForm(headerFormFrom(result.header));
            setChecked(false);
            setPdfUrl(URL.createObjectURL(item.file));
            update(item.id, { status: 'needs-review', note: 'Check the converted draft below.' });
            break;
          }
          const text = await item.file.text();
          const result = await uploadSource({ filename: item.name, industry: industryValue, text, replace });
          if (result.needs_header) {
            const next = headerFormFrom(result.suggested);
            setPending({ name: item.name, text, industry: industryValue, itemId: item.id });
            setNeeds(result);
            setForm(next);
            setEditHeader(headerGaps(next, result.missing || []).length > 0);      // open the fields only when something still has to be filled in
            update(item.id, { status: 'needs-details', note: 'No header: confirm the details below.' });
            break;
          }
          markStored(item.id, result, item.name);
        } catch (err) {
          update(item.id, { status: 'error', note: err.message || 'The file could not be stored.' });
        }
      }
    } finally {
      processingRef.current = false;
      setBusy('');
    }
  };

  const skipActive = (id) => { update(id, { status: 'skipped', note: 'Not added.' }); };

  const confirmHeader = async () => {
    if (!pending) return;
    setBusy('upload');
    setNotice(null);
    let again = false;
    try {
      const result = await uploadSource({ filename: pending.name, industry: pending.industry, text: pending.text, replace, header: form });
      if (result.needs_header) { setNeeds(result); setEditHeader(true); return; }
      markStored(pending.itemId, result, pending.name);
      setPending(null);
      setNeeds(null);
      setEditHeader(false);
      again = true;
    } catch (err) {
      setNotice({ kind: 'error', text: err.message || 'The file could not be stored.' });
    } finally {
      setBusy('');
    }
    if (again) processQueue();
  };

  const cancelHeader = () => {
    if (pending) skipActive(pending.itemId);
    setPending(null);
    setNeeds(null);
    processQueue();
  };

  const closeDraft = () => { setDraft(null); setDraftText(''); setChecked(false); setPdfUrl(''); };

  const approveDraft = async () => {
    if (!draft) return;
    setBusy('upload');
    setNotice(null);
    let again = false;
    try {
      const result = await uploadSource({
        filename: draft.markdown_filename, industry: draft.industry, text: draftText, replace, header: form,
        original: { name: draft.pdfName, b64: draft.pdfBase64 },
      });
      if (result.needs_header) { setNotice({ kind: 'error', text: `${result.message} Missing: ${(result.missing || []).join(', ')}.` }); return; }
      markStored(draft.itemId, result, draft.markdown_filename);
      closeDraft();
      again = true;
    } catch (err) {
      setNotice({ kind: 'error', text: err.message || 'The document could not be stored.' });
    } finally {
      setBusy('');
    }
    if (again) processQueue();
  };

  const discardDraft = () => {
    if (draft) skipActive(draft.itemId);
    closeDraft();
    processQueue();
  };

  const act = async (kind, call, done) => {
    setBusy(kind);
    try {
      const result = await call();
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

  if (!open) return null;

  const counts = queueCounts(items);
  const gaps = headerGaps(form, needs?.missing || []);
  const candidate = status?.candidate;
  const live = status?.live;
  const pipeline = pipelineStatus(status, now);
  const review = status ? reviewRun(status) : null;
  const table = changeRows(review);
  const steps = stepStates({ items, status, stale });
  const stats = statCards(status, pipeline.tone);
  const latest = status?.runs?.[0];
  const activity = (status?.runs || []).slice(0, viewAll ? 10 : 3).map(activityRow);
  const busyAny = Boolean(busy) || counts.working > 0;
  const startIngest = () => { setStale(false); act('run', () => runIngestion('apply'), () => 'Ingestion started'); };
  const startPreview = () => { setStale(false); act('run', () => runIngestion('check'), () => 'Preview started'); };
  const toggleReport = (key) => setShowReport(showReport === key ? null : key);

  return (
    <section className="admin-page ingest-page" aria-label="Knowledge ingestion">
      <div className="admin-page-inner">
        {state === 'error' && <p className="bug-error" role="alert">{message} <button type="button" className="pitch-link-btn" onClick={load}>Retry</button></p>}
        {state === 'loading' && !status && <p className="context-empty" role="status">Loading...</p>}

        {status && (
          <>
            <div className="ingest-stats">
              {stats.map((s) => (
                <div key={s.key} className={`page-card stat-card stat-card--${s.tone}`}>
                  <span className="stat-icon" aria-hidden="true"><Icon name={STAT_ICONS[s.key]} size={22} /></span>
                  <span className="stat-text"><strong>{s.value}</strong><span>{s.label}{s.sub && <em>{s.sub}</em>}</span></span>
                </div>
              ))}
            </div>

            {pipeline.tone === 'bad' && latest && (
              <div className="ingest-alert" role="alert">
                <Icon name="alert" size={18} />
                <span className="ingest-alert-text"><strong>The last ingestion stopped</strong><span>{failureLine(latest)}</span></span>
                <button type="button" className="pitch-link-btn" onClick={() => toggleReport(`s${latest.id}`)}>{showReport === `s${latest.id}` ? 'Hide report' : 'Show report'}</button>
              </div>
            )}
            {pipeline.tone === 'bad' && latest && showReport === `s${latest.id}` && <Report runId={latest.id} />}

            <ol className="ingest-stepper" aria-label="Steps">
              {steps.map((s, i) => (
                <li key={s.n} className="ingest-stepper-item">
                  <span className={`ingest-pill ingest-pill--${s.state}`} aria-current={s.state === 'active' ? 'step' : undefined}>
                    <span className="ingest-pill-n">{s.state === 'done' ? <Icon name="check" size={12} /> : s.n}</span>{s.label}
                  </span>
                  {i < steps.length - 1 && <Icon name="arrowright" size={18} className="ingest-stepper-arrow" />}
                </li>
              ))}
            </ol>

            <div className="ingest-grid">
              <div className="ingest-main">
                <section className="page-card" aria-label="Add sources">
                  <div className="ingest-source-row">
                    <label className="ingest-field">Industry
                      <select className="admin-note" value={industry} onChange={(e) => setIndustry(e.target.value)} aria-label="Industry">
                        <option value="">Pick the industry</option>
                        {status.industries.map((i) => <option key={i.folder} value={i.folder}>{i.label}</option>)}
                        <option value={NEW_INDUSTRY}>A new industry...</option>
                      </select>
                    </label>
                    {industry === NEW_INDUSTRY && (
                      <label className="ingest-field">New industry
                        <input type="text" className="admin-note" value={newIndustry} maxLength={60} placeholder="e.g. Human Resource Management (HRM)"
                          onChange={(e) => setNewIndustry(e.target.value)} aria-label="New industry name" />
                      </label>
                    )}
                  </div>

                  <div
                    className={`ingest-drop${dragOver ? ' is-over' : ''}`}
                    onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
                    onDragLeave={() => setDragOver(false)}
                    onDrop={(e) => { e.preventDefault(); setDragOver(false); addFiles(e.dataTransfer?.files); }}
                  >
                    <Icon name="upload" size={30} />
                    <p>
                      Drag and drop files here or{' '}
                      <label className="ingest-browse">Browse files
                        <input type="file" multiple accept=".md,.pdf,text/markdown,application/pdf" className="ingest-file"
                          onChange={(e) => { addFiles(e.target.files); e.target.value = ''; }} />
                      </label>
                    </p>
                    <p className="ingest-supports">Supports <span className="chip chip--info">Markdown (.md)</span> <span className="chip chip--info">PDF (.pdf)</span></p>
                  </div>

                  {items.length > 0 && (
                    <div className="ingest-files">
                      <div className="ingest-files-head">
                        <strong>Selected files ({items.length})</strong>
                        <button type="button" className="pitch-link-btn" onClick={() => setList(clearItems(itemsRef.current))}>Clear all</button>
                      </div>
                      <ul>
                        {items.map((i) => (
                          <li key={i.id} className="ingest-file-row">
                            <span className={`ingest-kind ingest-kind--${i.kind || 'other'}`} aria-hidden="true">{KIND_LETTER[i.kind] || '?'}</span>
                            <span className="ingest-file-main">
                              <span className="ingest-file-name" title={i.name}>{i.name}</span>
                              {i.path && <code>{i.path}</code>}
                              {i.note && <span className="ingest-file-note">{i.note}</span>}
                              {(i.warnings || []).map((w) => <span key={w} className="ingest-file-note">{w}</span>)}
                            </span>
                            <span className="ingest-file-size">{fileSize(i.size)}</span>
                            <span className={`chip chip--${statusTone(i.status)}`}>{STATUS_TEXT[i.status]}</span>
                            <button type="button" className="icon-btn" aria-label={`Remove ${i.name}`} disabled={WORKING.includes(i.status)}
                              onClick={() => setList(removeItem(itemsRef.current, i.id))}><Icon name="close" size={14} /></button>
                          </li>
                        ))}
                      </ul>
                      <div className="ingest-files-actions">
                        <button type="button" className="btn-pill btn-pill--primary" onClick={processQueue} disabled={counts.ready === 0 || busyAny || !industryValue}
                          title={!industryValue ? 'Pick the industry first' : undefined}>
                          {busy === 'upload' ? 'Working...' : addLabel(counts.ready)}
                        </button>
                        <label className="ingest-check">
                          <input type="checkbox" checked={replace} onChange={(e) => setReplace(e.target.checked)} /> Replace if it exists
                        </label>
                        {counts.ready > 0 && !industryValue && <span className="ingest-hint">Pick the industry first.</span>}
                      </div>
                    </div>
                  )}

                  {notice && <div role={notice.kind === 'error' ? 'alert' : 'status'} className={notice.kind === 'error' ? 'bug-error' : 'ingest-hint'}>{notice.text}</div>}

                  {draft && (
                    <div className="ingest-card ingest-draft" role="group" aria-label="Review the converted PDF">
                      <p className="ingest-line"><strong>{draft.pdfName}</strong> became Markdown ({draft.pages} page{draft.pages === 1 ? '' : 's'}). Check it, then approve.</p>
                      {(() => {
                        const headline = fidelityHeadline(draft.fidelity);
                        return <div role="status" className={headline.tone === 'ok' ? 'ingest-ok' : 'bug-error'}>{headline.text}</div>;
                      })()}
                      {(draft.fidelity?.reasons || []).map((r) => <div key={r} className="ingest-hint">{r}</div>)}
                      {draft.fidelity?.unknown_words?.length > 0 && (
                        <div className="ingest-hint">Double-check these words (not in the PDF): {draft.fidelity.unknown_words.join(', ')}</div>
                      )}
                      {draft.repairs?.length > 0 && (
                        <div className="ingest-hint">Fixed from the PDF's own text: {draft.repairs.map((r) => `${r.from} to ${r.to} (${r.count}x)`).join(', ')}</div>
                      )}
                      {draft.retried && <div className="ingest-hint">The first attempt looped and was retried without tables: check any table-like content.</div>}
                      {pdfUrl && <a className="pitch-link-btn" href={pdfUrl} target="_blank" rel="noreferrer">Open the original PDF</a>}
                      <label className="ingest-label">The draft (edit anything that is wrong)
                        <textarea className="ingest-textarea" value={draftText} onChange={(e) => setDraftText(e.target.value)} rows={14} spellCheck={false} />
                      </label>
                      <details className="ingest-more">
                        <summary>Details: title, type, audience, tags</summary>
                        <HeaderFields form={form} setForm={setForm} docTypes={status.doc_types || []} />
                      </details>
                      <label className="ingest-check">
                        <input type="checkbox" checked={checked} onChange={(e) => setChecked(e.target.checked)} /> I compared it with the original PDF
                      </label>
                      <div className="admin-bug-actions">
                        <button type="button" className="btn-pill btn-pill--primary" onClick={approveDraft}
                          disabled={busy === 'upload' || !checked || headerGaps(form, ['title', 'doc_type', 'primary_audience', 'last_updated']).length > 0 || draftText.trim().length < 40}>
                          Approve and store
                        </button>
                        <button type="button" className="btn-pill" onClick={discardDraft} disabled={busy === 'upload'}>Discard</button>
                      </div>
                    </div>
                  )}

                  {needs && pending && (
                    <div className="ingest-card" role="group" aria-label="Details for the file">
                      <p className="ingest-line"><strong>{pending.name}</strong> has no header, so I filled one in:</p>
                      <ul className="ingest-chips">
                        {headerChips(form, needs.suggested?.industry || '').map(([k, v]) => <li key={k}><span>{k}</span>{v}</li>)}
                      </ul>
                      {!editHeader && <button type="button" className="pitch-link-btn" onClick={() => setEditHeader(true)}><Icon name="edit" size={13} /> Edit details</button>}
                      {editHeader && <HeaderFields form={form} setForm={setForm} docTypes={status.doc_types || []} />}
                      <div className="admin-bug-actions">
                        <button type="button" className="btn-pill btn-pill--primary" onClick={confirmHeader} disabled={busy === 'upload' || gaps.length > 0}>Store in bucket</button>
                        <button type="button" className="btn-pill" onClick={cancelHeader} disabled={busy === 'upload'}>Skip this file</button>
                        {gaps.length > 0 && <span className="ingest-hint">Still needed: {gaps.join(', ')}</span>}
                      </div>
                    </div>
                  )}
                </section>

                <section className="page-card" aria-label="Review changes">
                  <div className="page-card-head">
                    <h3 className="page-card-title">Review changes <span className="page-card-sub">(vs. last version)</span></h3>
                    {review && <button type="button" className="pitch-link-btn" onClick={() => toggleReport(`v${review.id}`)}>{showReport === `v${review.id}` ? 'Hide report' : 'View report'}</button>}
                  </div>

                  {status.running ? (
                    <p className="ingest-line" role="status">Reading the bucket, updating the database and building the new index. You can leave this page.</p>
                  ) : review && table.rows.length > 0 ? (
                    <>
                      <table className="ingest-table">
                        <thead><tr><th>File name</th><th>Change</th><th>Status</th></tr></thead>
                        <tbody>
                          {table.rows.map((r) => (
                            <tr key={`${r.change}-${r.id}`}>
                              <td title={r.id}><Icon name="file" size={14} /> {r.name}</td>
                              <td><span className={`chip chip--${r.change === 'New' ? 'ok' : 'info'}`}>{r.change}</span></td>
                              <td>{r.status}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                      <p className="ingest-hint">
                        {table.unchanged > 0 && `${table.unchanged} other file${table.unchanged === 1 ? '' : 's'} unchanged. `}
                        {table.invalid > 0 && `${table.invalid} file${table.invalid === 1 ? ' is' : 's are'} skipped until the header is fixed. `}
                        {stale && !candidate && 'You added files after this preview: preview again to include them.'}
                      </p>
                    </>
                  ) : (
                    <p className="ingest-hint">
                      {counts.stored > 0 || stale
                        ? 'Preview the changes to see what the new files will add before you ingest.'
                        : 'Nothing to review yet. Add files, then preview the changes here.'}
                    </p>
                  )}
                  {review && showReport === `v${review.id}` && <Report runId={review.id} />}

                  {!status.running && (
                    <div className="ingest-files-actions">
                      <button type="button" className="btn-pill" disabled={Boolean(busy)} onClick={startPreview}>Preview changes</button>
                      <button type="button" className="btn-pill btn-pill--primary" disabled={Boolean(busy) || Boolean(candidate)} onClick={startIngest}>
                        <Icon name="bolt" size={14} /> {table.rows.length > 0 && !candidate ? `Ingest ${table.rows.length} change${table.rows.length === 1 ? '' : 's'}` : 'Ingest'}
                      </button>
                      {candidate && <span className="ingest-hint">Publish the waiting result (or roll back) before ingesting again.</span>}
                    </div>
                  )}
                </section>
              </div>

              <aside className="ingest-side">
                {candidate && (
                  <section className="page-card ingest-publish" aria-label="Ready to publish">
                    <div className="page-card-head"><h3 className="page-card-title">Ready to publish</h3><span className="chip chip--warn">Waiting</span></div>
                    <p className="ingest-line">{describeRun(candidate)}</p>
                    <p className="ingest-hint">
                      New index: {candidate.candidate_points ?? '?'} points. Searches keep using the current index until you publish.
                      {candidate.summary?.first_run && ' This was the first ingestion from here, so existing files counted as new; unchanged content was not embedded again.'}
                    </p>
                    <div className="admin-bug-actions">
                      <button type="button" className="btn-pill btn-pill--primary" disabled={Boolean(busy)}
                        onClick={() => act('promote', () => promoteIngestion(candidate.id), () => 'The new index is live')}>Publish</button>
                      <button type="button" className="btn-pill" onClick={() => toggleReport(`c${candidate.id}`)}>{showReport === `c${candidate.id}` ? 'Hide report' : 'Show report'}</button>
                    </div>
                    {showReport === `c${candidate.id}` && <Report runId={candidate.id} />}
                  </section>
                )}

                <section className="page-card live-card" aria-label="Live index">
                  <div className="page-card-head"><h3 className="page-card-title"><span className="live-dot" aria-hidden="true" /> Live index</h3><span className="chip chip--ok">Published</span></div>
                  <p className="live-points">{Number.isFinite(live?.points) ? live.points.toLocaleString('en-US') : '-'}</p>
                  <p className="live-points-label">Indexed points</p>
                  <dl className="live-facts">
                    <div><dt>Serving</dt><dd>{liveLabel(live).replace(/ \(.*\)$/, '')}</dd></div>
                    <div><dt>Last published</dt><dd>{live?.promoted_at ? formatWhen(live.promoted_at) : 'With the deployed version'}</dd></div>
                    {live?.promoted_by && <div><dt>By</dt><dd>{live.promoted_by}</dd></div>}
                  </dl>
                  {live?.source === 'candidate' && (
                    <button type="button" className="btn-pill btn-pill--block" disabled={Boolean(busy)}
                      onClick={() => act('rollback', rollbackIngestion, (r) => `Rolled back to ${r.now === 'image' ? 'the built-in index' : `run ${r.now}`}`)}>
                      Roll back the last publish
                    </button>
                  )}
                </section>

                <section className="page-card" aria-label="Recent ingestion activity">
                  <div className="page-card-head">
                    <h3 className="page-card-title">Recent ingestion activity</h3>
                    {(status.runs || []).length > 3 && <button type="button" className="pitch-link-btn" onClick={() => setViewAll(!viewAll)}>{viewAll ? 'Show less' : 'View all'}</button>}
                  </div>
                  {activity.length === 0 ? (
                    <p className="ingest-hint">Nothing has been ingested from here yet.</p>
                  ) : (
                    <ul className="activity-list">
                      {activity.map((a) => (
                        <li key={a.id} className="activity-row">
                          <span className={`activity-icon activity-icon--${a.tone}`} aria-hidden="true"><Icon name={a.tone === 'bad' ? 'close' : 'check'} size={13} /></span>
                          <span className="activity-text">
                            <strong>{a.title}</strong>
                            <span>{a.when ? formatWhen(a.when) : ''}</span>
                            <span className="activity-detail">{a.text}</span>
                            {a.pill !== 'Running' && <button type="button" className="pitch-link-btn" onClick={() => toggleReport(`r${a.id}`)}>{showReport === `r${a.id}` ? 'Hide report' : 'Show report'}</button>}
                            {showReport === `r${a.id}` && <Report runId={a.id} />}
                          </span>
                          <span className={`chip chip--${a.tone === 'bad' ? 'bad' : a.pill === 'Preview' ? 'info' : a.tone === 'muted' ? 'muted' : 'ok'}`}>{a.pill}</span>
                        </li>
                      ))}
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
