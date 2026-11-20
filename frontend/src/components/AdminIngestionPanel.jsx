/**
 * src/components/AdminIngestionPanel.jsx
 * The administrator's Knowledge ingestion panel. Attach a Markdown file (it is stored in the bucket under sources/<industry>/; a file
 * with no header gets one from the details the administrator confirms), run the real ingestion in the background, see its real status
 * and report, then make the result live or roll back. Everything shown comes from the server; nothing here is simulated.
 * Opened from the Context panel (administrators only); the server refuses everyone else.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { Icon } from './Icon.jsx';
import {
  convertPdfSource, fetchIngestion, fetchIngestionRun, markIngestionSeen, promoteIngestion, rollbackIngestion, runIngestion, uploadSource,
} from '../lib/api.js';
import { fileToBase64 } from '../lib/attachments.js';
import { formatWhen } from '../lib/bugReport.js';
import {
  checkLocalFile, describeRun, elapsed, fidelityHeadline, fileKind, headerFormFrom, headerGaps,
} from '../lib/ingestion.js';

const NEW_INDUSTRY = '__new';
const FIELD_LABELS = { title: 'Title', doc_type: 'Document type', primary_audience: 'Audience', tags: 'Tags', last_updated: 'Last updated' };

/** The header fields of a source document (title, type, audience, tags, date): shared by the no-header flow and the PDF review. */
function HeaderFields({ form, setForm, docTypes = [] }) {
  return (
    <>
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
    </>
  );
}

function RunPill({ run }) {
  if (run.status === 'running') return <span className="pill pill--off">Running</span>;
  if (run.status === 'failed') return <span className="pill pill--off">Failed</span>;
  return <span className="pill pill--on">{run.mode === 'check' ? 'Preview' : 'Done'}</span>;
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

export function AdminIngestionPanel({ open, onClose, onChanged, showToast }) {
  const [status, setStatus] = useState(null);
  const [state, setState] = useState('loading');          // loading | ready | error
  const [message, setMessage] = useState('');
  const [industry, setIndustry] = useState('');
  const [newIndustry, setNewIndustry] = useState('');
  const [replace, setReplace] = useState(false);
  const [notice, setNotice] = useState(null);             // { kind: 'ok' | 'error', text, warnings }
  const [pending, setPending] = useState(null);           // a file waiting for the administrator to confirm its header
  const [needs, setNeeds] = useState(null);               // { message, missing }
  const [form, setForm] = useState(headerFormFrom());
  const [busy, setBusy] = useState('');                   // upload | run | promote | rollback
  const [showReport, setShowReport] = useState(null);
  const [now, setNow] = useState(() => Date.now());
  const [draft, setDraft] = useState(null);               // a PDF converted to Markdown, waiting for the administrator's review
  const [draftText, setDraftText] = useState('');         // the Markdown as the administrator is editing it
  const [checked, setChecked] = useState(false);          // "I compared it with the original": required before it can be added
  const [pdfUrl, setPdfUrl] = useState('');               // the original PDF, to open beside the draft
  const closeRef = useRef(null);
  const fileRef = useRef(null);

  const load = useCallback(async () => {
    try {
      const result = await fetchIngestion();
      setStatus(result);
      setState('ready');
      // Opening the panel is "looking": finished runs the administrator had not seen are marked seen, which clears the badge.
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
    closeRef.current?.focus();
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  const industryValue = industry === NEW_INDUSTRY ? newIndustry.trim() : industry;

  const send = async (file, header = null) => {
    setNotice(null);
    const local = checkLocalFile(file);
    if (local) { setNotice({ kind: 'error', text: local }); return; }
    if (!industryValue) { setNotice({ kind: 'error', text: 'Pick the industry this file belongs to first.' }); return; }
    setBusy('upload');
    try {
      const text = await file.text();
      const result = await uploadSource({ filename: file.name, industry: industryValue, text, replace, header });
      if (result.needs_header) {
        setPending({ name: file.name, text, industry: industryValue });
        setNeeds(result);
        setForm(headerFormFrom(result.suggested));
        return;
      }
      setPending(null);
      setNeeds(null);
      const added = result.header_added?.length ? ` Header added for: ${result.header_added.map((f) => FIELD_LABELS[f] || f).join(', ')}.` : '';
      setNotice({ kind: 'ok', text: `Stored ${result.object_name}.${added}`, warnings: result.warnings });
      showToast?.(`${file.name} was added to the bucket`);
      load();
    } catch (err) {
      setNotice({ kind: 'error', text: err.message || 'The file could not be stored.' });
    } finally {
      setBusy('');
      if (fileRef.current) fileRef.current.value = '';
    }
  };

  const onPick = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (fileKind(file.name) === 'pdf') convertPdf(file); else send(file);
  };

  useEffect(() => () => { if (pdfUrl) URL.revokeObjectURL(pdfUrl); }, [pdfUrl]);

  // A PDF is never stored as it is: it becomes a Markdown draft that the administrator reviews against the original first.
  const convertPdf = async (file) => {
    setNotice(null);
    const local = checkLocalFile(file);
    if (local) { setNotice({ kind: 'error', text: local }); return; }
    if (!industryValue) { setNotice({ kind: 'error', text: 'Pick the industry this file belongs to first.' }); return; }
    setBusy('convert');
    try {
      const pdfBase64 = await fileToBase64(file);
      const result = await convertPdfSource({ filename: file.name, industry: industryValue, pdfBase64 });
      setDraft({ ...result, pdfName: file.name, pdfBase64 });
      setDraftText(result.markdown);
      setForm(headerFormFrom(result.header));
      setChecked(false);
      setPending(null);
      setNeeds(null);
      setPdfUrl(URL.createObjectURL(file));
    } catch (err) {
      setNotice({ kind: 'error', text: err.message || 'The PDF could not be converted.' });
    } finally {
      setBusy('');
      if (fileRef.current) fileRef.current.value = '';
    }
  };

  const discardDraft = () => { setDraft(null); setDraftText(''); setChecked(false); setPdfUrl(''); };

  const approveDraft = async () => {
    if (!draft) return;
    setBusy('upload');
    setNotice(null);
    try {
      const result = await uploadSource({
        filename: draft.markdown_filename, industry: draft.industry, text: draftText, replace, header: form,
        original: { name: draft.pdfName, b64: draft.pdfBase64 },
      });
      if (result.needs_header) { setNotice({ kind: 'error', text: `${result.message} Missing: ${(result.missing || []).join(', ')}.` }); return; }
      setNotice({ kind: 'ok', text: `Stored ${result.object_name}.${result.original_stored ? ' The original PDF is kept for reference.' : ''}`, warnings: result.warnings });
      showToast?.(`${draft.markdown_filename} was added to the bucket`);
      discardDraft();
      load();
    } catch (err) {
      setNotice({ kind: 'error', text: err.message || 'The document could not be stored.' });
    } finally {
      setBusy('');
    }
  };

  const confirmHeader = async () => {
    if (!pending) return;
    setBusy('upload');
    setNotice(null);
    try {
      const result = await uploadSource({ filename: pending.name, industry: pending.industry, text: pending.text, replace, header: form });
      if (result.needs_header) { setNeeds(result); return; }
      setPending(null);
      setNeeds(null);
      const added = result.header_added?.length ? ` Header added for: ${result.header_added.map((f) => FIELD_LABELS[f] || f).join(', ')}.` : '';
      setNotice({ kind: 'ok', text: `Stored ${result.object_name}.${added}`, warnings: result.warnings });
      showToast?.(`${pending.name} was added to the bucket`);
      load();
    } catch (err) {
      setNotice({ kind: 'error', text: err.message || 'The file could not be stored.' });
    } finally {
      setBusy('');
    }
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

  const gaps = headerGaps(form, needs?.missing || []);
  const candidate = status?.candidate;
  const live = status?.live;
  const startedLabel = status?.running ? elapsed(status.running.started_at, now) : '';

  return (
    <>
      <div className="profile-backdrop" onClick={onClose} aria-hidden="true" />
      <aside className="profile-panel admin-panel" role="dialog" aria-modal="true" aria-label="Knowledge ingestion">
        <div className="profile-head">
          <span className="profile-title"><Icon name="file" /> Knowledge ingestion</span>
          <span className="admin-head-actions">
            <button type="button" className="icon-btn" onClick={load} aria-label="Refresh"><Icon name="refresh" /></button>
            <button ref={closeRef} type="button" className="icon-btn" onClick={onClose} aria-label="Close knowledge ingestion"><Icon name="close" /></button>
          </span>
        </div>

        <p className="profile-note">Add a source document, ingest it, then make the result live. Nothing changes for users until you press Make live.</p>

        {state === 'error' && <p className="bug-error" role="alert">{message} <button type="button" className="pitch-link-btn" onClick={load}>Retry</button></p>}
        {state === 'loading' && !status && <p className="context-empty" role="status">Loading...</p>}

        {status && (
          <>
            <section className="ingest-block" aria-label="Add a source file">
              <h3 className="context-label">1. Add a source file</h3>
              <div className="ingest-row">
                <select className="admin-note" value={industry} onChange={(e) => setIndustry(e.target.value)} aria-label="Industry">
                  <option value="">Pick the industry</option>
                  {status.industries.map((i) => <option key={i.folder} value={i.folder}>{i.label}</option>)}
                  <option value={NEW_INDUSTRY}>A new industry...</option>
                </select>
                {industry === NEW_INDUSTRY && (
                  <input type="text" className="admin-note" value={newIndustry} maxLength={60} placeholder="New industry name"
                    onChange={(e) => setNewIndustry(e.target.value)} aria-label="New industry name" />
                )}
              </div>
              <div className="ingest-row">
                <label className={`btn-pill btn-pill--primary${busy === 'upload' || busy === 'convert' ? ' is-disabled' : ''}`}>
                  <Icon name="plus" /> {busy === 'convert' ? 'Converting the PDF...' : 'Attach a Markdown or PDF file'}
                  <input ref={fileRef} type="file" accept=".md,.pdf,text/markdown,application/pdf" className="ingest-file" onChange={onPick}
                    disabled={busy === 'upload' || busy === 'convert'} />
                </label>
                <label className="ingest-check">
                  <input type="checkbox" checked={replace} onChange={(e) => setReplace(e.target.checked)} /> Replace if it already exists
                </label>
              </div>
              <p className="ingest-hint">
                Markdown is stored as it is (a file with no header is fine: you confirm its details and the header is added for you). A PDF is
                converted to a Markdown draft that you review against the original before it is added.
              </p>

              {draft && (
                <div className="ingest-header-form ingest-draft" role="group" aria-label="Review the converted PDF">
                  <p className="ingest-hint"><strong>{draft.pdfName}</strong> converted to Markdown ({draft.pages} page{draft.pages === 1 ? '' : 's'}). Nothing is stored until you approve it.</p>
                  {(() => {
                    const headline = fidelityHeadline(draft.fidelity);
                    return <div role="status" className={headline.tone === 'ok' ? 'ingest-ok' : 'bug-error'}>{headline.text}</div>;
                  })()}
                  {(draft.fidelity?.reasons || []).map((r) => <div key={r} className="ingest-hint">{r}</div>)}
                  {draft.fidelity?.unknown_words?.length > 0 && (
                    <div className="ingest-hint">Words to double-check (not found in the PDF): {draft.fidelity.unknown_words.join(', ')}</div>
                  )}
                  {draft.repairs?.length > 0 && (
                    <div className="ingest-hint">
                      Corrected automatically from the PDF's own text (a letter misread): {draft.repairs.map((r) => `${r.from} to ${r.to} (${r.count}x)`).join(', ')}
                    </div>
                  )}
                  {draft.retried && <div className="ingest-hint">The first attempt looped and was retried without tables, so check any table-like content.</div>}
                  {pdfUrl && <a className="pitch-link-btn" href={pdfUrl} target="_blank" rel="noreferrer">Open the original PDF in a new tab</a>}
                  <label>The draft, as Markdown (edit anything that is wrong)
                    <textarea className="ingest-textarea" value={draftText} onChange={(e) => setDraftText(e.target.value)} rows={16} spellCheck={false} />
                  </label>
                  <HeaderFields form={form} setForm={setForm} docTypes={status.doc_types || []} />
                  <label className="ingest-check">
                    <input type="checkbox" checked={checked} onChange={(e) => setChecked(e.target.checked)} /> I compared this draft with the original PDF
                  </label>
                  <div className="admin-bug-actions">
                    <button type="button" className="btn-pill btn-pill--primary" onClick={approveDraft}
                      disabled={busy === 'upload' || !checked || headerGaps(form, ['title', 'doc_type', 'primary_audience', 'last_updated']).length > 0 || draftText.trim().length < 40}>
                      Approve and add
                    </button>
                    <button type="button" className="btn-pill" onClick={discardDraft} disabled={busy === 'upload'}>Discard</button>
                    {!checked && <span className="ingest-hint">Tick the box once you have compared it.</span>}
                  </div>
                </div>
              )}

              {needs && pending && (
                <div className="ingest-header-form" role="group" aria-label="Header for the file">
                  <p className="ingest-hint"><strong>{pending.name}</strong>: {needs.message} Suggested values are filled in; change anything that is wrong.</p>
                  <HeaderFields form={form} setForm={setForm} docTypes={status.doc_types || []} />
                  <div className="admin-bug-actions">
                    <button type="button" className="btn-pill btn-pill--primary" onClick={confirmHeader} disabled={busy === 'upload' || gaps.length > 0}>Add header and store</button>
                    <button type="button" className="btn-pill" onClick={() => { setPending(null); setNeeds(null); }}>Cancel</button>
                    {gaps.length > 0 && <span className="ingest-hint">Still needed: {gaps.join(', ')}</span>}
                  </div>
                </div>
              )}

              {notice && (
                <div role={notice.kind === 'error' ? 'alert' : 'status'} className={notice.kind === 'error' ? 'bug-error' : 'ingest-ok'}>
                  {notice.text}
                  {(notice.warnings || []).map((w) => <div key={w} className="ingest-hint">{w}</div>)}
                </div>
              )}
            </section>

            <section className="ingest-block" aria-label="Ingest">
              <h3 className="context-label">2. Ingest</h3>
              {status.running ? (
                <p className="ingest-running" role="status">
                  Ingestion is running{startedLabel ? ` (${startedLabel})` : ''}. It reads the bucket, updates the database and builds a candidate
                  index. You will be told when it finishes; you can close this panel.
                </p>
              ) : (
                <>
                  <div className="admin-bug-actions">
                    <button type="button" className="btn-pill btn-pill--primary" disabled={Boolean(busy) || Boolean(candidate)}
                      onClick={() => act('run', () => runIngestion('apply'), () => 'Ingestion started')}>
                      Ingest all
                    </button>
                    <button type="button" className="btn-pill" disabled={Boolean(busy)}
                      onClick={() => act('run', () => runIngestion('check'), () => 'Preview started')}>
                      Preview changes only
                    </button>
                  </div>
                  <p className="ingest-hint">
                    {candidate
                      ? 'A finished ingestion is waiting below. Make it live (or roll back) before ingesting again.'
                      : 'Ingests every new or changed Markdown file in the bucket. Files added directly in the bucket count too.'}
                  </p>
                </>
              )}
            </section>

            {candidate && (
              <section className="ingest-block ingest-candidate" aria-label="Result waiting to go live">
                <h3 className="context-label">3. Ready to make live</h3>
                <p>{describeRun(candidate)}</p>
                <p className="ingest-hint">
                  The new index has {candidate.candidate_points ?? '?'} points. Until you make it live, searches use the current index. Text of
                  chunks that were edited is already updated in the database.
                </p>
                {candidate.summary?.first_run && (
                  <p className="ingest-hint">This was the first ingestion from here, so every existing file counted as new; unchanged content was not re-embedded.</p>
                )}
                <div className="admin-bug-actions">
                  <button type="button" className="btn-pill btn-pill--primary" disabled={Boolean(busy)}
                    onClick={() => act('promote', () => promoteIngestion(candidate.id), () => 'The new index is live')}>
                    Make live
                  </button>
                  <button type="button" className="btn-pill" onClick={() => setShowReport(showReport === candidate.id ? null : candidate.id)}>
                    {showReport === candidate.id ? 'Hide report' : 'Show report'}
                  </button>
                </div>
                {showReport === candidate.id && <Report runId={candidate.id} />}
              </section>
            )}

            <section className="ingest-block" aria-label="Live index">
              <h3 className="context-label">Live index</h3>
              <p>
                {live?.source === 'candidate'
                  ? `Ingested run ${live.run_id} (${live.points ?? '?'} points)`
                  : `The index built into the deployed version (${live?.points ?? '?'} points)`}
              </p>
              {live?.source === 'candidate' && (
                <div className="admin-bug-actions">
                  <button type="button" className="btn-pill" disabled={Boolean(busy)}
                    onClick={() => act('rollback', rollbackIngestion, (r) => `Rolled back to ${r.now === 'image' ? 'the built-in index' : `run ${r.now}`}`)}>
                    Roll back the last "Make live"
                  </button>
                </div>
              )}
            </section>

            <section className="ingest-block" aria-label="Recent runs">
              <h3 className="context-label">Recent runs</h3>
              {status.runs.length === 0 ? (
                <p className="context-empty"><Icon name="inbox" /> Nothing has been ingested from here yet.</p>
              ) : (
                <ul className="admin-bugs">
                  {status.runs.map((run) => (
                    <li key={run.id} className="admin-bug">
                      <div className="admin-bug-head">
                        <span className="admin-bug-who">#{run.id} {run.mode === 'check' ? 'Preview' : 'Ingestion'}</span>
                        <span className="admin-bug-when">{formatWhen(run.finished_at || run.started_at)}</span>
                        <RunPill run={run} />
                      </div>
                      <p className="admin-bug-text">{run.status === 'running' ? 'In progress...' : describeRun(run)}</p>
                      {run.status !== 'running' && (
                        <button type="button" className="pitch-link-btn" onClick={() => setShowReport(showReport === `r${run.id}` ? null : `r${run.id}`)}>
                          {showReport === `r${run.id}` ? 'Hide report' : 'Show report'}
                        </button>
                      )}
                      {showReport === `r${run.id}` && <Report runId={run.id} />}
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </>
        )}
      </aside>
    </>
  );
}

export default AdminIngestionPanel;
