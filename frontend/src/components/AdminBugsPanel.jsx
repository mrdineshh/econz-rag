/**
 * src/components/AdminBugsPanel.jsx
 * The administrator's view of reported bugs: what the user wrote, what they were doing, their
 * screenshots, and a button to mark each one resolved. Opened from the Context panel (administrators only);
 * the server refuses every request from anyone else.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { Icon } from './Icon.jsx';
import { fetchAdminBugs, fetchBugImageUrl, setBugStatus } from '../lib/api.js';
import { formatWhen } from '../lib/bugReport.js';

const TABS = [
  { key: 'open', label: 'Open' },
  { key: 'resolved', label: 'Resolved' },
  { key: 'all', label: 'All' },
];

const CONTEXT_LABELS = {
  last_query: 'Last question', badge: 'Answer type', session_id: 'Conversation', page: 'Page', user_agent: 'Browser',
};

/** A screenshot, fetched with the admin's sign-in and shown from memory. Click to open it full size. */
function Screenshot({ bugId, image }) {
  const [url, setUrl] = useState('');
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let alive = true;
    let made = '';
    fetchBugImageUrl(bugId, image.id)
      .then((u) => { made = u; if (alive) setUrl(u); else URL.revokeObjectURL(u); })
      .catch(() => { if (alive) setFailed(true); });
    return () => { alive = false; if (made) URL.revokeObjectURL(made); };
  }, [bugId, image.id]);

  if (failed) return <span className="admin-shot admin-shot--failed">Could not load {image.filename}</span>;
  if (!url) return <span className="admin-shot admin-shot--loading">Loading…</span>;
  return (
    <a className="admin-shot" href={url} target="_blank" rel="noopener noreferrer" title={`${image.filename}: open full size`}>
      <img src={url} alt={image.filename} />
    </a>
  );
}

function BugCard({ bug, onChanged, showToast }) {
  const [note, setNote] = useState(bug.admin_note || '');
  const [busy, setBusy] = useState(false);
  const resolved = bug.status === 'resolved';
  const details = Object.entries(CONTEXT_LABELS).filter(([key]) => bug.context?.[key]);

  const change = async () => {
    setBusy(true);
    try {
      await setBugStatus(bug.id, resolved ? 'open' : 'resolved', note.trim());
      showToast?.(resolved ? `Bug #${bug.id} reopened` : `Bug #${bug.id} marked resolved`);
      onChanged();
    } catch (err) {
      showToast?.(err.message || 'Could not update the report.', 5000);
    } finally {
      setBusy(false);
    }
  };

  return (
    <li className={`admin-bug${resolved ? ' admin-bug--resolved' : ''}`}>
      <div className="admin-bug-head">
        <span className="admin-bug-id">#{bug.id}</span>
        <span className="admin-bug-who" title={bug.user_email}>{bug.user_email || 'Unknown user'}</span>
        <span className="admin-bug-when">{formatWhen(bug.created_at)}</span>
        <span className={`pill ${resolved ? 'pill--on' : 'pill--off'}`}>{resolved ? 'Resolved' : 'Open'}</span>
      </div>

      <p className="admin-bug-text">{bug.description}</p>

      {bug.images.length > 0 && (
        <div className="admin-shots" aria-label="Screenshots">
          {bug.images.map((img) => <Screenshot key={img.id} bugId={bug.id} image={img} />)}
        </div>
      )}

      {details.length > 0 && (
        <details className="admin-bug-details">
          <summary>What they were doing</summary>
          <dl>
            {details.map(([key, label]) => (
              <div key={key}><dt>{label}</dt><dd>{bug.context[key]}</dd></div>
            ))}
          </dl>
        </details>
      )}

      {resolved && bug.resolved_by && (
        <p className="admin-bug-resolved">Resolved by {bug.resolved_by}{bug.resolved_at ? `, ${formatWhen(bug.resolved_at)}` : ''}</p>
      )}

      <div className="admin-bug-actions">
        <input
          type="text" className="admin-note" value={note} maxLength={1000}
          placeholder={resolved ? 'Note (optional)' : 'Note on the fix (optional)'}
          onChange={(e) => setNote(e.target.value)}
          aria-label={`Note for bug ${bug.id}`}
        />
        <button type="button" className={`btn-pill${resolved ? '' : ' btn-pill--primary'}`} onClick={change} disabled={busy}>
          {resolved ? 'Reopen' : 'Mark resolved'}
        </button>
      </div>
    </li>
  );
}

export function AdminBugsPanel({ open, onClose, onCountsChange, showToast }) {
  const [tab, setTab] = useState('open');
  const [data, setData] = useState({ reports: [], counts: { open: 0, resolved: 0 } });
  const [state, setState] = useState('loading');     // loading | ready | error
  const [message, setMessage] = useState('');
  const closeRef = useRef(null);

  const load = useCallback(async (which) => {
    setState('loading');
    try {
      const result = await fetchAdminBugs(which);
      setData(result);
      setState('ready');
      onCountsChange?.(result.counts);
    } catch (err) {
      setMessage(err.message || 'Could not load the bug reports.');
      setState('error');
    }
  }, [onCountsChange]);

  useEffect(() => { if (open) load(tab); }, [open, tab, load]);

  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => { if (e.key === 'Escape') onClose?.(); };
    window.addEventListener('keydown', onKey);
    closeRef.current?.focus();
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <>
      <div className="profile-backdrop" onClick={onClose} aria-hidden="true" />
      <aside className="profile-panel admin-panel" role="dialog" aria-modal="true" aria-label="Bug reports">
        <div className="profile-head">
          <span className="profile-title"><Icon name="bug" /> Bug reports</span>
          <span className="admin-head-actions">
            <button type="button" className="icon-btn" onClick={() => load(tab)} aria-label="Refresh"><Icon name="refresh" /></button>
            <button ref={closeRef} type="button" className="icon-btn" onClick={onClose} aria-label="Close bug reports"><Icon name="close" /></button>
          </span>
        </div>

        <div className="admin-tabs" role="tablist">
          {TABS.map(({ key, label }) => {
            const count = key === 'all' ? data.counts.open + data.counts.resolved : data.counts[key];
            return (
              <button
                key={key} type="button" role="tab" aria-selected={tab === key}
                className={`admin-tab${tab === key ? ' is-active' : ''}`} onClick={() => setTab(key)}
              >
                {label} <span className="admin-tab-count">{count}</span>
              </button>
            );
          })}
        </div>

        {state === 'error' ? (
          <p className="bug-error" role="alert">{message} <button type="button" className="pitch-link-btn" onClick={() => load(tab)}>Retry</button></p>
        ) : state === 'loading' && data.reports.length === 0 ? (
          <p className="context-empty" role="status">Loading…</p>
        ) : data.reports.length === 0 ? (
          <p className="context-empty"><Icon name="inbox" /> {tab === 'open' ? 'No open bug reports.' : 'Nothing here yet.'}</p>
        ) : (
          <ul className="admin-bugs">
            {data.reports.map((bug) => (
              <BugCard key={bug.id} bug={bug} onChanged={() => load(tab)} showToast={showToast} />
            ))}
          </ul>
        )}
      </aside>
    </>
  );
}

export default AdminBugsPanel;
