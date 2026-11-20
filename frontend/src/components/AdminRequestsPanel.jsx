/**
 * src/components/AdminRequestsPanel.jsx
 * The administrator's inbox of use cases people asked for that the library does not have: who is waiting,
 * what for, whether they were declined or given ideas, an email link to answer them, and a way to mark
 * each one handled. Opened from the Context panel (administrators only); the server refuses everyone else.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { Icon } from './Icon.jsx';
import { fetchAdminRequests, setRequestStatus } from '../lib/api.js';
import { formatWhen } from '../lib/bugReport.js';
import { demandNote, keptUntil, requestMailto, whoIsWaiting } from '../lib/requests.js';

const TABS = [
  { key: 'open', label: 'Waiting' },
  { key: 'handled', label: 'Handled' },
  { key: 'all', label: 'All' },
];

const OUTCOME = {
  declined: 'Told to contact the administrator',
  ideas: 'Given ideas from existing capabilities',
  no_match: 'Nothing in the library matched',
  needs_goal: 'Asked what they want to achieve',
  feedback: 'Rated an answer not useful: the library does not hold what they expected',
  proposed: 'Sent their material to the team as a proposed new case',
};

function RequestCard({ item, onChanged, showToast }) {
  const [note, setNote] = useState(item.admin_note || '');
  const [busy, setBusy] = useState(false);
  const handled = item.status === 'handled';
  const mailto = requestMailto(item);
  const demand = demandNote(item);

  const copyMaterial = async () => {
    try {
      await navigator.clipboard.writeText(item.material_text || '');
      showToast?.('Copied');
    } catch {
      showToast?.('Could not copy. Select the text and copy it.', 5000);
    }
  };

  const change = async () => {
    setBusy(true);
    try {
      await setRequestStatus(item.id, handled ? 'open' : 'handled', note.trim());
      showToast?.(handled ? 'Request reopened' : 'Request marked handled');
      onChanged();
    } catch (err) {
      showToast?.(err.message || 'Could not update the request.', 5000);
    } finally {
      setBusy(false);
    }
  };

  return (
    <li className={`admin-bug${handled ? ' admin-bug--resolved' : ''}`}>
      <div className="admin-bug-head">
        <span className="admin-bug-who" title={item.user_email}>{whoIsWaiting(item)}</span>
        <span className="admin-bug-when">{formatWhen(item.last_asked_at || item.created_at)}</span>
        <span className={`pill ${handled ? 'pill--on' : 'pill--off'}`}>{handled ? 'Handled' : 'Waiting'}</span>
      </div>

      <p className="admin-req-label">{handled ? 'Asked for a use case on:' : 'Is waiting for a use case on:'}</p>
      <p className="admin-bug-text admin-req-text">{item.request}</p>

      {item.material_brief && (
        <div className="admin-req-material">
          <p className="admin-req-label">About the attached material{item.material_names ? ` (${item.material_names})` : ''}:</p>
          <p className="admin-bug-text">{item.material_brief}</p>
        </div>
      )}

      {item.material_text && (
        <details className="admin-req-kept">
          <summary>Read the material they sent · kept until {keptUntil(item.material_expires_at) || 'it is deleted'}, then deleted</summary>
          <pre className="admin-req-pre">{item.material_text}</pre>
          <button type="button" className="btn-pill" onClick={copyMaterial}><Icon name="copy" /> Copy text</button>
        </details>
      )}

      <p className="admin-req-meta">
        {OUTCOME[item.outcome] || OUTCOME.declined}
        {demand && <span className="admin-req-demand"> · {demand}</span>}
      </p>

      {handled && item.handled_by && (
        <p className="admin-bug-resolved">Handled by {item.handled_by}{item.handled_at ? `, ${formatWhen(item.handled_at)}` : ''}</p>
      )}

      <div className="admin-bug-actions">
        {mailto && (
          <a className="btn-pill" href={mailto}><Icon name="mail" /> Email {item.user_name ? item.user_name.split(/\s+/)[0] : 'them'}</a>
        )}
        <input
          type="text" className="admin-note" value={note} maxLength={1000}
          placeholder={handled ? 'Note (optional)' : 'Note, e.g. the use case you wrote (optional)'}
          onChange={(e) => setNote(e.target.value)}
          aria-label={`Note for request ${item.id}`}
        />
        <button type="button" className={`btn-pill${handled ? '' : ' btn-pill--primary'}`} onClick={change} disabled={busy}>
          {handled ? 'Reopen' : 'Mark handled'}
        </button>
      </div>
    </li>
  );
}

export function AdminRequestsPanel({ open, onClose, onCountsChange, showToast }) {
  const [tab, setTab] = useState('open');
  const [data, setData] = useState({ requests: [], counts: { open: 0, handled: 0 } });
  const [state, setState] = useState('loading');     // loading | ready | error
  const [message, setMessage] = useState('');
  const closeRef = useRef(null);

  const load = useCallback(async (which) => {
    setState('loading');
    try {
      const result = await fetchAdminRequests(which);
      setData(result);
      setState('ready');
      onCountsChange?.(result.counts);
    } catch (err) {
      setMessage(err.message || 'Could not load the requests.');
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
      <aside className="profile-panel admin-panel" role="dialog" aria-modal="true" aria-label="Use case requests">
        <div className="profile-head">
          <span className="profile-title"><Icon name="inbox" /> Use case requests</span>
          <span className="admin-head-actions">
            <button type="button" className="icon-btn" onClick={() => load(tab)} aria-label="Refresh"><Icon name="refresh" /></button>
            <button ref={closeRef} type="button" className="icon-btn" onClick={onClose} aria-label="Close use case requests"><Icon name="close" /></button>
          </span>
        </div>

        <p className="profile-note">People who asked for a use case the library does not have, including material they attached (with a short brief of what it is). Material a person chose to send is kept 15 days, then deleted. Write the use case, then mark the request handled.</p>

        <div className="admin-tabs" role="tablist">
          {TABS.map(({ key, label }) => {
            const count = key === 'all' ? data.counts.open + data.counts.handled : data.counts[key === 'open' ? 'open' : 'handled'];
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
        ) : state === 'loading' && data.requests.length === 0 ? (
          <p className="context-empty" role="status">Loading…</p>
        ) : data.requests.length === 0 ? (
          <p className="context-empty"><Icon name="inbox" /> {tab === 'open' ? 'Nobody is waiting for a use case.' : 'Nothing here yet.'}</p>
        ) : (
          <ul className="admin-bugs">
            {data.requests.map((item) => (
              <RequestCard key={item.id} item={item} onChanged={() => load(tab)} showToast={showToast} />
            ))}
          </ul>
        )}
      </aside>
    </>
  );
}

export default AdminRequestsPanel;
