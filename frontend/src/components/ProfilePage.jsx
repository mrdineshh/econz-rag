/**
 * src/components/ProfilePage.jsx
 * The person's own page in the main area. "Account": who is signed in, their job role, the theme, Google Drive, sign out.
 * "My requests": every use case request, whether they sent it or the assistant logged it, and whether it has been added; plus what is
 * new in the library, and a short form to ask for a use case.
 */

import { useEffect, useState } from 'react';
import { Icon } from './Icon.jsx';
import { Avatar } from './Avatar.jsx';
import { DriveLogo } from './BrandLogos.jsx';
import { THEME_CHOICES } from '../lib/theme.js';
import { SOURCE_LABELS, statusChip } from '../lib/myRequests.js';
import { formatWhen } from '../lib/bugReport.js';

function RoleForm({ role, onSaveRole }) {
  const [value, setValue] = useState(role);
  const [state, setState] = useState('');                  // '' | saving | saved | error
  useEffect(() => { setValue(role); }, [role]);

  const save = async (e) => {
    e.preventDefault();
    setState('saving');
    try {
      await onSaveRole?.(value.trim());
      setState('saved');
    } catch {
      setState('error');
    }
  };

  return (
    <form className="field-row" onSubmit={save}>
      <label className="field">
        <span>Your role</span>
        <input type="text" className="input" value={value} maxLength={80} placeholder="e.g. Account Executive"
          onChange={(e) => { setValue(e.target.value); setState(''); }} />
      </label>
      <button type="submit" className="btn-pill btn-pill--primary" disabled={state === 'saving' || value.trim() === role}>
        {state === 'saving' ? 'Saving...' : 'Save'}
      </button>
      {state === 'saved' && <span className="field-ok" role="status"><Icon name="check" /> Saved</span>}
      {state === 'error' && <span className="field-error" role="alert">Could not save. Try again.</span>}
    </form>
  );
}

function AccountTab({
  user, isAdmin, role, onSaveRole, theme, onTheme, driveStatus, onConnectDrive, onDisconnectDrive, onLogout, conversationCount,
}) {
  const connected = Boolean(driveStatus?.connected);
  const driveEmail = driveStatus?.google_account_email || (connected ? user?.email : '');
  const name = user?.displayName || user?.email || 'Enterprise user';
  return (
    <div className="profile-grid">
      <section className="card-v2 profile-hero" aria-label="Account">
        <Avatar user={user} large />
        <div className="profile-hero-text">
          <h2>{name}</h2>
          <span>{user?.email}</span>
          <span className={`role-tag role-tag--${isAdmin ? 'admin' : 'user'}`}><Icon name={isAdmin ? 'shield' : 'user'} size={12} /> {isAdmin ? 'Admin' : 'User'}</span>
        </div>
        <dl className="profile-count"><dt>Conversations</dt><dd>{conversationCount}</dd></dl>
      </section>

      <section className="card-v2" aria-label="Preferences">
        <h3 className="card-v2-title">Preferences</h3>
        <RoleForm role={role} onSaveRole={onSaveRole} />
        <div className="field">
          <span>Theme</span>
          <div className="segmented" role="group" aria-label="Theme">
            {THEME_CHOICES.map((t) => (
              <button key={t.value} type="button" className={theme === t.value ? 'is-on' : ''} aria-pressed={theme === t.value} onClick={() => onTheme?.(t.value)}>
                <Icon name={t.icon} /> {t.label}
              </button>
            ))}
          </div>
        </div>
      </section>

      <section className="card-v2" aria-label="Google Drive">
        <div className="card-v2-head">
          <h3 className="card-v2-title"><DriveLogo /> Google Drive</h3>
          <span className={`pill ${connected ? 'pill--on' : 'pill--off'}`}>{connected ? 'Connected' : 'Not connected'}</span>
        </div>
        <p className="muted">
          {connected ? <>Presentations and documents are saved to <strong>{driveEmail}</strong>.</> : 'Connect Google Drive to save every deck and document you create to your own folder.'}
        </p>
        {connected
          ? <button type="button" className="btn-pill btn-pill--danger" onClick={onDisconnectDrive}>Disconnect Google Drive</button>
          : <button type="button" className="btn-pill btn-pill--primary" onClick={onConnectDrive}>Connect Google Drive</button>}
      </section>

      <section className="card-v2 profile-signout" aria-label="Session">
        <p className="muted">You sign in with your Google account. Only you can see your conversations.</p>
        <button type="button" className="btn-pill" onClick={onLogout}><Icon name="logout" /> Sign out</button>
      </section>
    </div>
  );
}

function AskForm({ onSubmitRequest }) {
  const [subject, setSubject] = useState('');
  const [details, setDetails] = useState('');
  const [state, setState] = useState('');                  // '' | sending | sent | error

  const send = async (e) => {
    e.preventDefault();
    setState('sending');
    try {
      await onSubmitRequest?.(subject.trim(), details.trim());
      setSubject('');
      setDetails('');
      setState('sent');
    } catch {
      setState('error');
    }
  };

  return (
    <form className="card-v2 ask-form" onSubmit={send}>
      <h3 className="card-v2-title">Ask for a use case</h3>
      <input type="text" className="input" value={subject} maxLength={200} aria-label="What do you need?" placeholder="What do you need? e.g. Claims triage for an insurer"
        onChange={(e) => { setSubject(e.target.value); setState(''); }} />
      <textarea className="input" rows={3} value={details} maxLength={4000} aria-label="Details" placeholder="Customer, problem, anything the team should know (optional)"
        onChange={(e) => setDetails(e.target.value)} />
      <div className="field-row">
        <button type="submit" className="btn-pill btn-pill--primary" disabled={subject.trim().length < 8 || state === 'sending'}>
          {state === 'sending' ? 'Sending...' : 'Send to the team'}
        </button>
        {state === 'sent' && <span className="field-ok" role="status"><Icon name="check" /> Sent</span>}
        {state === 'error' && <span className="field-error" role="alert">Could not send. Try again.</span>}
      </div>
    </form>
  );
}

function RequestsTab({ myRequests, seenRequests, notices, onSubmitRequest }) {
  const recent = notices?.recent || [];
  return (
    <div className="requests-grid">
      <section className="card-v2" aria-label="Your requests">
        <h3 className="card-v2-title">Your requests</h3>
        {myRequests.length === 0 ? (
          <p className="muted">Nothing yet. When the library does not have what you ask for, it is logged here automatically.</p>
        ) : (
          <ul className="request-list">
            {myRequests.map((r) => {
              const chip = statusChip(r);
              const isNew = r.status === 'handled' && !seenRequests.includes(r.id);
              return (
                <li key={r.id} className="request-row">
                  <div className="request-main">
                    <span className="request-text">{r.request}</span>
                    <span className="request-meta">
                      {SOURCE_LABELS[r.source] || SOURCE_LABELS.automatic}{r.asked_at ? ` · ${formatWhen(r.asked_at)}` : ''}
                    </span>
                    {r.note && <span className="request-note">{r.note}</span>}
                  </div>
                  {isNew && <span className="my-request-new">New</span>}
                  <span className={`pill pill--${chip.tone}`}>{chip.text}</span>
                </li>
              );
            })}
          </ul>
        )}
      </section>
      <div className="requests-side">
        {onSubmitRequest && <AskForm onSubmitRequest={onSubmitRequest} />}
        {recent.length > 0 && (
          <section className="card-v2" aria-label="New in the library">
            <h3 className="card-v2-title">New in the library</h3>
            <ul className="news-list">
              {recent.slice(0, 8).map((n) => (
                <li key={n.id}>
                  <span className="request-meta">{n.industry || 'Library'}</span>
                  <span>{n.title}{n.asked_by_you ? <span className="pill pill--on">You asked for this</span> : null}</span>
                </li>
              ))}
            </ul>
          </section>
        )}
      </div>
    </div>
  );
}

export function ProfilePage({
  open, tab = 'account', onTab, user, isAdmin = false, role = '', onSaveRole, theme = 'light', onTheme,
  driveStatus, onConnectDrive, onDisconnectDrive, onLogout, conversationCount = 0,
  myRequests = [], seenRequests = [], notices = null, onSubmitRequest,
}) {
  if (!open) return null;
  const waiting = myRequests.filter((r) => r.status !== 'handled').length;
  return (
    <section className="admin-page profile-page" aria-label="Profile">
      <div className="admin-page-inner">
        <div className="page-tabs" role="tablist" aria-label="Profile sections">
          <button type="button" role="tab" aria-selected={tab === 'account'} className={tab === 'account' ? 'is-on' : ''} onClick={() => onTab?.('account')}>Account</button>
          <button type="button" role="tab" aria-selected={tab === 'requests'} className={tab === 'requests' ? 'is-on' : ''} onClick={() => onTab?.('requests')}>
            My requests{waiting ? <span className="tab-count">{waiting}</span> : null}
          </button>
        </div>
        {tab === 'requests'
          ? <RequestsTab myRequests={myRequests} seenRequests={seenRequests} notices={notices} onSubmitRequest={onSubmitRequest} />
          : <AccountTab user={user} isAdmin={isAdmin} role={role} onSaveRole={onSaveRole} theme={theme} onTheme={onTheme} driveStatus={driveStatus}
              onConnectDrive={onConnectDrive} onDisconnectDrive={onDisconnectDrive} onLogout={onLogout} conversationCount={conversationCount} />}
      </div>
    </section>
  );
}

export default ProfilePage;
