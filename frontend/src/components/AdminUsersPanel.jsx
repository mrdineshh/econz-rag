/**
 * src/components/AdminUsersPanel.jsx
 * Everyone who can use the app. Each person has one role: admin or user. An admin can change it, delete a person (they can no longer sign
 * in; their data is kept) and restore them. The server refuses any change that would leave no admin.
 */

import { useCallback, useEffect, useState } from 'react';
import { Avatar } from './Avatar.jsx';
import { Icon } from './Icon.jsx';
import { PageEmpty, PageToolbar } from './AdminPageParts.jsx';
import { addUser, deleteUser, fetchUsers, restoreUser, setUserRole } from '../lib/teamApi.js';
import { timeAgo } from '../lib/notifications.js';

export function filterUsers(users, tab, search) {
  const wanted = search.trim().toLowerCase();
  return (users || []).filter((u) => {
    if (tab === 'admins' && !(u.role === 'admin' && u.status === 'active')) return false;
    if (tab === 'users' && !(u.role === 'user' && u.status === 'active')) return false;
    if (tab === 'deleted' && u.status !== 'deleted') return false;
    return !wanted || `${u.name} ${u.email}`.toLowerCase().includes(wanted);
  });
}

export function countUsers(users) {
  const list = users || [];
  return {
    all: list.length,
    admins: list.filter((u) => u.role === 'admin' && u.status === 'active').length,
    users: list.filter((u) => u.role === 'user' && u.status === 'active').length,
    deleted: list.filter((u) => u.status === 'deleted').length,
  };
}

export function UserRow({ user, busy, onRole, onDelete, onRestore }) {
  const [confirming, setConfirming] = useState('');
  const deleted = user.status === 'deleted';
  const admin = user.role === 'admin';
  return (
    <li className={`user-row${deleted ? ' is-deleted' : ''}`}>
      <Avatar user={{ displayName: user.name, email: user.email }} />
      <div className="user-main">
        <span className="user-name">{user.name || user.email.split('@')[0]}{user.is_you ? <span className="muted"> (you)</span> : null}</span>
        <span className="user-email">{user.email}</span>
        <span className="user-meta">{user.last_seen ? `Last active ${timeAgo(user.last_seen)}` : 'Has not signed in yet'}</span>
      </div>
      <span className={`chip ${deleted ? 'chip--bad' : admin ? 'chip--info' : 'chip--muted'}`}>{deleted ? 'Deleted' : admin ? 'Admin' : 'User'}</span>
      <div className="user-actions">
        {confirming ? (
          <>
            <span className="user-confirm">
              {confirming === 'delete' ? 'Delete this user? They can no longer sign in. Their data is kept.' : 'Remove your own admin access?'}
            </span>
            <button
              type="button" className="btn-pill btn-pill--small btn-pill--accent" disabled={busy}
              onClick={() => { setConfirming(''); if (confirming === 'delete') onDelete(user); else onRole(user, 'user'); }}
            >Yes</button>
            <button type="button" className="btn-pill btn-pill--small" onClick={() => setConfirming('')}>No</button>
          </>
        ) : deleted ? (
          <button type="button" className="btn-pill btn-pill--small" disabled={busy} onClick={() => onRestore(user)}><Icon name="refresh" /> Restore</button>
        ) : (
          <>
            <button
              type="button" className="btn-pill btn-pill--small" disabled={busy}
              onClick={() => (admin && user.is_you ? setConfirming('self') : onRole(user, admin ? 'user' : 'admin'))}
            >{admin ? 'Make user' : 'Make admin'}</button>
            {!user.is_you && (
              <button type="button" className="btn-pill btn-pill--small btn-pill--danger" disabled={busy} onClick={() => setConfirming('delete')} aria-label={`Delete ${user.email}`}>
                <Icon name="trash" /> Delete
              </button>
            )}
          </>
        )}
      </div>
    </li>
  );
}

export function AdminUsersPanel({ open, showToast, initial = null }) {
  const [data, setData] = useState(initial || { users: [] });
  const [state, setState] = useState(initial ? 'ready' : 'loading');
  const [message, setMessage] = useState('');
  const [tab, setTab] = useState('all');
  const [search, setSearch] = useState('');
  const [busy, setBusy] = useState(false);
  const [email, setEmail] = useState('');
  const [role, setRole] = useState('user');

  const load = useCallback(async () => {
    try {
      setData(await fetchUsers());
      setState('ready');
    } catch (err) {
      setMessage(err.message);
      setState('error');
    }
  }, []);
  useEffect(() => { if (open) load(); }, [open, load]);

  if (!open) return null;

  const act = async (change, done) => {
    setBusy(true);
    try {
      await change();
      showToast?.(done);
      await load();
    } catch (err) {
      showToast?.(err.message);
    } finally {
      setBusy(false);
    }
  };

  const submit = (e) => {
    e.preventDefault();
    if (!email.trim()) return;
    act(() => addUser(email.trim(), role), `${email.trim()} added as ${role}`).then(() => setEmail(''));
  };

  const counts = countUsers(data.users);
  const shown = filterUsers(data.users, tab, search);
  return (
    <section className="admin-page" aria-label="Users">
      <div className="admin-page-inner">
        <PageToolbar
          tabs={[{ key: 'all', label: 'All', count: counts.all }, { key: 'admins', label: 'Admins', count: counts.admins },
            { key: 'users', label: 'Users', count: counts.users }, { key: 'deleted', label: 'Deleted', count: counts.deleted }]}
          tab={tab} onTab={setTab} search={search} onSearch={setSearch} searchLabel="Search by name or email..." onRefresh={load}
        />

        <form className="card-v2 user-add" onSubmit={submit}>
          <label className="field user-add-email">
            Give access to
            <input type="email" className="input" value={email} onChange={(e) => setEmail(e.target.value)} placeholder="name@econz.net" required />
          </label>
          <label className="field">
            Role
            <select className="input" value={role} onChange={(e) => setRole(e.target.value)}>
              <option value="user">User</option>
              <option value="admin">Admin</option>
            </select>
          </label>
          <button type="submit" className="btn-pill btn-pill--accent" disabled={busy}><Icon name="plus" /> Add</button>
          <p className="muted user-add-note">
            {data.allowed_domains?.length ? `Only ${data.allowed_domains.map((d) => `@${d}`).join(' and ')} accounts can sign in.` : 'Any Google account can currently sign in.'}
            {' '}At least one admin must always remain.
          </p>
        </form>

        {state === 'error' ? (
          <p className="bug-error" role="alert">{message} <button type="button" className="pitch-link-btn" onClick={load}>Retry</button></p>
        ) : state === 'loading' ? (
          <p className="context-empty" role="status">Loading...</p>
        ) : shown.length === 0 ? (
          <PageEmpty kind="inbox" title="No one here" text={search ? 'Try a different name or email.' : 'People appear here once they have signed in.'} />
        ) : (
          <ul className="card-v2 user-list">
            {shown.map((u) => (
              <UserRow
                key={u.email} user={u} busy={busy}
                onRole={(who, next) => act(() => setUserRole(who.email, next), `${who.email} is now ${next === 'admin' ? 'an admin' : 'a user'}`)}
                onDelete={(who) => act(() => deleteUser(who.email), `${who.email} deleted`)}
                onRestore={(who) => act(() => restoreUser(who.email), `${who.email} restored`)}
              />
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}

export default AdminUsersPanel;
