/**
 * src/lib/teamApi.js
 * The calls behind the users page, system health and notifications. Kept apart from api.js so those screens can be tested without it.
 * Every route re-checks who is calling on the server: the browser only displays what it is given.
 */

import { FirebaseAuth } from './firebaseAuth.js';
import { HttpError, describeError } from './errors.js';

const BASE = typeof window !== 'undefined' && window.location.protocol.startsWith('http') ? window.location.origin : 'http://127.0.0.1:8000';

async function call(path, { method = 'GET', body, fallback = 'That could not be done.' } = {}) {
  const token = await FirebaseAuth.getIdToken();
  const res = await fetch(`${BASE}${path}`, {
    method,
    headers: { ...(body ? { 'Content-Type': 'application/json' } : {}), ...(token ? { Authorization: `Bearer ${token}` } : {}) },
    ...(body ? { body: JSON.stringify(body) } : {}),
  });
  if (res.ok) return res.json();
  const err = await res.json().catch(() => ({}));
  throw new HttpError(res.status, describeError(err.detail, `${fallback} (${res.status})`));
}

// ── Users (administrator) ──
export const fetchUsers = () => call('/api/admin/users', { fallback: 'Could not load the users.' });
export const addUser = (email, role) => call('/api/admin/users', { method: 'POST', body: { email, role }, fallback: 'Could not add that person.' });
export const setUserRole = (email, role) => call('/api/admin/users/role', { method: 'POST', body: { email, role }, fallback: 'Could not change the role.' });
export const deleteUser = (email) => call('/api/admin/users/delete', { method: 'POST', body: { email }, fallback: 'Could not delete that user.' });
export const restoreUser = (email) => call('/api/admin/users/restore', { method: 'POST', body: { email }, fallback: 'Could not restore that user.' });

// ── Notifications (everyone, their own only) ──
export const fetchNotifications = (all = false) => call(`/api/notifications?all=${all ? 'true' : 'false'}`, { fallback: 'Could not load notifications.' });
export const markNotificationsRead = (id = null) => call('/api/notifications/read', { method: 'POST', body: { id }, fallback: 'Could not mark that as read.' });
export const clearNotifications = (id = null) => call('/api/notifications/clear', { method: 'POST', body: { id }, fallback: 'Could not clear that.' });
export const deleteNotifications = (id = null) => call(`/api/notifications${id ? `?id=${encodeURIComponent(id)}` : ''}`, { method: 'DELETE', fallback: 'Could not delete that.' });

// ── System health (administrator) ──
export const fetchHealth = () => call('/api/admin/health', { fallback: 'Could not load system health.' });
export const runHealthChecks = () => call('/api/admin/health/run', { method: 'POST', fallback: 'The checks could not be run.' });
export const setIssueStatus = (id, status) => call('/api/admin/health/issue', { method: 'POST', body: { id, status }, fallback: 'Could not update the issue.' });
export const explainIssue = (id) => call('/api/admin/health/explain', { method: 'POST', body: { id }, fallback: 'No explanation could be written.' });
export const reviewQuestion = (id) => call('/api/admin/health/question', { method: 'POST', body: { id }, fallback: 'Could not update that question.' });
