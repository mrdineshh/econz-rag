/**
 * src/components/ProfilePanel.jsx
 * The profile page, opened from the avatar at the top right: who is signed in, the Google Drive
 * connection, how the assistant is grounded, and sign-out. Everything that used to sit in the
 * sidebar footer lives here, so the sidebar stays about conversations.
 */

import { useEffect, useRef } from 'react';
import { Icon } from './Icon.jsx';
import { DriveLogo } from './BrandLogos.jsx';
import { Avatar } from './Avatar.jsx';
import { ingestionBadge } from '../lib/ingestion.js';
import { statusChip } from '../lib/myRequests.js';

/** "Admin" or "User": decided by the server (never by the browser), shown beside the name. */
function RoleTag({ isAdmin }) {
  return (
    <span className={`role-tag role-tag--${isAdmin ? 'admin' : 'user'}`} title={isAdmin ? 'You can manage requests and knowledge ingestion' : 'Standard access'}>
      <Icon name={isAdmin ? 'shield' : 'user'} size={12} /> {isAdmin ? 'Admin' : 'User'}
    </span>
  );
}

/** A row that opens one of the administrator's tools: icon, title, an optional pill saying what is waiting, an arrow. */
function AdminRow({ icon, title, pill, onClick }) {
  return (
    <li>
      <button type="button" className="context-row" onClick={onClick}>
        <span className="context-row-lead"><Icon name={icon} /><span className="context-row-title">{title}</span></span>
        <span className="context-row-trail">
          {pill && <span className="pill pill--off" aria-label={pill.label}>{pill.text}</span>}
          <Icon name="chevronright" className="context-row-icon" />
        </span>
      </button>
    </li>
  );
}


export function ProfilePanel({
  open,
  user,
  driveStatus,
  conversationCount = 0,
  onClose,
  onConnectDrive,
  onDisconnectDrive,
  onLogout,
  isAdmin = false,
  openRequests = 0,
  ingestion = null,
  openBugs = 0,
  myRequests = [],
  seenRequests = [],
  onOpenRequests,
  onOpenIngestion,
  onOpenBugs,
}) {
  const closeRef = useRef(null);

  // Escape closes the panel; focus moves into it when it opens.
  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => { if (e.key === 'Escape') onClose?.(); };
    window.addEventListener('keydown', onKey);
    closeRef.current?.focus();
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const name = user?.displayName || user?.email || 'Enterprise user';
  const driveEmail = driveStatus?.google_account_email || (driveStatus?.connected ? user?.email : '');
  const connected = Boolean(driveStatus?.connected);

  return (
    <>
      <div className="profile-backdrop" onClick={onClose} aria-hidden="true" />
      <aside className="profile-panel" role="dialog" aria-modal="true" aria-label="Profile">
        <div className="profile-head">
          <span className="profile-title">Profile</span>
          <button ref={closeRef} type="button" className="icon-btn" onClick={onClose} aria-label="Close profile">
            <Icon name="close" />
          </button>
        </div>

        <div className="profile-identity">
          <Avatar user={user} large />
          <div className="profile-name">{name}</div>
          {user?.email && <div className="profile-email">{user.email}</div>}
          <RoleTag isAdmin={isAdmin} />
        </div>

        {isAdmin && (
          <section className="profile-section" aria-label="Administrator">
            <div className="profile-section-head">
              <span className="profile-section-title"><Icon name="shield" /> Administrator</span>
            </div>
            <ul className="context-list">
              <AdminRow icon="bulb" title="Use case requests" onClick={onOpenRequests}
                pill={openRequests > 0 ? { text: `${openRequests} waiting`, label: `${openRequests} waiting` } : null} />
              <AdminRow icon="file" title="Knowledge ingestion" onClick={onOpenIngestion} pill={ingestionBadge(ingestion)} />
              <AdminRow icon="bug" title="Bug reports" onClick={onOpenBugs}
                pill={openBugs > 0 ? { text: `${openBugs} open`, label: `${openBugs} open` } : null} />
            </ul>
          </section>
        )}

        {myRequests.length > 0 && (
          <section className="profile-section" aria-label="Your requests">
            <div className="profile-section-head">
              <span className="profile-section-title"><Icon name="bulb" /> Your requests</span>
            </div>
            <ul className="my-requests">
              {myRequests.slice(0, 6).map((r) => {
                const chip = statusChip(r);
                const isNew = r.status === 'handled' && !seenRequests.includes(r.id);
                return (
                  <li key={r.id} className="my-request">
                    <div className="my-request-top">
                      <span className="my-request-text" title={r.request}>{r.request}</span>
                      <span className={`pill pill--${chip.tone}`}>{chip.text}</span>
                    </div>
                    {r.note && <p className="my-request-note">{r.note}</p>}
                    {isNew && <span className="my-request-new">New</span>}
                  </li>
                );
              })}
            </ul>
          </section>
        )}

        <section className="profile-section" aria-label="Google Drive">          <div className="profile-section-head">
            <span className="profile-section-title"><DriveLogo /> Google Drive</span>
            <span className={`pill ${connected ? 'pill--on' : 'pill--off'}`}>{connected ? 'Connected' : 'Not connected'}</span>
          </div>
          {connected ? (
            <>
              <div className="profile-field">
                <span className="profile-field-label">Saving to</span>
                <span className="profile-field-value" title={driveEmail}>{driveEmail}</span>
              </div>
              <p className="profile-note">Presentations, documents and one-pagers are saved to your Drive automatically.</p>
              <button type="button" className="btn-pill btn-pill--danger btn-pill--block" onClick={onDisconnectDrive}>
                Disconnect Google Drive
              </button>
            </>
          ) : (
            <>
              <p className="profile-note">Connect Google Drive to save every deck and document you generate to your own folder.</p>
              <button type="button" className="btn-pill btn-pill--primary btn-pill--block" onClick={onConnectDrive}>
                Connect Google Drive
              </button>
            </>
          )}
        </section>

        <section className="profile-section" aria-label="Workspace">
          <div className="profile-section-head">
            <span className="profile-section-title"><Icon name="layers" /> Workspace</span>
          </div>
          <div className="profile-field">
            <span className="profile-field-label">Conversations</span>
            <span className="profile-field-value">{conversationCount}</span>
          </div>
        </section>

        <section className="profile-section" aria-label="About this assistant">
          <div className="profile-section-head">
            <span className="profile-section-title"><Icon name="shield" /> About this assistant</span>
          </div>
          <ul className="profile-list">
            <li><Icon name="lock" /> Answers are grounded in the Econz knowledge base and case studies.</li>
            <li><Icon name="sparkle" /> Presentations, documents and emails are generated from that same evidence.</li>
            <li><Icon name="user" /> You sign in with your Google account; only you can see your conversations.</li>
          </ul>
        </section>

        <div className="profile-spacer" />

        <button type="button" className="btn-pill btn-pill--block" onClick={onLogout}>
          <Icon name="logout" /> Sign out
        </button>
      </aside>
    </>
  );
}

export default ProfilePanel;
