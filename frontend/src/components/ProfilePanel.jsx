/**
 * src/components/ProfilePanel.jsx
 * The profile page, opened from the avatar at the top right: who is signed in, the Google Drive
 * connection, how the assistant is grounded, and sign-out. Everything that used to sit in the
 * sidebar footer lives here, so the sidebar stays about conversations.
 */

import { useEffect, useRef } from 'react';
import { Icon } from './Icon.jsx';
import { Avatar } from './Avatar.jsx';

function DriveLogo() {
  return (
    <svg width="18" height="18" viewBox="0 0 87.3 78" fill="none" aria-hidden="true">
      <path d="m6.6 66.85 3.85 6.65c.8 1.4 1.95 2.5 3.3 3.3l13.75-23.8H0c0 1.55.4 3.1 1.2 4.5z" fill="#0066DA" />
      <path d="m43.65 25-13.75-23.8c-1.35.8-2.5 1.9-3.3 3.3l-25.4 44h27.5z" fill="#00AC47" />
      <path d="m73.55 76.8c1.35-.8 2.5-1.9 3.3-3.3l1.6-2.75 7.65-13.25c.8-1.4 1.2-2.95 1.2-4.5H59.8l6.05 10.5z" fill="#EA4335" />
      <path d="M43.65 25 57.4 1.2C56.05.4 54.5 0 52.95 0H34.35c-1.55 0-3.1.4-4.45 1.2z" fill="#00832D" />
      <path d="m59.8 53H27.5L13.75 76.8c1.35.8 2.9 1.2 4.45 1.2h50.9c1.55 0 3.1-.4 4.45-1.2z" fill="#2684FC" />
      <path d="m73.4 26.5-12.7-22c-.8-1.4-1.95-2.5-3.3-3.3L43.65 25l16.15 28h27.5c0-1.55-.4-3.1-1.2-4.5z" fill="#FFBA00" />
    </svg>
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
        </div>

        <section className="profile-section" aria-label="Google Drive">
          <div className="profile-section-head">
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
