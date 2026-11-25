/**
 * src/components/TopBar.jsx
 * Top navigation bar: sidebar toggle and the (renamable) active session title.
 */

import { useState } from 'react';
import { Icon } from './Icon.jsx';
import { Avatar } from './Avatar.jsx';

function MenuIcon() {
  return (
    <svg viewBox="0 0 20 20" width="16" height="16" fill="currentColor" aria-hidden="true">
      <path fillRule="evenodd" d="M3 5a1 1 0 011-1h12a1 1 0 110 2H4a1 1 0 01-1-1zm0 5a1 1 0 011-1h12a1 1 0 110 2H4a1 1 0 01-1-1zm0 5a1 1 0 011-1h12a1 1 0 110 2H4a1 1 0 01-1-1z" clipRule="evenodd" />
    </svg>
  );
}

export function TopBar({
  activeSession,
  onToggleSidebar,
  onRenameSession,
  user = null,
  driveConnected = false,
  profileOpen = false,
  onOpenProfile,
  contextOpen = false,
  onToggleContext,
  alertCount = 0,
  profileAlertCount = 0,
  page = null,
}) {
  const [editing, setEditing] = useState(false);
  const [titleInput, setTitleInput] = useState('');

  const startEdit = () => {
    setTitleInput(activeSession?.title || '');
    setEditing(true);
  };

  const saveEdit = () => {
    const t = titleInput.trim();
    setEditing(false);
    if (t && t !== activeSession?.title) {
      onRenameSession(activeSession.id, t);
    }
  };

  const cancelEdit = () => setEditing(false);

  return (
    <header className="top-bar">
      <div className="top-bar-left">
        <button
          className="btn-toggle-sidebar"
          onClick={onToggleSidebar}
          title="Toggle Sidebar"
          id="toggle-sidebar-btn"
          aria-label="Toggle sidebar"
        >
          <MenuIcon />
        </button>

        {page ? (
          <div className="top-bar-page">
            <span className="top-bar-page-icon" aria-hidden="true"><Icon name={page.icon} size={20} /></span>
            <span className="top-bar-page-text">
              <h1 className="top-bar-page-title">{page.title}</h1>
              <span className="top-bar-page-sub">{page.subtitle}</span>
            </span>
          </div>
        ) : editing ? (
          <div className="top-bar-edit-wrap" onClick={(e) => e.stopPropagation()}>
            <input
              type="text"
              className="top-bar-edit-input"
              value={titleInput}
              onChange={(e) => setTitleInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') saveEdit();
                if (e.key === 'Escape') cancelEdit();
              }}
              autoFocus
              onFocus={(e) => e.target.select()}
            />
            <button className="btn-edit-action" title="Save" onClick={saveEdit}><Icon name="check" /> </button>
            <button className="btn-edit-action cancel" title="Cancel" onClick={cancelEdit}><Icon name="close" /> </button>
          </div>
        ) : (
          <div
            className="top-bar-title-wrap"
            onClick={startEdit}
            title="Click to rename"
            role="button"
            tabIndex={0}
            onKeyDown={(e) => e.key === 'Enter' && startEdit()}
          >
            <div className="top-bar-title">{activeSession?.title || 'New Conversation'}</div>
            <span className="top-bar-edit-hint"><Icon name="edit" /> </span>
          </div>
        )}
      </div>

      <div className="top-bar-right">
        {onOpenProfile && (
          <button
            type="button"
            className="profile-btn"
            onClick={onOpenProfile}
            aria-label={profileAlertCount > 0 ? `Open profile (${profileAlertCount} waiting for you)` : 'Open profile'}
            aria-haspopup="dialog"
            aria-expanded={profileOpen}
            id="profile-btn"
          >
            <Avatar user={user} />
            <span className="profile-btn-name">{user?.displayName || user?.email || 'Profile'}</span>
            {driveConnected && <span className="drive-dot" title="Google Drive connected" aria-hidden="true" />}
            {profileAlertCount > 0 && <span className="alert-dot" aria-hidden="true" />}
          </button>
        )}
      </div>
    </header>
  );
}

export default TopBar;
