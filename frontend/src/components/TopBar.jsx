/**
 * src/components/TopBar.jsx
 * The bar above the page: the (renamable) conversation title or the open page's name.
 * The sidebar has its own arrow and holds the account; the small arrow here only shows on narrow screens, where the sidebar is hidden.
 */

import { useState } from 'react';
import { Icon } from './Icon.jsx';

export function TopBar({ activeSession, onToggleSidebar, onRenameSession, alert = false, page = null, onBack, actions = null }) {
  const [editing, setEditing] = useState(false);
  const [titleInput, setTitleInput] = useState('');

  const startEdit = () => {
    setTitleInput(activeSession?.title || '');
    setEditing(true);
  };
  const saveEdit = () => {
    const t = titleInput.trim();
    setEditing(false);
    if (t && t !== activeSession?.title) onRenameSession(activeSession.id, t);
  };

  return (
    <header className="top-bar">
      <div className="top-bar-left">
        <button type="button" className="btn-toggle-sidebar icon-btn panel-toggle" onClick={onToggleSidebar} title="Open sidebar" id="toggle-sidebar-btn" aria-label="Toggle sidebar">
          <Icon name="chevronright" />
          {alert && <span className="alert-dot" aria-hidden="true" />}
        </button>

        {page ? (
          <div className="top-bar-page">
            {onBack && (
              <button type="button" className="icon-btn" onClick={onBack} aria-label="Back to chat" title="Back to chat"><Icon name="chevronleft" /></button>
            )}
            <span className="top-bar-page-icon" aria-hidden="true"><Icon name={page.icon} size={18} /></span>
            <span className="top-bar-page-text">
              <h1 className="top-bar-page-title">{page.title}</h1>
              <span className="top-bar-page-sub">{page.subtitle}</span>
            </span>
          </div>
        ) : editing ? (
          <div className="top-bar-edit-wrap" onClick={(e) => e.stopPropagation()}>
            <input
              type="text" className="top-bar-edit-input" value={titleInput} aria-label="Conversation name" autoFocus
              onChange={(e) => setTitleInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') saveEdit();
                if (e.key === 'Escape') setEditing(false);
              }}
              onFocus={(e) => e.target.select()}
            />
            <button type="button" className="btn-icon-sm" title="Save" aria-label="Save name" onClick={saveEdit}><Icon name="check" /></button>
            <button type="button" className="btn-icon-sm" title="Cancel" aria-label="Cancel rename" onClick={() => setEditing(false)}><Icon name="close" /></button>
          </div>
        ) : (
          <div className="top-bar-title-wrap" onClick={startEdit} title="Click to rename" role="button" tabIndex={0} onKeyDown={(e) => e.key === 'Enter' && startEdit()}>
            <div className="top-bar-title">{activeSession?.title || 'New Conversation'}</div>
            <span className="top-bar-edit-hint"><Icon name="edit" /></span>
          </div>
        )}
      </div>
      {actions ? <div className="top-bar-right">{actions}</div> : null}
    </header>
  );
}

export default TopBar;
