/**
 * src/components/Sidebar.jsx
 * Left-hand navigation. An arrow folds it into a slim rail and back; inside, the recent conversations fold away under their own
 * heading. The foot holds the one "Report a bug" (a pop-up) and the account button, which opens the account menu above it.
 */

import { useMemo, useState } from 'react';
import { Icon } from './Icon.jsx';
import { BugReport } from './BugReport.jsx';
import { Avatar } from './Avatar.jsx';
import { BrandLogo, BrandMark } from './Brand.jsx';
import { BRAND } from '../lib/brand.js';
import { filterSessions, groupSessions, SEARCH_MIN_SESSIONS } from '../lib/historyGroups.js';

function HistoryItem({
  session, isActive, isEditing, editTitleInput, onSelect, onStartRename, onDelete, onEditChange, onSaveRename, onCancelRename,
}) {
  return (
    <div className={`history-item-wrap ${isActive ? 'active' : ''}`}>
      {isEditing ? (
        <div className="history-edit-wrap" onClick={(e) => e.stopPropagation()}>
          <input
            type="text" className="history-item-edit-input" value={editTitleInput} aria-label="Conversation name" autoFocus
            onChange={(e) => onEditChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') onSaveRename(session.id);
              if (e.key === 'Escape') onCancelRename();
            }}
            onFocus={(e) => e.target.select()}
          />
          <button type="button" className="btn-icon-sm" title="Save" aria-label="Save name" onClick={() => onSaveRename(session.id)}><Icon name="check" /></button>
          <button type="button" className="btn-icon-sm" title="Cancel" aria-label="Cancel rename" onClick={onCancelRename}><Icon name="close" /></button>
        </div>
      ) : (
        <>
          <button type="button" className="history-item" onClick={onSelect} onDoubleClick={(e) => onStartRename(e, session)} title={session.title}>
            <Icon name="chat" />
            <span className="history-item-text">{session.title || 'Untitled Conversation'}</span>
          </button>
          <div className="history-item-actions">
            <button type="button" className="btn-icon-sm" onClick={(e) => { e.stopPropagation(); onStartRename(e, session); }} title="Rename" aria-label="Rename conversation">
              <Icon name="edit" />
            </button>
            <button type="button" className="btn-icon-sm danger" onClick={(e) => onDelete(e, session.id)} title="Delete" aria-label="Delete conversation">
              <Icon name="trash" />
            </button>
          </div>
        </>
      )}
    </div>
  );
}

export function Sidebar({
  isOpen, sessions, activeSessionId, onNewChat, onSelectSession, onDeleteSession, onRenameSession,
  onToggle, bugContext = {}, showToast,
  user = null, driveConnected = false, profileOpen = false, onOpenProfile, profileAlertCount = 0, menu = null,
}) {
  const [editingSessionId, setEditingSessionId] = useState(null);
  const [editTitleInput, setEditTitleInput] = useState('');
  const [search, setSearch] = useState('');
  const [recentOpen, setRecentOpen] = useState(true);
  const [searching, setSearching] = useState(false);

  // Conversations that never got an answer are clutter: show only the open one (and only once).
  const visibleSessions = useMemo(() => {
    let blankShown = false;
    return (sessions || []).filter((s) => {
      const hasContent = (s.turns?.length || 0) > 0 || (s.turnCount || 0) > 0;
      if (!hasContent) {
        if (s.id !== activeSessionId || blankShown) return false;
        blankShown = true;
      }
      return true;
    });
  }, [sessions, activeSessionId]);

  const canSearch = searching || visibleSessions.length >= SEARCH_MIN_SESSIONS;
  const shown = canSearch ? filterSessions(visibleSessions, search) : visibleSessions;

  // The round button beside "New Conversation": show the search box (opening the list if it is folded), or put it away.
  const toggleSearch = () => {
    if (searching) { setSearching(false); setSearch(''); return; }
    setSearching(true);
    setRecentOpen(true);
  };

  const startRename = (e, session) => {
    e?.stopPropagation();
    setEditingSessionId(session.id);
    setEditTitleInput(session.title || 'Conversation');
  };
  const saveRename = (sessionId) => {
    const title = editTitleInput.trim();
    setEditingSessionId(null);
    if (title) onRenameSession(sessionId, title);
  };

  return (
    <aside className={`sidebar ${isOpen ? '' : 'collapsed'}`} aria-label="Navigation sidebar">
      <div className="sidebar-header">
        <div className="brand">
          <BrandLogo className="brand-full" />
          <BrandMark className="brand-compact" label={BRAND.name} />
        </div>
        {onToggle && (
          <button type="button" className="sidebar-toggle" onClick={onToggle} aria-expanded={isOpen}
            aria-label={isOpen ? 'Collapse sidebar' : 'Open sidebar'} title={isOpen ? 'Collapse sidebar' : 'Open sidebar'}>
            <Icon name={isOpen ? 'chevronleft' : 'chevronright'} />
          </button>
        )}
      </div>

      <div className="side-actions">
        <button type="button" className="btn-new-chat" onClick={onNewChat} id="new-pitch-btn" title="New Conversation">
          <Icon name="plus" />
          <span className="side-label">New Conversation</span>
        </button>
        <button type="button" className="side-search-btn" onClick={toggleSearch} aria-pressed={searching} aria-label="Search chats" title="Search chats">
          <Icon name={searching ? 'close' : 'search'} />
        </button>
      </div>

      <div className="sidebar-body">
        <button type="button" className="recent-toggle" onClick={() => setRecentOpen((o) => !o)} aria-expanded={recentOpen}>
          <span>Recent chats</span>
          <Icon name="chevron" className="recent-chevron" />
        </button>

        <div className={`recent-region${recentOpen ? ' is-open' : ''}`}>
          {canSearch && (
            <label className="history-search">
              <Icon name="search" />
              <input type="search" value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search conversations" aria-label="Search conversations" autoFocus={searching} />
            </label>
          )}
          <div className="history-list" role="list">
            {visibleSessions.length === 0 ? (
              <div className="history-empty">No conversations yet</div>
            ) : shown.length === 0 ? (
              <div className="history-empty">No conversation matches "{search.trim()}"</div>
            ) : (
              groupSessions(shown).map((group) => (
                <div key={group.label} className="history-group" role="group" aria-label={group.label}>
                  <div className="history-section-title">{group.label}</div>
                  {group.items.map((s) => (
                    <HistoryItem
                      key={s.id}
                      session={s}
                      isActive={s.id === activeSessionId}
                      isEditing={editingSessionId === s.id}
                      editTitleInput={editTitleInput}
                      onSelect={() => onSelectSession(s.id)}
                      onStartRename={startRename}
                      onDelete={onDeleteSession}
                      onEditChange={setEditTitleInput}
                      onSaveRename={saveRename}
                      onCancelRename={() => setEditingSessionId(null)}
                    />
                  ))}
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      <div className="side-foot">
        <BugReport context={bugContext} showToast={showToast} />
        {onOpenProfile && (
          <div className="side-user">
            <button
              type="button" className="side-pill profile-btn" onClick={onOpenProfile} id="profile-btn" aria-haspopup="menu" aria-expanded={profileOpen}
              aria-label={profileAlertCount > 0 ? `Open profile (${profileAlertCount} waiting for you)` : 'Open profile'}
            >
              <Avatar user={user} />
              <span className="side-pill-label">{user?.displayName || user?.email || 'Profile'}</span>
              {driveConnected && <span className="drive-dot" title="Google Drive connected" aria-hidden="true" />}
              {profileAlertCount > 0 && <span className="alert-dot" aria-hidden="true" />}
            </button>
            {menu}
          </div>
        )}
      </div>
    </aside>
  );
}

export default Sidebar;
