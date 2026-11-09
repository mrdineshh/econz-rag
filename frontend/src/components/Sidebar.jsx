/**
 * src/components/Sidebar.jsx
 * Left-hand navigation: brand, new conversation, search and conversation history.
 * Account and Google Drive live in the profile panel (top right).
 */

import { useMemo, useState } from 'react';
import { Icon } from './Icon.jsx';

function ChatIcon() {
  return (
    <svg className="history-item-icon" viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
      <path d="M2 5a2 2 0 012-2h12a2 2 0 012 2v8a2 2 0 01-2 2h-4l-4 4v-4H4a2 2 0 01-2-2V5z" />
    </svg>
  );
}

function HistoryItem({
  session,
  isActive,
  isEditing,
  editTitleInput,
  onSelect,
  onDoubleClick,
  onStartRename,
  onDelete,
  onEditChange,
  onSaveRename,
  onCancelRename,
}) {
  return (
    <div className={`history-item-wrap ${isActive ? 'active' : ''}`}>
      {isEditing ? (
        <div className="history-edit-wrap" onClick={(e) => e.stopPropagation()}>
          <input
            type="text"
            className="history-item-edit-input"
            value={editTitleInput}
            onChange={(e) => onEditChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') onSaveRename(session.id);
              if (e.key === 'Escape') onCancelRename();
            }}
            autoFocus
            onFocus={(e) => e.target.select()}
          />
          <button className="btn-edit-action" title="Save" onClick={() => onSaveRename(session.id)}><Icon name="check" /> </button>
          <button className="btn-edit-action cancel" title="Cancel" onClick={onCancelRename}><Icon name="close" /> </button>
        </div>
      ) : (
        <button
          className="history-item"
          onClick={onSelect}
          onDoubleClick={onDoubleClick}
          title={session.title}
        >
          <ChatIcon />
          <span className="history-item-text">{session.title || 'Untitled Conversation'}</span>
        </button>
      )}
      {!isEditing && (
        <div className="history-item-actions">
          <button
            className="btn-icon-sm"
            onClick={(e) => { e.stopPropagation(); onStartRename(e, session); }}
            title="Rename"
          >
            <Icon name="edit" />
          </button>
          <button
            className="btn-icon-sm danger"
            onClick={(e) => onDelete(e, session.id)}
            title="Delete"
          >
            <Icon name="close" />
          </button>
        </div>
      )}
    </div>
  );
}

export function Sidebar({
  isOpen,
  sessions,
  activeSessionId,
  onNewChat,
  onSelectSession,
  onDeleteSession,
  onRenameSession,
}) {
  const [editingSessionId, setEditingSessionId] = useState(null);
  const [editTitleInput, setEditTitleInput] = useState('');
  const [query, setQuery] = useState('');

  // Conversations that never got an answer are clutter: show only the open one (and only once).
  const visibleSessions = useMemo(() => {
    const q = query.trim().toLowerCase();
    let blankShown = false;
    return (sessions || []).filter((s) => {
      const hasContent = (s.turns?.length || 0) > 0 || (s.turnCount || 0) > 0;
      if (!hasContent) {
        if (s.id !== activeSessionId || blankShown) return false;
        blankShown = true;
        return !q;
      }
      return !q || (s.title || '').toLowerCase().includes(q);
    });
  }, [sessions, activeSessionId, query]);

  const handleStartRename = (e, session) => {
    if (e) e.stopPropagation();
    setEditingSessionId(session.id);
    setEditTitleInput(session.title || 'Conversation');
  };

  const handleSaveRename = (sessionId) => {
    const newTitle = editTitleInput.trim();
    setEditingSessionId(null);
    if (newTitle) onRenameSession(sessionId, newTitle);
  };

  const handleCancelRename = () => setEditingSessionId(null);

  return (
    <aside className={`sidebar ${isOpen ? '' : 'collapsed'}`} aria-label="Navigation sidebar">
      <div className="sidebar-header">
        <div className="brand">
          <div className="brand-icon" aria-hidden="true"><Icon name="sparkle" /> </div>
          <div className="brand-text">
            <div className="brand-title">Econz Intelligence</div>
            <div className="brand-subtitle">Enterprise AI Workspace</div>
          </div>
        </div>
      </div>

      <button className="btn-new-chat" onClick={onNewChat} id="new-pitch-btn">
        <Icon name="plus" />
        <span>New Conversation</span>
      </button>

      <div className="history-section-title">Conversations</div>

      {(sessions || []).length > 6 && (
        <input
          type="search"
          className="history-search"
          placeholder="Search conversations"
          aria-label="Search conversations"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      )}

      <div className="history-list" role="list">
        {visibleSessions.length === 0 ? (
          <div className="history-empty">{query ? 'No matches' : 'No conversations yet'}</div>
        ) : (
          visibleSessions.map((s) => (
            <HistoryItem
              key={s.id}
              session={s}
              isActive={s.id === activeSessionId}
              isEditing={editingSessionId === s.id}
              editTitleInput={editTitleInput}
              onSelect={() => onSelectSession(s.id)}
              onDoubleClick={(e) => handleStartRename(e, s)}
              onStartRename={handleStartRename}
              onDelete={onDeleteSession}
              onEditChange={setEditTitleInput}
              onSaveRename={handleSaveRename}
              onCancelRename={handleCancelRename}
            />
          ))
        )}
      </div>
    </aside>
  );
}

export default Sidebar;
