/**
 * src/components/NotificationList.jsx
 * One notification per row, used by the bell's recent list and the "All notifications" page.
 * "Clear" takes it out of the recent list (it stays in All notifications); "Delete" removes it for good.
 */

import { Icon } from './Icon.jsx';
import { KIND_ICONS, linkTarget, timeAgo } from '../lib/notifications.js';

export function NotificationList({ items, onOpen, onRead, onClear, onDelete }) {
  return (
    <ul className="note-list">
      {items.map((n) => (
        <li key={n.id} className={`note-row${n.read ? '' : ' is-unread'}`}>
          <span className="note-icon" aria-hidden="true"><Icon name={KIND_ICONS[n.kind] || 'bell'} /></span>
          <div className="note-main">
            {linkTarget(n.link) ? (
              <button type="button" className="note-title note-title--link" onClick={() => onOpen(n)}>{n.title}</button>
            ) : (
              <span className="note-title">{n.title}</span>
            )}
            {n.body ? <span className="note-body">{n.body}</span> : null}
            <span className="note-meta">
              {timeAgo(n.created_at)}{n.cleared ? ' · cleared' : ''}{n.read ? '' : ' · unread'}
            </span>
          </div>
          <div className="note-actions">
            {!n.read && <button type="button" className="btn-icon-sm" onClick={() => onRead(n.id)} aria-label="Mark as read" title="Mark as read"><Icon name="check" /></button>}
            {onClear && <button type="button" className="btn-icon-sm" onClick={() => onClear(n.id)} aria-label="Clear" title="Clear from the recent list"><Icon name="close" /></button>}
            {onDelete && <button type="button" className="btn-icon-sm danger" onClick={() => onDelete(n.id)} aria-label="Delete" title="Delete"><Icon name="trash" /></button>}
          </div>
        </li>
      ))}
    </ul>
  );
}

export default NotificationList;
