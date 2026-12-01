/**
 * src/components/NotificationsPage.jsx
 * Every past notification, newest first, with mark all as read and delete all.
 */

import { useState } from 'react';
import { NotificationList } from './NotificationList.jsx';
import { PageEmpty } from './AdminPageParts.jsx';

export function NotificationsPage({ open, items = [], unread = 0, onOpen, onRead, onReadAll, onDelete, onDeleteAll }) {
  const [confirming, setConfirming] = useState(false);
  if (!open) return null;
  return (
    <section className="admin-page" aria-label="All notifications">
      <div className="admin-page-inner admin-page-inner--narrow">
        <div className="page-toolbar">
          <span className="muted">{items.length ? `${items.length} notification${items.length === 1 ? '' : 's'}, ${unread} unread` : 'No notifications'}</span>
          <div className="page-toolbar-right">
            <button type="button" className="btn-pill" onClick={onReadAll} disabled={!unread}>Mark all as read</button>
            {confirming ? (
              <>
                <button type="button" className="btn-pill btn-pill--accent" onClick={() => { setConfirming(false); onDeleteAll(); }}>Yes, delete all</button>
                <button type="button" className="btn-pill" onClick={() => setConfirming(false)}>Cancel</button>
              </>
            ) : (
              <button type="button" className="btn-pill btn-pill--danger" onClick={() => setConfirming(true)} disabled={!items.length}>Delete all notifications</button>
            )}
          </div>
        </div>
        {items.length ? (
          <div className="card-v2">
            <NotificationList items={items} onOpen={onOpen} onRead={onRead} onDelete={onDelete} />
          </div>
        ) : (
          <PageEmpty kind="inbox" title="Nothing here" text="You will be told here when something needs you or something you asked for is done." />
        )}
      </div>
    </section>
  );
}

export default NotificationsPage;
