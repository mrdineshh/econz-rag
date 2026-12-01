/**
 * src/components/NotificationBell.jsx
 * The bell in the top bar: the unread count, a panel with the recent notifications, mark as read, clear, desktop pop-ups on or off,
 * and the way to every past notification.
 */

import { useEffect, useRef, useState } from 'react';
import { Icon } from './Icon.jsx';
import { NotificationList } from './NotificationList.jsx';

export function NotificationBell({
  items = [], unread = 0, permission = 'unsupported', onEnableDesktop, onOpen, onRead, onReadAll, onClear, onClearAll, onOpenAll, defaultOpen = false,
}) {
  const [open, setOpen] = useState(defaultOpen);
  const ref = useRef(null);
  const recent = items.filter((n) => !n.cleared).slice(0, 8);

  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => { if (e.key === 'Escape') setOpen(false); };
    const onDown = (e) => { if (ref.current && !ref.current.contains(e.target)) setOpen(false); };
    window.addEventListener('keydown', onKey);
    window.addEventListener('pointerdown', onDown);
    return () => { window.removeEventListener('keydown', onKey); window.removeEventListener('pointerdown', onDown); };
  }, [open]);

  return (
    <div className="bell" ref={ref}>
      <button
        type="button" className="icon-btn bell-btn" id="notification-bell" onClick={() => setOpen((o) => !o)} aria-haspopup="dialog" aria-expanded={open}
        aria-label={unread ? `Notifications (${unread} unread)` : 'Notifications'} title="Notifications"
      >
        <Icon name="bell" size={19} />
        {unread > 0 && <span className="bell-count" aria-hidden="true">{unread > 99 ? '99+' : unread}</span>}
      </button>
      {open && (
        <div className="bell-panel" role="dialog" aria-label="Recent notifications">
          <div className="bell-head">
            <strong>Notifications</strong>
            <span className="bell-head-actions">
              <button type="button" className="pitch-link-btn" onClick={onReadAll} disabled={!unread}>Mark all as read</button>
              <button type="button" className="pitch-link-btn" onClick={onClearAll} disabled={!recent.length}>Clear all</button>
            </span>
          </div>
          {permission === 'default' && (
            <button type="button" className="bell-desktop" onClick={onEnableDesktop}><Icon name="screen" /> Turn on desktop pop-ups</button>
          )}
          {permission === 'denied' && <p className="bell-note">Desktop pop-ups are blocked in this browser's site settings.</p>}
          {recent.length ? (
            <NotificationList items={recent} onOpen={(n) => { setOpen(false); onOpen(n); }} onRead={onRead} onClear={onClear} />
          ) : (
            <p className="bell-empty">Nothing new.</p>
          )}
          <button type="button" className="btn-pill btn-pill--block bell-all" onClick={() => { setOpen(false); onOpenAll(); }}>Open all notifications</button>
        </div>
      )}
    </div>
  );
}

export default NotificationBell;
