/**
 * src/components/UserMenu.jsx
 * The small menu under the avatar: the way to the profile, the person's requests, the admin console (administrators), a theme switch
 * and sign out. Details live on their own pages; the menu only points to them.
 */

import { useEffect, useRef } from 'react';
import { Icon } from './Icon.jsx';
import { THEME_CHOICES } from '../lib/theme.js';

function Item({ icon, label, badge, onClick }) {
  return (
    <button type="button" role="menuitem" className="menu-item" onClick={onClick}>
      <Icon name={icon} />
      <span className="menu-item-label">{label}</span>
      {badge ? <span className="menu-badge">{badge}</span> : null}
    </button>
  );
}

export function UserMenu({
  user, isAdmin = false, theme = 'light', onTheme, onClose, onOpenProfile, onOpenRequests, onOpenConsole, onLogout,
  newAnswers = 0, adminWaiting = 0,
}) {
  const ref = useRef(null);

  useEffect(() => {
    const outside = (e) => {
      if (!ref.current?.contains(e.target) && !e.target.closest?.('#profile-btn')) onClose?.();
    };
    const onKey = (e) => { if (e.key === 'Escape') onClose?.(); };
    document.addEventListener('mousedown', outside);
    window.addEventListener('keydown', onKey);
    ref.current?.querySelector('button')?.focus();
    return () => { document.removeEventListener('mousedown', outside); window.removeEventListener('keydown', onKey); };
  }, [onClose]);

  return (
    <div className="user-menu" role="menu" aria-label="Account" ref={ref}>
      <div className="menu-identity">
        <span className="menu-name">{user?.displayName || user?.email}</span>
        <span className="menu-email">{user?.email}</span>
      </div>
      <Item icon="user" label="Profile" onClick={onOpenProfile} />
      <Item icon="inbox" label="My requests" badge={newAnswers || null} onClick={onOpenRequests} />
      {isAdmin && <Item icon="shield" label="Admin console" badge={adminWaiting || null} onClick={onOpenConsole} />}
      <div className="menu-theme" role="group" aria-label="Theme">
        {THEME_CHOICES.map((t) => (
          <button key={t.value} type="button" className={`menu-theme-btn${theme === t.value ? ' is-on' : ''}`}
            aria-pressed={theme === t.value} onClick={() => onTheme?.(t.value)} title={`${t.label} theme`}>
            <Icon name={t.icon} /> {t.label}
          </button>
        ))}
      </div>
      <Item icon="logout" label="Sign out" onClick={onLogout} />
    </div>
  );
}

export default UserMenu;
