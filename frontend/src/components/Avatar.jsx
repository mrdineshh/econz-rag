/**
 * src/components/Avatar.jsx
 * The signed-in user's photo, or their initial when there is none (or it fails to load).
 */

import { useState } from 'react';

export function Avatar({ user, large = false }) {
  const [failed, setFailed] = useState(false);
  const initial = ((user?.displayName || user?.email || 'U')[0] || 'U').toUpperCase();
  const cls = `avatar${large ? ' avatar--lg' : ''}`;
  if (user?.photoURL && !failed) {
    return <img className={cls} src={user.photoURL} alt="" referrerPolicy="no-referrer" onError={() => setFailed(true)} />;
  }
  return <span className={cls} aria-hidden="true">{initial}</span>;
}

export default Avatar;
