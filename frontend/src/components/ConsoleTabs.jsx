/**
 * src/components/ConsoleTabs.jsx
 * The admin console's tabs. One console, five pages (knowledge, requests, bugs, users, system health); the server refuses everyone who is not an administrator.
 */

import { Icon } from './Icon.jsx';
import { ingestionBadge } from '../lib/ingestion.js';

export function ConsoleTabs({ tab, onTab, openRequests = 0, openBugs = 0, ingestion = null, openHealth = 0 }) {
  const badge = ingestionBadge(ingestion);
  const tabs = [
    { key: 'ingestion', icon: 'layers', label: 'Knowledge', count: badge?.text, countLabel: badge?.label },
    { key: 'requests', icon: 'inbox', label: 'Requests', count: openRequests || null, countLabel: `${openRequests} waiting` },
    { key: 'bugs', icon: 'bug', label: 'Bug reports', count: openBugs || null, countLabel: `${openBugs} open` },
    { key: 'users', icon: 'users', label: 'Users' },
    { key: 'health', icon: 'pulse', label: 'System health', count: openHealth || null, countLabel: `${openHealth} serious issues` },
  ];
  return (
    <nav className="console-tabs" aria-label="Admin console">
      <div className="page-tabs" role="tablist">
        {tabs.map((t) => (
          <button key={t.key} type="button" role="tab" aria-selected={tab === t.key} className={tab === t.key ? 'is-on' : ''} onClick={() => onTab(t.key)}>
            <Icon name={t.icon} /> {t.label}
            {t.count ? <span className="tab-count" aria-label={t.countLabel}>{t.count}</span> : null}
          </button>
        ))}
      </div>
    </nav>
  );
}

export default ConsoleTabs;
