/**
 * src/components/AdminPageParts.jsx
 * The pieces the administrator's list pages share: the toolbar (tabs with counts, a search box, a filter) and the friendly empty state.
 */

import { Icon } from './Icon.jsx';

/** Tabs with counts, a search box and a filter. `tabs` is [{ key, label, count }]; `filters` is [[value, label], ...]. */
export function PageToolbar({ tabs, tab, onTab, search, onSearch, searchLabel, filters, filter, onFilter, filterLabel = 'Filter', onRefresh }) {
  return (
    <div className="page-toolbar">
      <div className="admin-tabs" role="tablist">
        {tabs.map(({ key, label, count }) => (
          <button key={key} type="button" role="tab" aria-selected={tab === key} className={`admin-tab${tab === key ? ' is-active' : ''}`} onClick={() => onTab(key)}>
            {label} <span className="admin-tab-count">{count}</span>
          </button>
        ))}
      </div>
      <div className="page-toolbar-right">
        <label className="page-search">
          <Icon name="search" size={15} />
          <input type="search" value={search} onChange={(e) => onSearch(e.target.value)} placeholder={searchLabel} aria-label={searchLabel} />
        </label>
        {filters && (
          <label className={`page-filter${filter !== 'all' ? ' is-on' : ''}`} title={filterLabel}>
            <Icon name="filter" size={15} />
            <select value={filter} onChange={(e) => onFilter(e.target.value)} aria-label={filterLabel}>
              {filters.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
            </select>
          </label>
        )}
        {onRefresh && <button type="button" className="icon-btn" onClick={onRefresh} aria-label="Refresh" title="Refresh"><Icon name="refresh" /></button>}
      </div>
    </div>
  );
}

/** A small drawing for the empty states, in the app's own colours. `kind` is "inbox" or "shield". */
function Art({ kind }) {
  return (
    <svg className="page-empty-art" viewBox="0 0 160 120" width="160" height="120" aria-hidden="true" focusable="false">
      <ellipse cx="80" cy="108" rx="52" ry="7" fill="var(--teal-500)" opacity="0.12" />
      {kind === 'shield' ? (
        <>
          <path d="M80 14 40 30v26c0 25 17 43 40 52 23-9 40-27 40-52V30z" fill="var(--white)" stroke="var(--teal-500)" strokeWidth="3" strokeLinejoin="round" />
          <path d="M80 28 52 39v17c0 18 12 31 28 38 16-7 28-20 28-38V39z" fill="var(--illus-mint)" />
          <g stroke="var(--navy-700)" strokeWidth="3" strokeLinecap="round" fill="none">
            <ellipse cx="80" cy="64" rx="10" ry="13" fill="var(--white)" />
            <path d="M72 52a8 8 0 0 1 16 0M70 62H58m44 0H90M72 72l-9 6m33-6 9 6M80 52v25M72 58l-8-7m32 7 8-7" />
          </g>
          <g stroke="var(--teal-500)" strokeWidth="2.4" strokeLinecap="round"><path d="M32 40l-9-3M30 56H19M32 72l-9 3M128 40l9-3M130 56h11M128 72l9 3" /></g>
        </>
      ) : (
        <>
          <path d="M30 40a6 6 0 0 1 6-6h24l8 9h48a6 6 0 0 1 6 6v46a6 6 0 0 1-6 6H36a6 6 0 0 1-6-6z" fill="var(--illus-folder)" stroke="var(--navy-700)" strokeWidth="2.4" strokeLinejoin="round" />
          <rect x="46" y="22" width="52" height="64" rx="5" fill="var(--white)" stroke="var(--navy-700)" strokeWidth="2.4" />
          <g stroke="var(--illus-line)" strokeWidth="3" strokeLinecap="round"><path d="M55 36h34M55 46h34M55 56h22" /></g>
          <circle cx="104" cy="82" r="17" fill="var(--teal-500)" />
          <path d="M104 72l2.6 7.4 7.4 2.6-7.4 2.6L104 92l-2.6-7.4-7.4-2.6 7.4-2.6z" fill="var(--white)" />
          <g stroke="var(--teal-500)" strokeWidth="2.4" strokeLinecap="round"><path d="M30 24l7 6M22 40h9M128 26l-7 6M136 44h-9" /></g>
        </>
      )}
    </svg>
  );
}

export function PageEmpty({ kind = 'inbox', title, text, children }) {
  return (
    <div className="page-empty" role="status">
      <Art kind={kind} />
      <h3>{title}</h3>
      {text && <p>{text}</p>}
      {children}
    </div>
  );
}
