/**
 * src/components/ContextPanel.jsx
 * Right-hand panel: what the latest answer covers, what to do next, the facts worth repeating,
 * and how well grounded it is. Sources stay one click away, never in the way.
 */

import { Icon } from './Icon.jsx';
import { BugReport } from './BugReport.jsx';
import { buildContext } from '../lib/contextData.js';

export function ContextPanel({
  turn, open, onClose, onOpen, onSelectPrompt,
  bugContext = {}, showToast,
  notices = null,
}) {
  const ctx = buildContext(turn);
  const { confidence } = ctx;

  return (
    <>
    <aside className={`context-panel${open ? ' is-open' : ''}`} aria-label="Answer context">
      <div className="context-head">
        <span className="context-title"><Icon name="layers" /> Context</span>
        <button type="button" className="icon-btn context-collapse" onClick={onClose} aria-label="Collapse context panel" title="Collapse">
          <Icon name="chevronright" />
        </button>
      </div>

      {ctx.empty ? (
        <p className="context-empty">Next steps and key facts appear here once you have an answer.</p>
      ) : (
        <div className="context-body">
          {ctx.industries.length > 0 && (
            <section className="context-block">
              <h3 className="context-label">At a glance</h3>
              <div className="context-tags">
                {ctx.industries.map((name) => (
                  <span key={name} className="context-tag"><Icon name="industry" /> {name}</span>
                ))}
              </div>
            </section>
          )}

          {ctx.actions.length > 0 && (
            <section className="context-block">
              <h3 className="context-label">Next best actions</h3>
              <ul className="context-list">
                {ctx.actions.map((a) => (
                  <li key={a.label}>
                    <button type="button" className="context-row" onClick={() => onSelectPrompt?.(a.prompt)}>
                      <span className="context-row-lead">
                        {a.icon && <Icon name={a.icon} />}
                        <span className="context-row-title">{a.label}</span>
                      </span>
                      <Icon name="chevronright" className="context-row-icon" />
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          )}

          {ctx.facts.length > 0 && (
            <section className="context-block">
              <h3 className="context-label">Worth repeating</h3>
              <ul className="context-facts">
                {ctx.facts.map((f, i) => (
                  <li key={i}>
                    {f.label && <span className="context-fact-label">{f.label}</span>}
                    <span>{f.text}</span>
                  </li>
                ))}
              </ul>
            </section>
          )}

          {(confidence.badge || confidence.sourceCount > 0) && (
            <section className="context-block">
              <h3 className="context-label">Grounding</h3>
              <p className="context-confidence">
                <Icon name={confidence.generated ? 'alert' : 'check'} />
                <span>
                  {confidence.generated ? `${confidence.badge || 'Generated use case'}. Validate before sharing.` : confidence.badge}
                  {confidence.sourceCount > 0 && ` Based on ${confidence.sourceCount} Econz ${confidence.sourceCount === 1 ? 'source' : 'sources'}.`}
                </span>
              </p>
              {ctx.sources.length > 0 && (
                <details className="context-sources">
                  <summary>View sources</summary>
                  <ul>{ctx.sources.map((s) => <li key={s}>{s}</li>)}</ul>
                </details>
              )}
            </section>
          )}
        </div>
      )}

      {notices?.recent?.length > 0 && (
        <section className="context-block context-news" aria-label="New in the library">
          <h3 className="context-label">New in the library</h3>
          <ul className="context-facts">
            {notices.recent.slice(0, 6).map((n) => (
              <li key={n.id}>
                <span className="context-fact-label">{n.industry || 'Library'}</span>
                <span>{n.title}{n.asked_by_you ? <span className="pill pill--on context-news-pill">You asked for this</span> : null}</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      <div className="context-footer">
        {/* One "Report a bug" for everyone. The administrator's list of reports is in the profile, with the other administrator tools. */}
        <BugReport context={bugContext} showToast={showToast} />
      </div>
    </aside>
    {!open && onOpen && (
      <button type="button" className="context-reopen" onClick={onOpen} aria-label="Open context panel" title="Open context panel">
        <Icon name="chevronleft" />
      </button>
    )}
    </>
  );
}
