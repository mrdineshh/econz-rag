/**
 * src/components/AdminHealthPanel.jsx
 * System health for administrators: the self-checks, the problems found (grouped, with severity, an AI explanation and a ready-to-paste
 * fix prompt) and the questions the assistant refused or answered poorly. Nothing here changes the app by itself.
 */

import { useCallback, useEffect, useState } from 'react';
import { Icon } from './Icon.jsx';
import { PageEmpty, PageToolbar } from './AdminPageParts.jsx';
import { explainIssue, fetchHealth, reviewQuestion, runHealthChecks, setIssueStatus } from '../lib/teamApi.js';
import { timeAgo } from '../lib/notifications.js';

const SEVERITY_CHIP = { critical: 'chip--bad', high: 'chip--bad', medium: 'chip--warn', low: 'chip--muted' };
export const SOURCE_LABELS = { server: 'Server', web: 'Web app', assistant: 'Assistant', job: 'Background job', check: 'Self-check' };
export const OUTCOME_LABELS = {
  refused: 'Declined', not_found: 'Not in the library', unclear: 'Unclear', slow: 'Slow', error: 'Failed', disliked: 'Marked not useful', ok: 'Answered',
};

/** One line for the top of the page. */
export function healthHeadline(data) {
  const failing = (data?.checks || []).filter((c) => c.status === 'failing').length;
  const serious = (data?.issues || []).filter((i) => i.status === 'open' && (i.severity === 'high' || i.severity === 'critical')).length;
  if (failing || serious) {
    const parts = [];
    if (failing) parts.push(`${failing} check${failing === 1 ? '' : 's'} failing`);
    if (serious) parts.push(`${serious} serious issue${serious === 1 ? '' : 's'}`);
    return { tone: 'bad', title: 'Needs attention', text: parts.join(', ') };
  }
  if (!data?.checks?.length) return { tone: 'warn', title: 'Not checked yet', text: 'Run the checks to see the current state.' };
  return { tone: 'ok', title: 'All systems normal', text: 'No failing checks and no serious issues.' };
}

export function IssueCard({ issue, busy, onStatus, onExplain, showToast }) {
  const open = issue.status === 'open';
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(issue.ai_fix || '');
      showToast?.('Fix prompt copied');
    } catch {
      showToast?.('Could not copy');
    }
  };
  return (
    <li className={`admin-bug health-issue health-issue--${issue.severity}`}>
      <div className="admin-bug-head">
        <span className={`chip ${SEVERITY_CHIP[issue.severity] || 'chip--muted'}`}>{issue.severity}</span>
        <span className="admin-bug-who">{SOURCE_LABELS[issue.source] || issue.source}</span>
        <span className="admin-bug-when">last {timeAgo(issue.last_seen)} · first {timeAgo(issue.first_seen)}</span>
        <span className="pill">{issue.hits} time{issue.hits === 1 ? '' : 's'}{issue.users > 0 ? ` · ${issue.users} user${issue.users === 1 ? '' : 's'}` : ''}{issue.reopened ? ' · came back' : ''}</span>
      </div>
      <p className="admin-req-text">{issue.title}</p>
      {issue.ai_text ? <p className="health-ai"><Icon name="bulb" /> <span>{issue.ai_text}</span></p> : null}
      {(issue.detail || issue.clicks?.length > 0) && (
        <details className="admin-bug-details">
          <summary>Details</summary>
          {issue.detail ? <pre className="admin-req-pre">{issue.detail}</pre> : null}
          {issue.clicks?.length > 0 && <p className="muted">Last clicks: {issue.clicks.join(' → ')}</p>}
        </details>
      )}
      {issue.ai_fix ? (
        <details className="admin-bug-details">
          <summary>Fix prompt</summary>
          <pre className="admin-req-pre">{issue.ai_fix}</pre>
          <button type="button" className="btn-pill btn-pill--small" onClick={copy}><Icon name="copy" /> Copy fix prompt</button>
        </details>
      ) : null}
      <div className="admin-bug-actions">
        {!issue.ai_fix && <button type="button" className="btn-pill btn-pill--small" disabled={busy} onClick={() => onExplain(issue)}><Icon name="bulb" /> Explain with AI</button>}
        <button type="button" className={`btn-pill btn-pill--small${open ? ' btn-pill--primary' : ''}`} disabled={busy} onClick={() => onStatus(issue, open ? 'resolved' : 'open')}>
          {open ? 'Mark as fixed' : 'Reopen'}
        </button>
      </div>
    </li>
  );
}

export function AdminHealthPanel({ open, showToast, onCountsChange, initial = null }) {
  const [data, setData] = useState(initial);
  const [state, setState] = useState(initial ? 'ready' : 'loading');
  const [message, setMessage] = useState('');
  const [tab, setTab] = useState('open');
  const [search, setSearch] = useState('');
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try {
      const next = await fetchHealth();
      setData(next);
      setState('ready');
      onCountsChange?.(next.summary?.serious || 0);
    } catch (err) {
      setMessage(err.message);
      setState('error');
    }
  }, [onCountsChange]);
  useEffect(() => { if (open) load(); }, [open, load]);

  if (!open) return null;

  const act = async (change, done) => {
    setBusy(true);
    try {
      await change();
      if (done) showToast?.(done);
      await load();
    } catch (err) {
      showToast?.(err.message);
    } finally {
      setBusy(false);
    }
  };

  const issues = data?.issues || [];
  const questions = data?.questions || [];
  const wanted = search.trim().toLowerCase();
  const shownIssues = issues.filter((i) => (tab === 'resolved' ? i.status === 'resolved' : i.status === 'open') && (!wanted || `${i.title} ${i.detail}`.toLowerCase().includes(wanted)));
  const shownQuestions = questions.filter((q) => !wanted || q.question.toLowerCase().includes(wanted));
  const headline = healthHeadline(data);

  return (
    <section className="admin-page" aria-label="System health">
      <div className="admin-page-inner">
        {state === 'error' ? (
          <p className="bug-error" role="alert">{message} <button type="button" className="pitch-link-btn" onClick={load}>Retry</button></p>
        ) : state === 'loading' && !data ? (
          <p className="context-empty" role="status">Loading...</p>
        ) : (
          <>
            <div className={`kb-bar${headline.tone === 'bad' ? ' kb-bar--bad' : headline.tone === 'warn' ? ' kb-bar--ready' : ''}`}>
              <span className="kb-dot" aria-hidden="true" />
              <strong>{headline.title}</strong>
              <span className="muted">
                {headline.text}{data.last_run ? ` · checked ${timeAgo(data.last_run)}` : ''}{data.summary ? ` · ${data.summary.weak_24h} of ${data.summary.questions_24h} questions answered poorly today` : ''}
              </span>
              <button type="button" className="btn-pill btn-pill--small" disabled={busy} onClick={() => act(runHealthChecks, 'Checks finished')}>
                <Icon name="refresh" /> {busy ? 'Working...' : 'Run checks now'}
              </button>
            </div>

            {data.checks?.length > 0 && (
              <div className="card-v2">
                <div className="card-v2-head"><span className="card-v2-title">Self-checks</span><span className="muted">Run about every 15 minutes while the app is in use</span></div>
                <ul className="check-grid">
                  {data.checks.map((c) => (
                    <li key={c.name} className={`check-item check-item--${c.status}`}>
                      <span className="check-dot" aria-hidden="true" />
                      <span className="check-text"><strong>{c.label}</strong><span>{c.status === 'ok' ? (c.detail || 'OK') : c.detail}</span></span>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <PageToolbar
              tabs={[{ key: 'open', label: 'Open issues', count: issues.filter((i) => i.status === 'open').length },
                { key: 'resolved', label: 'Fixed', count: issues.filter((i) => i.status === 'resolved').length },
                { key: 'questions', label: 'Weak answers', count: questions.length }]}
              tab={tab} onTab={setTab} search={search} onSearch={setSearch} searchLabel="Search..." onRefresh={load}
            />

            {tab === 'questions' ? (
              shownQuestions.length === 0 ? (
                <PageEmpty kind="shield" title="No weak answers" text="Questions the assistant declines or answers poorly are listed here." />
              ) : (
                <ul className="card-v2 user-list">
                  {shownQuestions.map((q) => (
                    <li key={q.id} className="user-row">
                      <div className="user-main">
                        <span className="user-name">{q.question}</span>
                        <span className="user-meta">{q.user_email || 'A user'} · {timeAgo(q.created_at)} · {Math.round((q.latency_ms || 0) / 1000)} s</span>
                      </div>
                      <span className={`chip ${q.outcome === 'error' ? 'chip--bad' : 'chip--warn'}`}>{OUTCOME_LABELS[q.outcome] || q.outcome}</span>
                      <button type="button" className="btn-pill btn-pill--small" disabled={busy} onClick={() => act(() => reviewQuestion(q.id), 'Marked as reviewed')}>Reviewed</button>
                    </li>
                  ))}
                </ul>
              )
            ) : shownIssues.length === 0 ? (
              <PageEmpty kind="shield" title={tab === 'open' ? 'No open issues' : 'Nothing fixed yet'} text={tab === 'open' ? 'Problems found in the app are listed here.' : 'Issues you mark as fixed are listed here.'} />
            ) : (
              <ul className="admin-bugs">
                {shownIssues.map((issue) => (
                  <IssueCard
                    key={issue.id} issue={issue} busy={busy} showToast={showToast}
                    onStatus={(i, status) => act(() => setIssueStatus(i.id, status), status === 'resolved' ? 'Marked as fixed' : 'Reopened')}
                    onExplain={(i) => act(() => explainIssue(i.id), 'Explanation added')}
                  />
                ))}
              </ul>
            )}
          </>
        )}
      </div>
    </section>
  );
}

export default AdminHealthPanel;
