/**
 * src/components/AdminReviewsPanel.jsx
 * The administrator's review of answers users rated: the question, the answer exactly as the user saw it, its
 * sources, what the user said (helpful or not, and why), and two buttons: this answer was right, or it was wrong
 * (with a note on what it should have said). Opened from the Context panel (administrators only); the server refuses
 * everyone else.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { Icon } from './Icon.jsx';
import { fetchAdminReviews, setReviewVerdict } from '../lib/api.js';
import { formatWhen } from '../lib/bugReport.js';
import { ratingLabel, reviewHeadline, sourcesLine, verdictLabel } from '../lib/reviews.js';

const TABS = [
  { key: 'pending', label: 'To review' },
  { key: 'correct', label: 'Correct' },
  { key: 'wrong', label: 'Wrong' },
  { key: 'all', label: 'All' },
];

const RATINGS = [
  { key: 'any', label: 'All ratings' },
  { key: 'down', label: 'Not helpful' },
  { key: 'up', label: 'Helpful' },
];

function ReviewCard({ item, onChanged, showToast }) {
  const [note, setNote] = useState(item.admin_note || '');
  const [busy, setBusy] = useState(false);
  const reviewed = item.status !== 'pending';
  const sources = sourcesLine(item.sources);

  const decide = async (verdict) => {
    setBusy(true);
    try {
      await setReviewVerdict(item.id, verdict, note.trim());
      showToast?.(verdict === 'correct' ? 'Marked correct' : verdict === 'wrong' ? 'Marked wrong' : 'Back to review');
      onChanged();
    } catch (err) {
      showToast?.(err.message || 'Could not save the verdict.', 5000);
    } finally {
      setBusy(false);
    }
  };

  return (
    <li className={`admin-bug${reviewed ? ' admin-bug--resolved' : ''}`}>
      <div className="admin-bug-head">
        <span className="admin-bug-who" title={item.user_email}>{reviewHeadline(item)}</span>
        <span className="admin-bug-when">{formatWhen(item.updated_at || item.created_at)}</span>
        <span className={`pill ${item.user_rating === 'up' ? 'pill--on' : 'pill--off'}`}>
          <Icon name={item.user_rating === 'up' ? 'thumbup' : 'thumbdown'} /> {ratingLabel(item.user_rating)}
        </span>
      </div>

      <p className="admin-req-label">The question</p>
      <p className="admin-bug-text admin-req-text">{item.query}</p>

      {item.user_reason && (
        <p className="admin-req-meta"><strong>Their note:</strong> {item.user_reason}</p>
      )}

      <details className="admin-bug-details">
        <summary>Show the answer{item.badge ? ` (${item.badge})` : ''}</summary>
        <pre className="admin-answer">{item.answer || 'The answer was not kept.'}</pre>
        {sources && <p className="admin-req-meta">{sources}</p>}
      </details>

      {reviewed && (
        <p className={item.status === 'correct' ? 'admin-bug-resolved' : 'bug-error'}>
          {verdictLabel(item.status)}{item.reviewed_by ? ` by ${item.reviewed_by}` : ''}{item.reviewed_at ? `, ${formatWhen(item.reviewed_at)}` : ''}
        </p>
      )}

      <div className="admin-bug-actions admin-review-actions">
        <input
          type="text" className="admin-note" value={note} maxLength={1000}
          placeholder={reviewed ? 'Note (optional)' : 'If it is wrong: what should it have said? (used to guide future answers)'}
          onChange={(e) => setNote(e.target.value)}
          aria-label={`Note for review ${item.id}`}
        />
        {reviewed ? (
          <button type="button" className="btn-pill" onClick={() => decide('pending')} disabled={busy}>Back to review</button>
        ) : (
          <>
            <button type="button" className="btn-pill btn-pill--primary" onClick={() => decide('correct')} disabled={busy}>
              <Icon name="check" /> Correct
            </button>
            <button type="button" className="btn-pill btn-pill--danger" onClick={() => decide('wrong')} disabled={busy}>
              <Icon name="close" /> Wrong
            </button>
          </>
        )}
      </div>
    </li>
  );
}

export function AdminReviewsPanel({ open, onClose, onCountsChange, showToast }) {
  const [tab, setTab] = useState('pending');
  const [rating, setRating] = useState('any');
  const [data, setData] = useState({ reviews: [], counts: { pending: 0, correct: 0, wrong: 0 } });
  const [state, setState] = useState('loading');     // loading | ready | error
  const [message, setMessage] = useState('');
  const closeRef = useRef(null);

  const load = useCallback(async (status, which) => {
    setState('loading');
    try {
      const result = await fetchAdminReviews(status, which);
      setData(result);
      setState('ready');
      onCountsChange?.(result.counts);
    } catch (err) {
      setMessage(err.message || 'Could not load the answer reviews.');
      setState('error');
    }
  }, [onCountsChange]);

  useEffect(() => { if (open) load(tab, rating); }, [open, tab, rating, load]);

  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => { if (e.key === 'Escape') onClose?.(); };
    window.addEventListener('keydown', onKey);
    closeRef.current?.focus();
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const total = data.counts.pending + data.counts.correct + data.counts.wrong;

  return (
    <>
      <div className="profile-backdrop" onClick={onClose} aria-hidden="true" />
      <aside className="profile-panel admin-panel" role="dialog" aria-modal="true" aria-label="Answer reviews">
        <div className="profile-head">
          <span className="profile-title"><Icon name="thumbup" /> Answer reviews</span>
          <span className="admin-head-actions">
            <button type="button" className="icon-btn" onClick={() => load(tab, rating)} aria-label="Refresh"><Icon name="refresh" /></button>
            <button ref={closeRef} type="button" className="icon-btn" onClick={onClose} aria-label="Close answer reviews"><Icon name="close" /></button>
          </span>
        </div>

        <p className="profile-note">
          Answers users rated. Say whether each one was right; "not helpful" ones come first. Your corrections guide
          the system's answers to similar questions from then on, so say exactly what it should have said.
        </p>

        <div className="admin-tabs" role="tablist">
          {TABS.map(({ key, label }) => (
            <button
              key={key} type="button" role="tab" aria-selected={tab === key}
              className={`admin-tab${tab === key ? ' is-active' : ''}`} onClick={() => setTab(key)}
            >
              {label} <span className="admin-tab-count">{key === 'all' ? total : data.counts[key]}</span>
            </button>
          ))}
        </div>

        <div className="admin-tabs" role="group" aria-label="Filter by rating">
          {RATINGS.map(({ key, label }) => (
            <button
              key={key} type="button" aria-pressed={rating === key}
              className={`admin-tab admin-tab--small${rating === key ? ' is-active' : ''}`} onClick={() => setRating(key)}
            >
              {label}
            </button>
          ))}
        </div>

        {state === 'error' ? (
          <p className="bug-error" role="alert">{message} <button type="button" className="pitch-link-btn" onClick={() => load(tab, rating)}>Retry</button></p>
        ) : state === 'loading' && data.reviews.length === 0 ? (
          <p className="context-empty" role="status">Loading…</p>
        ) : data.reviews.length === 0 ? (
          <p className="context-empty"><Icon name="inbox" /> {tab === 'pending' ? 'No rated answers are waiting for review.' : 'Nothing here yet.'}</p>
        ) : (
          <ul className="admin-bugs">
            {data.reviews.map((item) => (
              <ReviewCard key={item.id} item={item} onChanged={() => load(tab, rating)} showToast={showToast} />
            ))}
          </ul>
        )}
      </aside>
    </>
  );
}

export default AdminReviewsPanel;
