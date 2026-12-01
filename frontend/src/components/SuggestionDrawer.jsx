/**
 * src/components/SuggestionDrawer.jsx
 * Follow-up questions in a panel on the RIGHT. Folded away, it is a small tab at the edge: it pulses while an answer is being prepared and
 * shows a count when new questions are ready. Open, it lists at most four; choosing one puts it in the chat box and folds the panel again.
 * Only questions: nothing about sources or how the answer was made.
 */

import { useEffect, useState } from 'react';
import { Icon } from './Icon.jsx';

export const MAX_QUESTIONS = 4;

/** The questions of an answered turn, at most four, each once. */
export function questionsOf(turn) {
  const seen = new Set();
  return (turn?.response?.suggestions || [])
    .map((s) => String(s?.prompt || '').trim())
    .filter((q) => q && !seen.has(q) && seen.add(q))
    .slice(0, MAX_QUESTIONS);
}

export function SuggestionDrawer({ questions = [], busy = false, onSelect, defaultOpen = false }) {
  const [open, setOpen] = useState(defaultOpen);
  const [seen, setSeen] = useState('');
  const key = questions.join('|');
  const fresh = !busy && Boolean(key) && seen !== key;

  useEffect(() => { if (open && !busy) setSeen(key); }, [open, busy, key]);
  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => { if (e.key === 'Escape') setOpen(false); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open]);

  if (!busy && !questions.length) return null;

  const choose = (question) => {
    setOpen(false);
    onSelect?.(question);
  };

  if (!open) {
    return (
      <button type="button" className="suggest-tab" onClick={() => setOpen(true)} aria-expanded="false"
        title={busy ? 'Finding follow-up questions' : 'Show suggested questions'}>
        <Icon name="chevronleft" />
        <span className="suggest-tab-text">{busy ? 'Finding follow-up questions' : 'Suggested questions'}</span>
        {busy && <span className="suggest-pulse" aria-hidden="true" />}
        {fresh && <span className="suggest-badge" aria-label={`${questions.length} new`}>{questions.length}</span>}
      </button>
    );
  }

  return (
    <aside className="suggest" aria-label="Suggested questions">
      <div className="suggest-head">
        <h2 className="suggest-title"><Icon name="bulb" /> Suggested questions</h2>
        <button type="button" className="sidebar-toggle" onClick={() => setOpen(false)} aria-expanded="true" aria-label="Hide suggested questions" title="Hide">
          <Icon name="chevronright" />
        </button>
      </div>
      {busy ? (
        <div className="suggest-wait" role="status" aria-label="Finding follow-up questions">
          <span className="skeleton" /><span className="skeleton" /><span className="skeleton" />
        </div>
      ) : (
        <ul className="suggest-list">
          {questions.map((q) => (
            <li key={q}>
              <button type="button" className="suggest-item" onClick={() => choose(q)}>
                <span>{q}</span>
                <span className="suggest-item-go" aria-hidden="true"><Icon name="arrowright" /></span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </aside>
  );
}

export default SuggestionDrawer;
