/**
 * src/components/ResponseActions.jsx
 * Compact action row under an answer: Copy, Regenerate, Revise with AI, and the useful / not useful
 * feedback buttons. Regenerate asks the same question again; Revise with AI puts a starter in the composer.
 * A "not useful" rating asks what the user expected (optional): the server checks it against the library and either
 * uses it as guidance for similar questions or reports the gap to the administrator.
 */

import { useState } from 'react';
import { Icon } from './Icon.jsx';
import { sendFeedback } from '../lib/api.js';

const SHARED_NOTE = 'We check your note against our library. If it is there, later answers to similar questions use it. If not, the administrator is told.';

export function ResponseActions({ sessionId, turnNumber, text, onCopy, onRegenerate, onRevise }) {
  const [rating, setRating] = useState('');
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState(false);
  const [askWhy, setAskWhy] = useState(false);       // after a "not useful": what was wrong?
  const [why, setWhy] = useState('');
  const [sentWhy, setSentWhy] = useState(false);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text || '');
      setCopied(true);
      if (onCopy) onCopy();
      setTimeout(() => setCopied(false), 1600);
    } catch {
      setError(true);
    }
  };

  const rate = async (value) => {
    setError(false);
    setSentWhy(false);
    const previous = rating;
    setRating(value);
    setAskWhy(value === 'down');
    try {
      await sendFeedback({ sessionId, turnNumber, rating: value });
    } catch {
      setRating(previous);
      setAskWhy(false);
      setError(true);
    }
  };

  const sendReason = async (e) => {
    e.preventDefault();
    setError(false);
    try {
      await sendFeedback({ sessionId, turnNumber, rating: 'down', reason: why.trim() });
      setAskWhy(false);
      setSentWhy(Boolean(why.trim()));
    } catch {
      setError(true);
    }
  };

  return (
    <>
      <div className="response-actions" role="group" aria-label="Answer actions">
        <div className="action-group">
          <button type="button" className={`action-btn action-icon${rating === 'up' ? ' active' : ''}`} onClick={() => rate('up')} aria-pressed={rating === 'up'} aria-label="Useful" title="Useful (your rating is shared with the administrator)">
            <Icon name="thumbup" />
          </button>
          <button type="button" className={`action-btn action-icon${rating === 'down' ? ' active' : ''}`} onClick={() => rate('down')} aria-pressed={rating === 'down'} aria-label="Not useful" title="Not useful (your rating is shared with the administrator)">
            <Icon name="thumbdown" />
          </button>
          <button type="button" className="action-btn" onClick={copy}>
            <Icon name={copied ? 'check' : 'copy'} /> {copied ? 'Copied' : 'Copy'}
          </button>
        </div>
        {onRevise && (
          <button type="button" className="action-btn action-btn--solo" onClick={onRevise}>
            <Icon name="edit" /> Revise with AI
          </button>
        )}
        {error && <span className="feedback-error">Could not save</span>}
        {sentWhy && <span className="feedback-thanks" role="status">Thanks, that helps</span>}
        <span className="action-spacer" />
        {onRegenerate && (
          <button type="button" className="action-btn action-btn--solo" onClick={onRegenerate}>
            <Icon name="refresh" /> Regenerate
          </button>
        )}
      </div>

      {askWhy && (
        <form className="feedback-why" onSubmit={sendReason}>
          <label className="feedback-why-label" htmlFor={`why-${turnNumber}`}>What did you expect instead? <span>(optional)</span></label>
          <div className="feedback-why-row">
            <input
              id={`why-${turnNumber}`} type="text" className="feedback-why-input" value={why} maxLength={500}
              placeholder="For example: I expected the cost savings, a shorter answer, or a bank example…"
              onChange={(e) => setWhy(e.target.value)} autoFocus
            />
            <button type="submit" className="btn-pill btn-pill--primary">Send</button>
            <button type="button" className="btn-pill" onClick={() => setAskWhy(false)}>Skip</button>
          </div>
          <p className="feedback-share">{SHARED_NOTE}</p>
        </form>
      )}
    </>
  );
}
