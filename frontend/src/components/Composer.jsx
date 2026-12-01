/**
 * src/components/Composer.jsx
 * Floating bottom composer bar for Repository AI.
 *
 * A multi-line box that grows with its text: Enter sends, Shift+Enter starts a new line.
 */
import { useLayoutEffect, useRef, useState } from 'react';
import { isSubmitKey } from '../lib/keys.js';
import { ACCEPT, MAX_FILES, isReading, readyAttachments } from '../lib/attachments.js';
import { moodForComposer } from '../lib/robot.js';
import { WELCOME } from '../lib/uiText.js';
import { Robot } from './Robot.jsx';

const MAX_HEIGHT_PX = 168;           // about six lines; beyond that the box scrolls

function PaperclipIcon() {
  return (
    <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M21.4 11.1l-8.5 8.5a5.5 5.5 0 0 1-7.8-7.8l8.5-8.5a3.7 3.7 0 0 1 5.2 5.2l-8.5 8.5a1.8 1.8 0 0 1-2.6-2.6l7.8-7.8" />
    </svg>
  );
}

function SendIcon() {
  // Right-pointing arrow: "send".
  return (
    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M5 12h14M13 6l6 6-6 6" />
    </svg>
  );
}

function StopIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="currentColor" width="14" height="14" aria-hidden="true">
      <rect x="4" y="4" width="12" height="12" rx="2" />
    </svg>
  );
}

export function Composer({
  value, onChange, onSubmit, disabled, generating = false, onStop,
  attachments = [], onAttachFiles, onRemoveAttachment,
  stage = '', stageLabel = '', above = null,
}) {
  const inputRef = useRef(null);
  const fileInputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const canAttach = Boolean(onAttachFiles) && !generating && attachments.length < MAX_FILES;
  // A message can be sent with only attachments, but not while one is still being read.
  const hasContent = Boolean(value.trim()) || readyAttachments(attachments).length > 0;
  const canSend = hasContent && !disabled && !isReading(attachments);

  const attach = (fileList) => {
    const files = Array.from(fileList || []);
    if (files.length && canAttach) onAttachFiles(files);
  };

  // Grow with the text (and shrink again after sending), up to MAX_HEIGHT_PX.
  useLayoutEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, MAX_HEIGHT_PX)}px`;
  }, [value]);

  const handleKeyDown = (e) => {
    if (e.key === 'Escape' && generating && onStop) {
      e.preventDefault();
      onStop();
      return;
    }
    if (isSubmitKey(e)) {
      e.preventDefault();
      if (canSend) {
        onSubmit();
      }
    }
  };

  // The robot perched on the bar: the real stage while an answer is prepared, otherwise it watches you type, or rests.
  const mood = moodForComposer({ generating, stage, typing: Boolean(value.trim()), reading: isReading(attachments) });

  // The robot stands beside the chat box, at its left, so it never sits over the box or the conversation. It is a button (a click opens its
  // speech bubble above it), not something to move.
  const robot = (
    <span className="composer-robot">
      <Robot mood={mood} label={stageLabel} size={64} greeting={WELCOME.robotSays} busy={generating} above />
    </span>
  );

  return (
    <div className="composer-container">
      <div className="composer-stage">
      {above}
      <div className="composer-row">
      {robot}
      <div
        className={`composer-card${dragging ? ' composer-card--drop' : ''}`}
        role="group"
        aria-label="Message composer"
        onDragOver={(e) => { if (canAttach) { e.preventDefault(); setDragging(true); } }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => { e.preventDefault(); setDragging(false); attach(e.dataTransfer?.files); }}
      >
        {attachments.length > 0 && (
          <ul className="composer-files" aria-label="Attached files">
            {attachments.map((a) => (
              <li key={a.id} className={`composer-file composer-file--${a.status}`} title={a.error || a.name}>
                {a.status === 'reading' && <span className="composer-file-spinner" aria-hidden="true" />}
                <span className="composer-file-name">{a.name}</span>
                <span className="composer-file-state">
                  {a.status === 'reading' ? 'Reading…' : a.status === 'error' ? 'Could not read' : a.truncated ? 'Shortened' : ''}
                </span>
                <button
                  type="button"
                  className="composer-file-remove"
                  onClick={() => onRemoveAttachment?.(a.id)}
                  aria-label={`Remove ${a.name}`}
                >
                  ×
                </button>
              </li>
            ))}
          </ul>
        )}

        {onAttachFiles && (
          <>
            <input
              ref={fileInputRef}
              type="file"
              multiple
              hidden
              accept={ACCEPT}
              onChange={(e) => { attach(e.target.files); e.target.value = ''; }}
              aria-hidden="true"
              tabIndex={-1}
              id="attach-input"
            />
            <button
              type="button"
              className="composer-attach-btn"
              onClick={() => fileInputRef.current?.click()}
              disabled={!canAttach}
              aria-label="Attach files"
              title={`Attach documents, slides, images or messages (up to ${MAX_FILES})`}
              id="attach-btn"
            >
              <PaperclipIcon />
            </button>
          </>
        )}

        <textarea
          ref={inputRef}
          id="pitch-input"
          rows={1}
          className="composer-input"
          placeholder={attachments.length
            ? 'Say what to do with the attached files (or just send)…'
            : 'Ask anything: a use case, a pitch, an email...'}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={handleKeyDown}
          autoComplete="off"
          aria-label="Chat input"
        />

        {generating && onStop ? (
          <button
            className="composer-send-btn composer-stop-btn"
            onClick={onStop}
            aria-label="Stop generating"
            id="stop-btn"
            type="button"
          >
            <StopIcon />
          </button>
        ) : (
          <button
            className="composer-send-btn"
            onClick={onSubmit}
            aria-label="Send query"
            id="submit-btn"
            disabled={!canSend}
          >
            <SendIcon />
          </button>
        )}
      </div>
      </div>
      </div>
    </div>
  );
}

export default Composer;
