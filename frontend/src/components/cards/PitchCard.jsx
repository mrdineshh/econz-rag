/**
 * src/components/cards/PitchCard.jsx
 * Structured sales pitch card: view, edit by hand, revise with AI, copy, regenerate.
 *
 * Manual editing and AI revision are separate operations:
 *   Edit / Save / Cancel   local only — never calls the model, never regenerates.
 *   Revise with AI         sends the DISPLAYED version + the user's instruction to
 *                          POST /api/deliverable/revise (same grounded evidence, same validators).
 *   Regenerate             asks for a fresh version from the ORIGINAL request.
 * A new version replaces the displayed one only after the server returns a validated result.
 * On any failure the current version stays on screen untouched, with an error and a retry.
 *
 * Persistence: the app has no endpoint for updating a stored turn, so edits and version history
 * live in this browser session only (lifted into the turn state so they survive switching chats
 * but not a page reload). The UI says so and never reports a permanent save.
 */

import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { stripCitationTags } from '../../lib/helpers.jsx';
import { reviseDeliverableStream } from '../../lib/api.js';
import { countWords, sliceSegmentsByWords } from '../../lib/reveal.js';
import { useWordBudgetReveal } from '../../hooks/useWordReveal.js';
import {
  PITCH_CARD_TITLE,
  PITCH_DOWNLOAD_FILENAME,
  PITCH_REVISE_LABEL,
  PITCH_REVISE_PLACEHOLDER,
} from '../../lib/uiText.js';
import { Icon } from '../Icon.jsx';
import {
  PITCH_SECTIONS,
  VERSION_KIND_LABEL,
  addVersion,
  clearDraft,
  copyText,
  currentVersion,
  emptyCoreSections,
  initVersions,
  isDirty,
  loadDraft,
  saveEditing,
  sectionToText,
  selectVersion,
  startEditing,
  storeDraft,
  updateEditing,
} from '../../lib/pitchVersions.js';

// Per-section accent (kept from the original card so the look is unchanged).
const SECTION_THEME = {
  opening:             { bg: 'var(--bg-card-alt)', border: 'var(--border)', label: 'var(--text-secondary)', text: 'var(--text-primary)' },
  positioning:         { bg: 'var(--bg-card-alt)', border: 'var(--border)', label: 'var(--text-secondary)', text: 'var(--text-primary)' },
  discovery_questions: { bg: 'var(--bg-card-alt)', border: 'var(--border)', label: 'var(--accent)', text: 'var(--text-primary)' },
  value_proposition:   { bg: 'var(--bg-card-alt)', border: 'var(--border)', label: 'var(--accent)', text: 'var(--text-primary)' },
  objection_handling:  { bg: 'var(--warning-bg)', border: 'var(--warning-border)', label: 'var(--warning-text)', text: 'var(--text-primary)' },
  differentiation:     { bg: 'var(--success-bg)', border: 'var(--success-border)', label: 'var(--success-text)', text: 'var(--text-primary)' },
  close:               { bg: 'var(--bg-card-alt)', border: 'var(--border)', label: 'var(--accent)', text: 'var(--text-primary)' },
};

// Sections that are always shown in the editor; optional ones appear only when they have content.
const CORE_KEYS = new Set(['opening', 'positioning', 'discovery_questions', 'value_proposition', 'close']);

function downloadText(filename, text) {
  const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export function PitchCard({
  data, history, onHistoryChange,
  sessionId, turnId, originalQuery, chunkIds = [],
  animate = false, onRevealDone, showToast,
}) {
  const uid = useId();                       // unique element ids even with several pitches on screen
  const draftKey = `${sessionId}:${turnId}`;
  const initialContent = data?.content || data;

  // Version history: lifted into the turn when a handler is provided, otherwise local.
  const [localHistory, setLocalHistory] = useState(null);
  const baseHistory = useMemo(() => initVersions(initialContent), [initialContent]);
  const hist = history || localHistory || baseHistory;
  const setHist = (next) => {
    if (onHistoryChange) onHistoryChange(next);
    else setLocalHistory(next);
  };

  const version = currentVersion(hist);
  const content = version.content || {};

  const [editing, setEditing] = useState(() => loadDraft(draftKey));   // { texts } while editing
  const [editError, setEditError] = useState('');
  const editButtonRef = useRef(null);
  const firstEditorRef = useRef(null);
  const [copied, setCopied] = useState(false);
  const [instruction, setInstruction] = useState('');
  const [busy, setBusy] = useState(null);                  // null | { action, label }
  const [failure, setFailure] = useState(null);            // { message, issues, retry }
  const [revealKey, setRevealKey] = useState(animate ? 'initial' : '');
  const busyRef = useRef(false);                           // synchronous guard against double clicks
  const abortRef = useRef(null);

  useEffect(() => () => abortRef.current?.abort(), []);    // leaving the card cancels an in-flight request

  // ── Progressive reveal of a freshly arrived version ──────────────────────────
  const visibleSections = PITCH_SECTIONS.filter((s) => sectionToText(content, s).trim());
  const segments = visibleSections.flatMap((s) => (
    s.list ? content[s.key].filter(Boolean) : [sectionToText(content, s)]
  ));
  const totalWords = segments.reduce((n, seg) => n + countWords(seg), 0);
  const revealing = Boolean(revealKey) && !editing;
  const { visibleWords, done: revealDone } = useWordBudgetReveal(totalWords, {
    animate: revealing,
    resetKey: `${revealKey}:${version.id}`,
    onDone: () => {
      if (revealKey === 'initial' && onRevealDone) onRevealDone();
      setRevealKey('');
    },
  });
  const shownSegments = revealing && !revealDone ? sliceSegmentsByWords(segments, visibleWords) : segments;
  let segCursor = 0;
  const takeSegments = (n) => {
    const out = shownSegments.slice(segCursor, segCursor + n);
    segCursor += n;
    return out;
  };

  // ── Actions ──────────────────────────────────────────────────────────────────
  const updateDraft = (next) => {
    setEditing(next);
    if (next) storeDraft(draftKey, next); else clearDraft(draftKey);
  };
  const startEdit = () => {
    setEditError('');
    updateDraft(startEditing(content));
  };
  const cancelEdit = () => {                                 // discards only unsaved text
    setEditError('');
    updateDraft(null);
    editButtonRef.current?.focus();
  };
  const saveEdit = () => {
    const missing = emptyCoreSections(editing);
    if (missing.length > 0) {
      setEditError(`Please fill in: ${missing.map((s) => s.label).join(', ')}.`);
      return;
    }
    const { history: next, changed } = saveEditing(hist, editing);
    setEditError('');
    updateDraft(null);
    if (changed) {
      setHist(next);
      setFailure(null);
      showToast?.('Changes applied to this draft (this session only)');
    } else {
      showToast?.('No changes to save');
    }
    editButtonRef.current?.focus();
  };

  // Move focus into the editor when editing starts; warn before the page is closed with unsaved text.
  useEffect(() => {
    if (editing && document.activeElement === editButtonRef.current) firstEditorRef.current?.focus();
  }, [Boolean(editing)]);   // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!editing || !isDirty(content, editing)) return undefined;
    const warn = (e) => { e.preventDefault(); e.returnValue = ''; };
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, [editing, content]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(copyText(hist, editing));
      setCopied(true);
      setTimeout(() => setCopied(false), 2500);
      showToast?.('Sales pitch copied to clipboard');
    } catch (e) {
      console.error('Copy failed:', e);
      showToast?.('Copy failed — select the text and copy it manually');
    }
  };

  const handleDownloadTxt = () => {
    downloadText(PITCH_DOWNLOAD_FILENAME, copyText(hist, editing));
    showToast?.('Sales pitch downloaded (.txt)');
  };

  const runRemote = async (action, instructionText) => {
    if (busyRef.current) return;                             // duplicate click -> ignored
    busyRef.current = true;
    const controller = new AbortController();
    abortRef.current = controller;
    setFailure(null);
    setBusy({ action, label: action === 'revise' ? 'Revising the pitch' : 'Writing a fresh version' });
    try {
      const result = await reviseDeliverableStream({
        sessionId,
        action,
        deliverableType: 'PITCH',
        originalQuery,
        chunkIds,
        instruction: instructionText,
        currentContent: content,
        signal: controller.signal,
        onEvent: ({ event, data: evt }) => {
          if (event === 'status' && evt?.label) setBusy({ action, label: evt.label });
        },
      });
      const newContent = result?.deliverable?.content;
      if (!newContent || result?.validation?.status !== 'PASS') {
        throw new Error('The new version did not pass validation, so your current draft was kept.');
      }
      const next = addVersion(hist, newContent, action === 'revise' ? 'ai-revision' : 'regenerated', instructionText || '');
      setHist(next);
      setRevealKey(next.currentId);
      if (action === 'revise') setInstruction('');
      showToast?.(action === 'revise' ? 'Pitch revised' : 'New version created');
    } catch (err) {
      if (err?.name === 'AbortError') {
        setFailure({ message: 'Stopped. Your current version was kept.', issues: [], retry: null });
      } else {
        setFailure({
          message: `${err?.message || 'Something went wrong.'}${/kept/i.test(err?.message || '') ? '' : ' Your current version was kept.'}`,
          issues: err?.issues || [],
          // always re-run with the latest render's state, never a stale closure
          retry: () => runRemoteRef.current(action, instructionText),
        });
      }
    } finally {
      busyRef.current = false;
      abortRef.current = null;
      setBusy(null);
    }
  };

  const runRemoteRef = useRef(runRemote);
  useEffect(() => {
    runRemoteRef.current = runRemote;
  });

  const canRevise = !editing && !busy && instruction.trim().length > 0;
  const switchVersion = (id) => {
    if (busy || editing) return;
    setRevealKey('');
    setHist(selectVersion(hist, id));
  };
  const modified = hist.versions.length > 1;

  // ── Render ───────────────────────────────────────────────────────────────────
  const headerLabel = `${VERSION_KIND_LABEL[version.kind] || ''}`;

  return (
    <div className="pitch-card" aria-busy={Boolean(busy)}>
      <div className="pitch-card-header">
        <div className="pitch-card-title">
          <span style={{ fontSize: '1.2rem' }}><Icon name="mic" /> </span>
          <h3>{PITCH_CARD_TITLE}</h3>
          {modified && <span className="pitch-badge">{headerLabel}</span>}
        </div>

        <div className="pitch-actions">
          {editing ? (
            <>
              <button className="pitch-btn pitch-btn--primary" onClick={saveEdit}>Save Changes</button>
              <button className="pitch-btn" onClick={cancelEdit}>Cancel</button>
            </>
          ) : (
            <button ref={editButtonRef} className="pitch-btn" onClick={startEdit} disabled={Boolean(busy)}>
              <span aria-hidden="true"><Icon name="edit" /> </span><span>Edit</span>
            </button>
          )}
          <button className="pitch-btn" onClick={handleCopy}>
            <span aria-hidden="true"><Icon name={copied ? 'check' : 'copy'} /></span><span>{copied ? 'Copied!' : 'Copy'}</span>
          </button>
          {!editing && (
            <button
              className="pitch-btn"
              onClick={() => runRemote('regenerate')}
              disabled={Boolean(busy)}
              title="Write a fresh version from your original request"
            >
              <span aria-hidden="true"><Icon name="refresh" /> </span><span>Regenerate</span>
            </button>
          )}
          <button className="pitch-btn" onClick={handleDownloadTxt} title="Download sales pitch text file">
            <span aria-hidden="true"><Icon name="download" /> </span><span>.txt</span>
          </button>
        </div>
      </div>

      {hist.versions.length > 1 && (
        <div className="pitch-versions" role="group" aria-label="Pitch versions">
          <span className="pitch-versions-label">Versions</span>
          {hist.versions.map((v, i) => (
            <button
              key={v.id}
              className={`pitch-version-chip${v.id === hist.currentId ? ' is-active' : ''}`}
              onClick={() => switchVersion(v.id)}
              disabled={Boolean(busy) || Boolean(editing)}
              aria-pressed={v.id === hist.currentId}
              title={v.note ? `${VERSION_KIND_LABEL[v.kind]}: ${v.note}` : VERSION_KIND_LABEL[v.kind]}
            >
              {i + 1} · {VERSION_KIND_LABEL[v.kind]}
            </button>
          ))}
        </div>
      )}

      <div className="pitch-sections">
        {editing
          ? PITCH_SECTIONS.filter((s) => CORE_KEYS.has(s.key) || sectionToText(content, s).trim() || editing.texts[s.key]).map((s, idx) => {
              const t = SECTION_THEME[s.key];
              return (
                <div key={s.key} className="pitch-section" style={{ background: t.bg, border: `1px solid ${t.border}` }}>
                  <label className="pitch-section-label" htmlFor={`${uid}-edit-${s.key}`} style={{ color: t.label }}>
                    {idx + 1}. {s.label}{s.list ? ' — one per line' : ''}
                  </label>
                  <textarea
                    id={`${uid}-edit-${s.key}`}
                    ref={idx === 0 ? firstEditorRef : undefined}
                    className="pitch-editor"
                    value={editing.texts[s.key]}
                    rows={s.list ? Math.max(3, editing.texts[s.key].split('\n').length + 1) : Math.max(3, Math.ceil(editing.texts[s.key].length / 90) + 1)}
                    onChange={(e) => { setEditError(''); updateDraft(updateEditing(editing, s.key, e.target.value)); }}
                    onKeyDown={(e) => { if (e.key === 'Escape' && !isDirty(content, editing)) cancelEdit(); }}
                    style={{ color: t.text }}
                    spellCheck
                  />
                </div>
              );
            })
          : visibleSections.map((s, idx) => {
              const t = SECTION_THEME[s.key];
              const items = takeSegments(s.list ? content[s.key].filter(Boolean).length : 1);
              // While a new version is being revealed, sections appear as their first word does.
              if (revealing && !revealDone && !items.some(Boolean)) return null;
              return (
                <div key={s.key} className="pitch-section" style={{ background: t.bg, border: `1px solid ${t.border}` }}>
                  <div className="pitch-section-label" style={{ color: t.label }}>{idx + 1}. {s.label}</div>
                  {s.list ? (
                    <ul className="pitch-list" style={{ color: t.text }}>
                      {items.map((q, i) => (q ? <li key={i}>{stripCitationTags(q)}</li> : null))}
                    </ul>
                  ) : (
                    <div className="pitch-text" style={{ color: t.text, fontWeight: s.key === 'close' ? 500 : 400 }}>
                      {stripCitationTags(items[0] || '')}
                    </div>
                  )}
                </div>
              );
            })}
      </div>

      {/* AI revision — separate from manual editing */}
      <div className="pitch-revise">
        <label className="pitch-revise-label" htmlFor={`${uid}-revise`}>{PITCH_REVISE_LABEL}</label>
        <div className="pitch-revise-row">
          <textarea
            id={`${uid}-revise`}
            className="pitch-revise-input"
            rows={2}
            value={instruction}
            placeholder={PITCH_REVISE_PLACEHOLDER}
            onChange={(e) => setInstruction(e.target.value)}
            disabled={Boolean(editing) || Boolean(busy)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && (e.ctrlKey || e.metaKey) && canRevise) runRemote('revise', instruction.trim());
            }}
          />
          <button
            className="pitch-btn pitch-btn--primary"
            onClick={() => runRemote('revise', instruction.trim())}
            disabled={!canRevise}
            title={editing ? 'Save or cancel your edits first' : undefined}
          >
            Revise with AI
          </button>
        </div>

        {busy && (
          <div className="pitch-status" role="status" aria-live="polite">
            <span className="typing-dots" aria-hidden="true"><i /><i /><i /></span>
            <span>{busy.label}…</span>
            <button className="pitch-link-btn" aria-label="Stop this request" onClick={() => abortRef.current?.abort()}>Stop</button>
          </div>
        )}

        {failure && !busy && (
          <div className="pitch-error" role="alert">
            <span>{failure.message}</span>
            {failure.issues?.length > 0 && (
              <ul>{failure.issues.slice(0, 3).map((m, i) => <li key={i}>{m}</li>)}</ul>
            )}
            {failure.retry && <button className="pitch-link-btn" onClick={failure.retry}>Retry</button>}
          </div>
        )}
      </div>

      {editError && <div className="pitch-error" role="alert">{editError}</div>}

      {(modified || editing) && (
        <p className="pitch-footnote">
          Edits, AI revisions and version history are kept for this session only — they are not saved to your conversation history.
        </p>
      )}
    </div>
  );
}

export default PitchCard;
