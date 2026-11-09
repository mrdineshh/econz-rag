/**
 * src/components/cards/RevisableDeliverable.jsx
 * Revise with AI + Regenerate for the email, document, one-pager and presentation cards.
 *
 * It renders the card it is given (via `children`) with the CURRENT version's content and files, and a
 * panel underneath:
 *   Revise with AI   sends the DISPLAYED version + the user's instruction to POST /api/deliverable/revise
 *                    (same grounded evidence, same validators as the original).
 *   Regenerate       asks for a fresh version from the ORIGINAL request.
 * A new version replaces the displayed one only after the server returns a validated result; on any
 * failure the current version stays on screen untouched, with an error and a retry. A presentation or
 * document comes back with its rebuilt file, so the download always matches what is shown.
 *
 * Version history is lifted into the turn state (it survives switching chats, not a page reload) and the
 * panel says so, like the pitch card does.
 */

import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { reviseDeliverableStream } from '../../lib/api.js';
import { applyRevisionResult, filesForVersion, revisionTypeFor } from '../../lib/deliverableRevision.js';
import { REVISE_COPY } from '../../lib/uiText.js';
import { VERSION_KIND_LABEL, currentVersion, initVersions, selectVersion } from '../../lib/pitchVersions.js';

export function RevisableDeliverable({
  type, data, files = {}, drive = null,
  history, onHistoryChange,
  sessionId, originalQuery, chunkIds = [],
  showToast, children,
}) {
  const uid = useId();

  const [localHistory, setLocalHistory] = useState(null);
  const baseHistory = useMemo(() => initVersions(data), [data]);
  const hist = history || localHistory || baseHistory;
  const setHist = (next) => {
    if (onHistoryChange) onHistoryChange(next);
    else setLocalHistory(next);
  };

  const version = currentVersion(hist);
  const isOriginal = version.id === 'v1';
  const content = isOriginal ? data : version.content;
  const shownFiles = filesForVersion(version, { ...files, drive });

  const revType = revisionTypeFor(type, content);
  const copy = REVISE_COPY[revType] || REVISE_COPY[type] || REVISE_COPY.DOCUMENT;

  const [instruction, setInstruction] = useState('');
  const [busy, setBusy] = useState(null);                 // null | { action, label }
  const [failure, setFailure] = useState(null);           // { message, issues, retry }
  const busyRef = useRef(false);                          // synchronous guard against double clicks
  const abortRef = useRef(null);

  useEffect(() => () => abortRef.current?.abort(), []);  // leaving the card cancels an in-flight request

  const runRemote = async (action, instructionText) => {
    if (busyRef.current) return;                          // duplicate click -> ignored
    busyRef.current = true;
    const controller = new AbortController();
    abortRef.current = controller;
    setFailure(null);
    setBusy({ action, label: action === 'revise' ? copy.revising : copy.regenerating });
    try {
      const result = await reviseDeliverableStream({
        sessionId,
        action,
        deliverableType: revType,
        originalQuery,
        chunkIds,
        instruction: instructionText,
        currentContent: content,
        signal: controller.signal,
        onEvent: ({ event, data: evt }) => {
          if (event === 'status' && evt?.label) setBusy({ action, label: evt.label });
        },
      });
      setHist(applyRevisionResult(hist, result, action, instructionText));
      if (action === 'revise') setInstruction('');
      showToast?.(action === 'revise' ? copy.revised : 'New version created');
    } catch (err) {
      if (err?.name === 'AbortError') {
        setFailure({ message: 'Stopped. Your current version was kept.', issues: [], retry: null });
      } else {
        setFailure({
          message: `${err?.message || 'Something went wrong.'}${/kept/i.test(err?.message || '') ? '' : ' Your current version was kept.'}`,
          issues: err?.issues || [],
          retry: () => runRemoteRef.current(action, instructionText),   // always the latest render's state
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

  const canRevise = !busy && instruction.trim().length > 0;
  const switchVersion = (id) => {
    if (!busy) setHist(selectVersion(hist, id));
  };
  const modified = hist.versions.length > 1;

  return (
    <>
      {children({ content, files: shownFiles })}

      <div className="revise-panel" aria-busy={Boolean(busy)}>
        {modified && (
          <div className="pitch-versions" role="group" aria-label={`${copy.noun} versions`}>
            <span className="pitch-versions-label">Versions</span>
            {hist.versions.map((v, i) => (
              <button
                key={v.id}
                className={`pitch-version-chip${v.id === hist.currentId ? ' is-active' : ''}`}
                onClick={() => switchVersion(v.id)}
                disabled={Boolean(busy)}
                aria-pressed={v.id === hist.currentId}
                title={v.note ? `${VERSION_KIND_LABEL[v.kind]}: ${v.note}` : VERSION_KIND_LABEL[v.kind]}
              >
                {i + 1} · {VERSION_KIND_LABEL[v.kind]}
              </button>
            ))}
          </div>
        )}

        <div className="pitch-revise">
          <label className="pitch-revise-label" htmlFor={`${uid}-revise`}>{copy.label}</label>
          <div className="pitch-revise-row">
            <textarea
              id={`${uid}-revise`}
              className="pitch-revise-input"
              rows={2}
              value={instruction}
              placeholder={copy.placeholder}
              onChange={(e) => setInstruction(e.target.value)}
              disabled={Boolean(busy)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && (e.ctrlKey || e.metaKey) && canRevise) runRemote('revise', instruction.trim());
              }}
            />
            <div className="revise-actions">
              <button
                className="pitch-btn pitch-btn--primary"
                onClick={() => runRemote('revise', instruction.trim())}
                disabled={!canRevise}
              >
                Revise with AI
              </button>
              <button
                className="pitch-btn"
                onClick={() => runRemote('regenerate')}
                disabled={Boolean(busy)}
                title={`Write a fresh ${copy.noun} from your original request`}
              >
                Regenerate
              </button>
            </div>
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

        {modified && (
          <p className="pitch-footnote">
            AI revisions and version history are kept for this session only — they are not saved to your conversation history.
          </p>
        )}
      </div>
    </>
  );
}

export default RevisableDeliverable;
