/**
 * src/components/Turn.jsx
 * Renders a single conversation turn: compact user bubble + off-white AI response surface.
 * Dedicated deliverable surfaces for EMAIL, PITCH, DOCUMENT, and PRESENTATION.
 * ONE_SLIDE is handled by PresentationCard (compact action card — no in-chat preview).
 *
 * Response lifecycle (turn fields set by App.jsx):
 *   loading + no text yet   -> progress placeholder with the real pipeline stage
 *   loading + streamed text -> answer revealed word by word with a typing cursor
 *   done (animate: true)    -> validated answer revealed word by word, then settles
 *   done (animate: false)   -> static (history / already revealed): never re-animated
 *   interrupted             -> partial text + an explicit "stopped"/"interrupted" note,
 *                              never styled as a completed answer
 */

import { memo } from 'react';
import { MarkdownRenderer } from './MarkdownRenderer.jsx';
import { CompanyContextCard } from './cards/CompanyContextCard.jsx';
import { EmailCard } from './cards/EmailCard.jsx';
import { PitchCard } from './cards/PitchCard.jsx';
import { PresentationCard } from './cards/PresentationCard.jsx';
import { DocumentCard } from './cards/DocumentCard.jsx';
import { RevisableDeliverable } from './cards/RevisableDeliverable.jsx';
import { useWordReveal } from '../hooks/useWordReveal.js';
import { stabilizePartialMarkdown, stripLegacyMarkers } from '../lib/streamingMarkdown.js';
import { Icon } from './Icon.jsx';
import { ResponseActions } from './ResponseActions.jsx';
import { SendMaterial } from './SendMaterial.jsx';
import {
  stripCitationTags,
  stripAllInternalTags,
  getStatusBadgeLabel,
} from '../lib/helpers.jsx';

// ── Skeleton Loader ──────────────────────────────────────────────────────────
function SkeletonResponse() {
  return (
    <div className="skeleton-response">
      <div className="skeleton-card">
        <div className="skeleton" style={{ height: 14, width: '28%', borderRadius: 4, marginBottom: 12 }} />
        <div className="skeleton" style={{ height: 22, width: '65%', borderRadius: 4, marginBottom: 16 }} />
        <div className="skeleton" style={{ height: 14, width: '96%', borderRadius: 4, marginBottom: 8 }} />
        <div className="skeleton" style={{ height: 14, width: '90%', borderRadius: 4, marginBottom: 8 }} />
        <div className="skeleton" style={{ height: 14, width: '84%', borderRadius: 4, marginBottom: 8 }} />
        <div className="skeleton" style={{ height: 14, width: '70%', borderRadius: 4 }} />
      </div>
    </div>
  );
}

// Shown until the first usable content exists. The label is a real pipeline stage reported
// by the backend (understanding / searching / drafting & validating …).
function ProgressPlaceholder({ label }) {
  return (
    <div className="stream-progress" role="status" aria-live="polite">
      <div className="stream-progress-label">
        <span className="typing-dots" aria-hidden="true"><i /><i /><i /></span>
        <span>{label || 'Working on it'}…</span>
      </div>
      <SkeletonResponse />
    </div>
  );
}

// ── AnswerBody: progressive reveal of an answer ──────────────────────────────
// `text` may still be growing (final=false). While it is being revealed the Markdown is
// stabilised so half-typed syntax never shows; once done the exact text is rendered.
function AnswerBody({ text, final, animate, onRevealDone }) {
  const { shown, done } = useWordReveal(text, { animate, final, onDone: onRevealDone });
  const typing = !done || !final;
  const display = typing ? stabilizePartialMarkdown(shown) : shown;
  return (
    <div className={`answer-body${typing ? ' is-typing' : ''}`} aria-busy={typing}>
      <MarkdownRenderer>{display}</MarkdownRenderer>
    </div>
  );
}

// ── TurnResponse ──────────────────────────────────────────────────────────────
function TurnResponse({
  response, deliverableType, deliverable, sourceDocuments, validation,
  pptxFile,
  sourceQualityNote, companyContext,
  retrievalVerdict,
  drive,
  loading, streamText, animate, interrupted, partialText, errorMessage, errorIssues,
  offline, showChips,
  sessionId, turnNumber, turnId, originalQuery, attachments, pitchHistory,
  onPitchHistory,
  onRetry,
  onRegenerate,
  suggestions,
  onRevealDone,
  onConnectDrive,
  onRetryUpload,
  onSelectPrompt,
  showToast,
}) {

  const isTemplate = sourceQualityNote === 'template_only';
  // A conversational reply is not backed by evidence, so it must never be badged "Evidence-backed".
  // The server sends an empty badge for chat; only non-chat answers fall back to a derived label.
  const isChatReply = Boolean(response?.chat_response) && !response?.rag_response;
  const statusBadge = isChatReply
    ? (response?.user_facing?.status_badge || '')
    : (response?.user_facing?.status_badge || getStatusBadgeLabel(retrievalVerdict || response?.overall_status));
  const formattedMarkdown = stripLegacyMarkers(response?.user_facing?.formatted_markdown) || (
    response?.chat_response ? stripAllInternalTags(response.chat_response) : null
  );

  const displayTitle = response?.one_slide_summary?.title || '';
  const displayBody = response?.one_slide_summary?.body || '';

  const hasDeliverable = Boolean(
    deliverable &&
    deliverable.content &&
    deliverableType &&
    deliverableType !== 'NONE' &&
    (!validation || validation.status === 'PASS')
  );

  // Chunk ids of the evidence the draft was grounded in (sent back so a revision is grounded in
  // exactly the same evidence). Only ids travel; the server reads the text from its own store.
  const chunkIds = (sourceDocuments?.length > 0
    ? sourceDocuments.map((d) => d.chunk_id)
    : (response?.provenance?.chunk_ids_used || [])
  ).filter(Boolean);

  // The text shown in the default answer card: live stream, interrupted partial, or final.
  const answerText = loading
    ? (streamText || '')
    : (interrupted ? (partialText || '') : formattedMarkdown);
  const answerIsFinal = !loading;
  const answerAnimates = loading || (!interrupted && animate);


  // Where the answer came from: the documents and sections its claims cite (one line each, collapsed).
  const citedSources = (() => {
    const seen = new Set();
    const out = [];
    for (const s of response?.provenance?.evidence_drawer || []) {
      const title = s.document_title || s.title || '';
      const section = s.section && s.section !== 'Overview' ? s.section : '';
      const key = `${title}|${section}`;
      if (!title || seen.has(key)) continue;
      seen.add(key);
      out.push({ key, title, section });
      if (out.length >= 6) break;
    }
    return out;
  })();

  // A requested deliverable that failed validation is never shown as a deliverable — say so.
  const deliverableFailed = !loading && !interrupted && validation?.status === 'FAIL';

  const showCardTop = !loading && !interrupted;          // who is speaking (and the badge, when there is one)

  return (
    <div className="turn-response-container">
      {response?.matched_source_label && (
        <div className="source-label">{response.matched_source_label}</div>
      )}

      <CompanyContextCard context={companyContext} />

      {isTemplate && (
        <div className="template-banner">
          <span><Icon name="alert" /> </span>
          <span>Matched sources are outreach templates, not case studies — claims below are illustrative.</span>
        </div>
      )}

      {hasDeliverable && response?.proposal_notice && (
        <div className="template-banner" role="note">
          <span><Icon name="alert" /> </span>
          <span>{response.proposal_notice}</span>
        </div>
      )}

      {/* Deliverable Surface: EMAIL */}
      {hasDeliverable && deliverableType === 'EMAIL' && (
        <RevisableDeliverable
          type="EMAIL"
          data={deliverable.content}
          history={pitchHistory}
          onHistoryChange={onPitchHistory}
          sessionId={sessionId}
          originalQuery={originalQuery}
          chunkIds={chunkIds}
          showToast={showToast}
        >
          {({ content }) => (
            <EmailCard
              data={content}
              flaggedClaims={response?.flagged_claims || []}
              showToast={showToast}
            />
          )}
        </RevisableDeliverable>
      )}

      {/* Deliverable Surface: PRESENTATION and ONE_SLIDE — compact action card, no in-chat preview */}
      {hasDeliverable && deliverableType === 'ONE_SLIDE' && (
        <PresentationCard
          data={deliverable.content}
          pptxFile={pptxFile || response?.pptx_filename}
          drive={drive || response?.drive}
          onConnectDrive={onConnectDrive}
          onRetryUpload={onRetryUpload}
          showToast={showToast}
        />
      )}
      {hasDeliverable && deliverableType === 'PRESENTATION' && (
        <RevisableDeliverable
          type="PRESENTATION"
          data={deliverable.content}
          files={{ pptxFile: pptxFile || response?.pptx_filename }}
          drive={drive || response?.drive}
          history={pitchHistory}
          onHistoryChange={onPitchHistory}
          sessionId={sessionId}
          originalQuery={originalQuery}
          chunkIds={chunkIds}
          showToast={showToast}
        >
          {({ content, files }) => (
            <PresentationCard
              data={content}
              pptxFile={files.pptxFile}
              drive={files.drive}
              onConnectDrive={onConnectDrive}
              onRetryUpload={onRetryUpload}
              showToast={showToast}
            />
          )}
        </RevisableDeliverable>
      )}

      {/* Deliverable Surface: PITCH — editable, revisable, regenerable */}
      {hasDeliverable && deliverableType === 'PITCH' && (
        <PitchCard
          data={deliverable.content}
          history={pitchHistory}
          onHistoryChange={onPitchHistory}
          sessionId={sessionId}
          turnId={turnId}
          originalQuery={originalQuery}
          chunkIds={chunkIds}
          animate={animate}
          onRevealDone={onRevealDone}
          showToast={showToast}
        />
      )}

      {/* Deliverable Surface: DOCUMENT */}
      {hasDeliverable && deliverableType === 'DOCUMENT' && (
        <RevisableDeliverable
          type="DOCUMENT"
          data={deliverable.content}
          files={{ docxFile: response?.docx_filename }}
          drive={drive || response?.drive}
          history={pitchHistory}
          onHistoryChange={onPitchHistory}
          sessionId={sessionId}
          originalQuery={originalQuery}
          chunkIds={chunkIds}
          showToast={showToast}
        >
          {({ content, files }) => (
            <DocumentCard
              data={content}
              docxFile={files.docxFile}
              drive={files.drive}
              onConnectDrive={onConnectDrive}
              onRetryUpload={onRetryUpload}
              showToast={showToast}
            />
          )}
        </RevisableDeliverable>
      )}

      {deliverableFailed && (
        <div className="stream-note stream-note--error" role="alert">
          <div>The requested deliverable could not be validated, so it was not produced.</div>
          {validation.issues?.length > 0 && (
            <ul className="stream-note-list">
              {validation.issues.slice(0, 3).map((issue, i) => <li key={i}>{issue}</li>)}
            </ul>
          )}
          {onRetry && <button className="pitch-link-btn" onClick={onRetry}>Try again</button>}
        </div>
      )}

      {/* Default Q&A Response Card (rendered only when NOT replaced by a deliverable card) */}
      {!hasDeliverable && (
        <div className="response-card">
          {showCardTop && (
            <div className="response-card-top">
              <div className="assistant-head">
                <span className="assistant-avatar" aria-hidden="true"><Icon name="sparkle" /></span>
                <span className="assistant-name">Econz Intelligence</span>
              </div>
              {statusBadge && (
                <div className="status-pill-badge">
                  <span className="badge-dot" />
                  <span>{statusBadge}</span>
                </div>
              )}
            </div>
          )}

          {answerText ? (
            <AnswerBody
              text={answerText}
              final={answerIsFinal}
              animate={answerAnimates}
              onRevealDone={onRevealDone}
            />
          ) : (!loading && !interrupted && (
            <div className="response-fallback-text">
              {displayTitle && <h2 className="response-title">{displayTitle}</h2>}
              {displayBody && <p className="response-body">{stripCitationTags(displayBody)}</p>}
            </div>
          ))}

          {!loading && !interrupted && citedSources.length > 0 && (
            <details className="sources-list">
              <summary>Sources ({citedSources.length})</summary>
              <ul>
                {citedSources.map((s) => (
                  <li key={s.key}><span className="sources-doc">{s.title}</span>{s.section ? <span className="sources-section"> · {s.section}</span> : null}</li>
                ))}
              </ul>
            </details>
          )}

          {!loading && !interrupted && sessionId && turnNumber && (citedSources.length > 0 || Boolean(answerText)) && (
            <ResponseActions
              sessionId={sessionId}
              turnNumber={turnNumber}
              text={stripAllInternalTags(answerText)}
              onRegenerate={showChips ? onRegenerate : undefined}
              onRevise={showChips && onSelectPrompt ? () => onSelectPrompt('Revise this answer: ') : undefined}
            />
          )}

          {/* Material the library has nothing close to: an opt-in way to send it to the team (kept 15 days, then deleted). */}
          {!loading && !interrupted && attachments?.length > 0 && /out of scope|ideas|generated/i.test(statusBadge) && (
            <SendMaterial attachments={attachments} question={originalQuery} />
          )}

          {interrupted && (
            <div className={`stream-note stream-note--${interrupted}`} role={interrupted === 'error' ? 'alert' : 'status'}>
              <div>
                {interrupted === 'cancelled'
                  ? 'Generation stopped. This answer is incomplete.'
                  : (partialText
                    ? 'The response was interrupted and may be incomplete.'
                    : (errorMessage || 'The request failed. Please try again.'))}
              </div>
              {interrupted === 'error' && partialText && errorMessage && <div>{errorMessage}</div>}
              {errorIssues?.length > 0 && (
                <ul className="stream-note-list">
                  {errorIssues.slice(0, 3).map((issue, i) => <li key={i}>{issue}</li>)}
                </ul>
              )}
              {onRetry && <button className="pitch-link-btn" onClick={onRetry}>Retry</button>}
            </div>
          )}
          {offline && onRetry && (
            <div><button className="pitch-link-btn" onClick={onRetry}>Retry</button></div>
          )}
        </div>
      )}
    </div>
  );
}

// ── Turn ──────────────────────────────────────────────────────────────────────
// memo: during streaming only the active turn's props change, so earlier turns (and their
// Markdown parsing) are not re-rendered for every fragment.
export const Turn = memo(function Turn({
  turn,
  turnNumber,
  sessionId,
  onSelectPrompt,
  onConnectDrive,
  onRetryUpload,
  onAnimationDone,
  onPitchHistory,
  onRetryTurn,
  isLatest,
  showToast,
}) {
  const deliverableType = turn.deliverable_type || turn.response?.deliverable_type || 'NONE';
  const deliverable = turn.deliverable || turn.response?.deliverable || null;
  const sourceDocuments = turn.source_documents || turn.response?.source_documents || [];
  const validation = turn.validation || turn.response?.validation || null;
  const drive = turn.drive || turn.response?.drive || null;
  const streamText = turn.stream?.text || '';

  return (
    <div className="turn-container">
      <div className="user-turn-row">
        <div className="user-bubble">{turn.user_query}</div>
      </div>
      {turn.attachments?.length > 0 && (
        <div className="user-attachments" aria-label="Attached files">
          {turn.attachments.map((a, i) => (
            <span key={`${a.name}-${i}`} className="user-attachment" title={a.name}>
              <svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M21.4 11.1l-8.5 8.5a5.5 5.5 0 0 1-7.8-7.8l8.5-8.5a3.7 3.7 0 0 1 5.2 5.2l-8.5 8.5a1.8 1.8 0 0 1-2.6-2.6l7.8-7.8" />
              </svg>
              {a.name}
            </span>
          ))}
        </div>
      )}

      {turn.loading && !streamText ? (
        <ProgressPlaceholder label={turn.stream?.label} />
      ) : (
        <TurnResponse
          response={turn.response}
          deliverableType={deliverableType}
          deliverable={deliverable}
          sourceDocuments={sourceDocuments}
          validation={validation}
          pptxFile={turn.pptx_filename}
          sourceQualityNote={turn.source_quality_note || 'case_study'}
          companyContext={turn.company_context || null}
          retrievalVerdict={turn.retrieval_verdict || 'MATCH'}
          drive={drive}
          loading={Boolean(turn.loading)}
          streamText={streamText}
          animate={Boolean(turn.animate)}
          interrupted={turn.interrupted || null}
          partialText={turn.partialText || ''}
          suggestions={turn.response?.suggestions}
          errorMessage={turn.errorMessage || ''}
          errorIssues={turn.errorIssues || []}
          offline={Boolean(turn.offline)}
          showChips={Boolean(isLatest) && !turn.loading && !turn.interrupted && !turn.offline}
          onRegenerate={onRetryTurn ? () => onRetryTurn(sessionId, turn.id) : undefined}
          onRetry={onRetryTurn && (turn.interrupted || turn.offline || turn.validation?.status === 'FAIL')
            ? () => onRetryTurn(sessionId, turn.id)
            : undefined}
          sessionId={sessionId}
          turnNumber={turnNumber}
          turnId={turn.id}
          originalQuery={turn.user_query}
          attachments={turn.attachments}
          pitchHistory={turn.pitchHistory}
          onPitchHistory={onPitchHistory ? (h) => onPitchHistory(sessionId, turn.id, h) : undefined}
          onRevealDone={onAnimationDone ? () => onAnimationDone(sessionId, turn.id) : undefined}
          onConnectDrive={onConnectDrive}
          onRetryUpload={onRetryUpload}
          onSelectPrompt={onSelectPrompt}
          showToast={showToast}
        />
      )}
    </div>
  );
});

export default Turn;
