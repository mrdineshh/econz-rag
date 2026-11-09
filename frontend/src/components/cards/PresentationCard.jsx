/**
 * src/components/cards/PresentationCard.jsx
 *
 * Compact presentation artifact card.
 * Displays: dynamic industry/topic/slide count from the generated deck.
 * Actions: Google Drive icon button (save or open) + Download .pptx
 * No slide preview, no navigation, no Copy Deck.
 *
 * All values derived from props — nothing hardcoded.
 */

import { useState } from 'react';
import { exportPPTX } from '../../lib/pptx.js';
import { openDownload, uploadDeliverableToDrive } from '../../lib/api.js';
import { Icon } from '../Icon.jsx';

// Official Google Drive SVG icon — no external CDN, no emoji fallback
function GoogleDriveIcon({ size = 20 }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 87.3 78"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      focusable="false"
    >
      <path d="m6.6 66.85 3.85 6.65c.8 1.4 1.95 2.5 3.3 3.3l13.75-23.8h-27.5c0 1.55.4 3.1 1.2 4.5z" fill="#0066da"/>
      <path d="m43.65 25-13.75-23.8c-1.35.8-2.5 1.9-3.3 3.3l-25.4 44a9.06 9.06 0 0 0 -1.2 4.5h27.5z" fill="#00ac47"/>
      <path d="m73.55 76.8c1.35-.8 2.5-1.9 3.3-3.3l1.6-2.75 7.65-13.25c.8-1.4 1.2-2.95 1.2-4.5h-27.502l5.852 11.5z" fill="#ea4335"/>
      <path d="m43.65 25 13.75-23.8c-1.35-.8-2.9-1.2-4.5-1.2h-18.5c-1.6 0-3.15.45-4.5 1.2z" fill="#00832d"/>
      <path d="m59.8 53h-32.3l-13.75 23.8c1.35.8 2.9 1.2 4.5 1.2h50.8c1.6 0 3.15-.45 4.5-1.2z" fill="#2684fc"/>
      <path d="m73.4 26.5-12.7-22c-.8-1.4-1.95-2.5-3.3-3.3l-13.75 23.8 16.15 28h27.45c0-1.55-.4-3.1-1.2-4.5z" fill="#ffba00"/>
    </svg>
  );
}

export function PresentationCard({
  data,
  pptxFile,
  drive,
  onConnectDrive,
  onRetryUpload,
  showToast,
}) {
  const [downloading, setDownloading] = useState(false);
  const [savingDrive, setSavingDrive] = useState(false);
  const [currentDrive, setCurrentDrive] = useState(drive || data?.drive);

  if (!data) return null;

  // ── Derive all display values from props (zero hardcoding) ──────────────────
  const content      = data.content || data;
  const slides       = Array.isArray(content.slides) ? content.slides : [];
  const slideCount   = slides.length;
  const titleSlide   = slides[0] || {};

  // Topic/industry derived from the title slide fields populated by the LLM
  const deckTitle    = titleSlide.title || content?.title || '';
  const topic        = titleSlide.customer_or_topic || titleSlide.subtitle || content?.subtitle || '';
  const pptxFilename = pptxFile || data?.pptx_filename || content?.pptx_filename;

  // Drive state
  const isDriveSaved = Boolean(currentDrive?.connected && currentDrive?.web_view_link);
  const isDriveError = Boolean(currentDrive?.connected && currentDrive?.error);
  const driveLink    = currentDrive?.web_view_link || null;

  // ── Handlers ────────────────────────────────────────────────────────────────

  const handleDownload = async () => {
    setDownloading(true);
    try {
      if (pptxFilename) {
        await openDownload(pptxFilename);
        if (showToast) showToast('Downloading presentation (.pptx)...');
      } else {
        await exportPPTX(slides, deckTitle || 'Econz_Presentation');
        if (showToast) showToast('Presentation downloaded (.pptx)!');
      }
    } catch (err) {
      console.error('PPTX download error:', err);
      if (showToast) showToast('Download failed: ' + err.message);
    } finally {
      setDownloading(false);
    }
  };

  const handleDriveAction = async () => {
    if (isDriveSaved && driveLink) {
      window.open(driveLink, '_blank');
      if (showToast) showToast('Opening in Google Drive...');
      return;
    }
    // Not yet saved — trigger save
    if (!pptxFilename) {
      if (showToast) showToast('No file available to save.');
      return;
    }
    setSavingDrive(true);
    try {
      let result;
      if (onRetryUpload) {
        result = await onRetryUpload('PRESENTATION', pptxFilename);
      } else {
        result = await uploadDeliverableToDrive({
          deliverableType: 'PRESENTATION',
          filename: pptxFilename,
        });
      }
      if (result) {
        setCurrentDrive(result);
        if (showToast) showToast('Saved to Google Drive!');
      }
    } catch (err) {
      console.error('Drive action failed:', err);
      if (showToast) showToast('Google Drive failed: ' + err.message);
    } finally {
      setSavingDrive(false);
    }
  };

  // ── Render ───────────────────────────────────────────────────────────────────
  return (
    <div style={{
      background: 'var(--surface)',
      border: '1px solid var(--border)',
      borderRadius: 'var(--radius-xl)',
      padding: '20px 24px',
      boxShadow: 'var(--shadow-sm)',
      marginTop: 12,
    }}>

      {/* ── Row 1: label + Drive saved status ── */}
      <div style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        flexWrap: 'wrap',
        gap: 8,
        marginBottom: 12,
      }}>
        <span style={{
          fontSize: '0.7rem',
          fontWeight: 700,
          textTransform: 'uppercase',
          letterSpacing: '0.06em',
          color: 'var(--text-secondary)',
          background: 'var(--surface-subtle)',
          border: '1px solid var(--border)',
          borderRadius: 'var(--radius-sm)',
          padding: '2px 8px',
        }}>
          Presentation Deck
        </span>

        {isDriveSaved && (
          <span style={{
            display: 'flex',
            alignItems: 'center',
            gap: 5,
            fontSize: '0.78rem',
            fontWeight: 600,
            color: 'var(--success-text)',
          }}>
            <svg width="13" height="13" viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
              <path fillRule="evenodd" d="M16.707 5.293a1 1 0 010 1.414l-8 8a1 1 0 01-1.414 0l-4-4a1 1 0 011.414-1.414L8 12.586l7.293-7.293a1 1 0 011.414 0z" clipRule="evenodd"/>
            </svg>
            Saved to Google Drive
          </span>
        )}

        {isDriveError && (
          <span style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--error-text)' }}>
            <Icon name="alert" /> Drive save failed
          </span>
        )}
      </div>

      {/* ── Row 2: dynamic topic + slide count ── */}
      {(topic || deckTitle || slideCount > 0) && (
        <div style={{ marginBottom: 16 }}>
          {topic && (
            <div style={{
              fontSize: '0.88rem',
              fontWeight: 600,
              color: 'var(--text-primary)',
              marginBottom: 3,
            }}>
              {topic}
            </div>
          )}
          {slideCount > 0 && (
            <div style={{
              fontSize: '0.82rem',
              color: 'var(--text-secondary)',
            }}>
              {slideCount}-slide presentation generated successfully.
            </div>
          )}
        </div>
      )}

      {/* ── Row 3: Actions ── */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>

        {/* Google Drive icon button */}
        <button
          onClick={handleDriveAction}
          disabled={savingDrive}
          aria-label="Open in Google Drive"
          title={isDriveSaved ? 'Open in Google Drive' : (savingDrive ? 'Saving...' : 'Save to Google Drive')}
          id={isDriveSaved ? 'presentation-open-drive-btn' : 'presentation-save-drive-btn'}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            justifyContent: 'center',
            width: 38,
            height: 38,
            borderRadius: 'var(--radius-full)',
            background: 'var(--surface)',
            border: '1px solid var(--border)',
            cursor: savingDrive ? 'wait' : 'pointer',
            opacity: savingDrive ? 0.6 : 1,
            transition: 'opacity 0.15s ease, border-color 0.15s ease',
            flexShrink: 0,
          }}
        >
          {savingDrive ? (
            /* Spinner while saving */
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" style={{ animation: 'spin 1s linear infinite', color: 'var(--text-secondary)' }}>
              <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/>
            </svg>
          ) : (
            <GoogleDriveIcon size={20} />
          )}
        </button>

        {/* Download .pptx */}
        <button
          onClick={handleDownload}
          disabled={downloading}
          title="Download PowerPoint file"
          id="presentation-download-btn"
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 7,
            borderRadius: 'var(--radius-full)',
            padding: '8px 16px',
            fontSize: '0.85rem',
            fontWeight: 600,
            cursor: downloading ? 'not-allowed' : 'pointer',
            background: 'var(--accent)',
            color: 'var(--text-inverted)',
            border: 'none',
            opacity: downloading ? 0.6 : 1,
            transition: 'opacity 0.15s ease',
          }}
        >
          <svg width="15" height="15" viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
            <path fillRule="evenodd" d="M3 17a1 1 0 011-1h12a1 1 0 110 2H4a1 1 0 01-1-1zm3.293-7.707a1 1 0 011.414 0L9 10.586V3a1 1 0 112 0v7.586l1.293-1.293a1 1 0 111.414 1.414l-3 3a1 1 0 01-1.414 0l-3-3a1 1 0 010-1.414z" clipRule="evenodd"/>
          </svg>
          <span>{downloading ? 'Downloading...' : 'Download .pptx'}</span>
        </button>

      </div>

    </div>
  );
}

export default PresentationCard;
