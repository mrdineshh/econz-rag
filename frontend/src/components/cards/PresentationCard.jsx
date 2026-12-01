/**
 * src/components/cards/PresentationCard.jsx
 *
 * Compact presentation artifact card (same frame as the email and document cards).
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
import { DriveLogo } from '../BrandLogos.jsx';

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
        await exportPPTX(slides, deckTitle || 'Repository_AI_Presentation');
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
    <div className="presentation-card">
      <div className="deliv-head">
        <div className="deliv-id">
          <span className="deliv-icon" aria-hidden="true"><Icon name="deck" /></span>
          <div>
            <div className="deliv-kind">Presentation Deck</div>
            {(topic || deckTitle) && <div className="deliv-title">{topic || deckTitle}</div>}
            {slideCount > 0 && <div className="deliv-note">{slideCount}-slide presentation generated successfully.</div>}
          </div>
        </div>

        <div className="deliv-actions">
          {isDriveSaved && <span className="chip chip--ok"><Icon name="check" /> Saved to Google Drive</span>}
          {isDriveError && <span className="chip chip--bad"><Icon name="alert" /> Drive save failed</span>}
          <button
            type="button" className="pitch-btn" onClick={handleDriveAction} disabled={savingDrive} aria-label="Open in Google Drive"
            title={isDriveSaved ? 'Open in Google Drive' : (savingDrive ? 'Saving...' : 'Save to Google Drive')}
            id={isDriveSaved ? 'presentation-open-drive-btn' : 'presentation-save-drive-btn'}
          >
            {savingDrive ? <span className="ingest-spin" aria-hidden="true" /> : <DriveLogo size={18} />}
          </button>
          <button
            type="button" className="pitch-btn pitch-btn--primary" onClick={handleDownload} disabled={downloading}
            title="Download PowerPoint file" id="presentation-download-btn"
          >
            <Icon name="download" /> {downloading ? 'Downloading...' : 'Download .pptx'}
          </button>
        </div>
      </div>
    </div>
  );
}

export default PresentationCard;
