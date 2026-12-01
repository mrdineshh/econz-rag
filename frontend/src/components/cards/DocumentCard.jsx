/**
 * src/components/cards/DocumentCard.jsx
 * Executive structured document deliverable viewer.
 *
 * Supports:
 *   - Dynamic structured section rendering from deliverable content
 *   - "Copy Document" (copies all sections formatted in Markdown)
 *   - "Download .md" (downloads the document as a Markdown file)
 */

import { useState } from 'react';
import { stripCitationTags } from '../../lib/helpers.jsx';
import { openDownload, uploadDeliverableToDrive } from '../../lib/api.js';
import { Icon } from '../Icon.jsx';
import { DriveLogo } from '../BrandLogos.jsx';

export function DocumentCard({
  data,
  docxFile,
  drive,
  onConnectDrive,
  onRetryUpload,
  showToast,
}) {
  const [copied, setCopied] = useState(false);
  const [showFull, setShowFull] = useState(false);
  const [retryingDrive, setRetryingDrive] = useState(false);
  const [currentDrive, setCurrentDrive] = useState(drive || data?.drive);

  if (!data) return null;

  const content = data.content || data;
  const docxFilename = docxFile || data?.docx_filename || content?.docx_filename;

  const entries = Object.entries(content).filter(([k, v]) => {
    if (k.startsWith('_')) return false; // internal markers such as _format
    if (k.endsWith('_filename') || k.endsWith('_url')) return false;
    if (typeof v === 'string') return v.trim().length > 0;
    if (Array.isArray(v)) return v.length > 0;
    if (typeof v === 'object' && v !== null) return Object.keys(v).length > 0;
    return false;
  });

  if (entries.length === 0) return null;

  const docTitle = content.document_title || (content.executive_summary
    ? 'Executive Solution & Use Case Document'
    : 'Structured Enterprise Intelligence Document');

  // The chat shows a short description of what was made; the full text lives in the file.
  const isOnePager = content._format === 'one_pager';
  const META_KEYS = new Set(['document_title', 'document_subtitle', 'customer_name', 'business_problem', 'expected_outcomes']);
  const pretty = (k) => k.replace(/_/g, ' ').replace(/^\w/, (c) => c.toUpperCase());
  const summaryText = (() => {
    const src = stripCitationTags(String(content.key_message || content.executive_summary || '')).replace(/\s+/g, ' ').trim();
    if (!src) return '';
    const sentences = src.match(/[^.!?]+[.!?]+/g) || [src];
    let out = '';
    for (const s of sentences) {
      if ((out + s).length > 260) break;
      out += s;
    }
    return (out || src.slice(0, 240)).trim();
  })();
  const sectionChips = isOnePager
    ? [
        'Core value proposition',
        content.solution_components?.length ? `Solution components (${content.solution_components.length})` : null,
        content.implementation_plan?.length ? `Delivery phases (${content.implementation_plan.length})` : null,
        (content.expected_outcomes?.length || content.measurable_outcomes?.length)
          ? `Outcomes (${(content.expected_outcomes || content.measurable_outcomes).length})` : null,
        'Contact',
      ].filter(Boolean)
    : entries
        .filter(([k]) => !META_KEYS.has(k) && !k.includes('subtitle'))
        .map(([k, v]) => (Array.isArray(v) && v.length > 1 ? `${pretty(k)} (${v.length})` : pretty(k)))
        .slice(0, 12);

  const formatValueForExport = (val) => {
    if (typeof val === 'string') return stripCitationTags(val);
    if (Array.isArray(val)) {
      return val.map((item) => {
        if (typeof item === 'string') return `• ${stripCitationTags(item)}`;
        if (typeof item === 'object' && item !== null) {
          if (item.component) return `• **${item.component}**: ${item.what_it_does || ''} (${item.products || ''})`;
          if (item.deliverable) return `• **${item.id || 'D'}: ${item.deliverable}** [Format: ${item.format || ''}, Owner: ${item.owner || ''}]`;
          if (item.phase) return `• **${item.phase}** (${item.timeline || ''}): ${item.activities || ''} [Exit: ${item.exit_criteria || ''}]`;
          if (item.role) return `• **${item.role}**: Econz (${item.econz || ''}) | Client (${item.customer || ''})`;
          if (item.kpi) return `• **${item.kpi}**: Target: ${item.target_measurement || ''} (Baseline: ${item.baseline || ''})`;
          return '• ' + Object.entries(item).map(([k, v]) => `${k}: ${v}`).join(' | ');
        }
        return `• ${item}`;
      }).join('\n');
    }
    if (typeof val === 'object' && val !== null) {
      return Object.entries(val).map(([k, v]) => `• **${k}**: ${v}`).join('\n');
    }
    return String(val);
  };

  const handleCopy = async () => {
    const lines = entries.map(([key, val]) => {
      const sectionHeader = key
        .replace(/_/g, ' ')
        .replace(/\b\w/g, c => c.toUpperCase());
      return `## ${sectionHeader}\n\n${formatValueForExport(val)}`;
    }).join('\n\n');

    try {
      await navigator.clipboard.writeText(`# ${docTitle}\n\n${lines}`);
      setCopied(true);
      setTimeout(() => setCopied(false), 2500);
      if (showToast) showToast('Document copied to clipboard!');
    } catch (e) {
      console.error('Copy failed:', e);
    }
  };

  const handleDownloadDocx = async () => {
    if (docxFilename) {
      try {
        await openDownload(docxFilename);
        if (showToast) showToast('Downloading document (.docx)...');
      } catch (err) {
        if (showToast) showToast('Download failed: ' + err.message);
      }
    } else {
      handleDownloadMd();
    }
  };

  const handleOpenInDrive = () => {
    const link = currentDrive?.web_view_link;
    if (link) {
      window.open(link, '_blank');
      if (showToast) showToast('Opening document in Google Drive...');
    }
  };

  const handleRetryDrive = async () => {
    if (!docxFilename) return;
    setRetryingDrive(true);
    try {
      if (onRetryUpload) {
        const res = await onRetryUpload('DOCUMENT', docxFilename);
        if (res) setCurrentDrive(res);
      } else {
        const res = await uploadDeliverableToDrive({ deliverableType: 'DOCUMENT', filename: docxFilename });
        setCurrentDrive(res);
        if (showToast) showToast('Saved to Google Drive!');
      }
    } catch (err) {
      console.error('Retry drive upload failed:', err);
      if (showToast) showToast('Google Drive upload failed: ' + err.message);
    } finally {
      setRetryingDrive(false);
    }
  };

  const handleDownloadMd = () => {
    const lines = entries.map(([key, val]) => {
      const sectionHeader = key
        .replace(/_/g, ' ')
        .replace(/\b\w/g, c => c.toUpperCase());
      return `## ${sectionHeader}\n\n${formatValueForExport(val)}`;
    }).join('\n\n');

    const fullContent = `# ${docTitle}\n\n${lines}\n`;
    const blob = new Blob([fullContent], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${docTitle.toLowerCase().replace(/[^a-z0-9]+/g, '_')}.md`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    if (showToast) showToast('Document downloaded (.md)!');
  };

  const isDriveSaved = Boolean(currentDrive?.connected && currentDrive?.web_view_link);
  const isDriveError = Boolean(currentDrive?.connected && currentDrive?.error);

  return (
    <div className="document-card">
      <div className="deliv-head">
        <div className="deliv-id">
          <span className="deliv-icon" aria-hidden="true"><Icon name="file" /></span>
          <div>
            <div className="deliv-kind">{isOnePager ? 'One-page brief' : 'Document'}</div>
            <h2 className="deliv-title">{docTitle}</h2>
            {isDriveSaved && <span className="chip chip--ok"><Icon name="check" /> Saved to Google Drive</span>}
          </div>
        </div>

        <div className="deliv-actions">
          {isDriveSaved && (
            <button type="button" className="pitch-btn" onClick={handleOpenInDrive} title="Open document in Google Drive">
              <DriveLogo size={14} /> Open in Drive
            </button>
          )}
          {!isDriveSaved && !isDriveError && onConnectDrive && (
            <button type="button" className="pitch-btn" onClick={onConnectDrive} title="Connect Google Drive to auto-save documents">
              <Icon name="link" /> Connect Google Drive
            </button>
          )}
          {isDriveError && (
            <button type="button" className="pitch-btn" onClick={handleRetryDrive} disabled={retryingDrive} title="Retry saving to Google Drive">
              <Icon name="refresh" /> {retryingDrive ? 'Saving...' : 'Retry Drive Save'}
            </button>
          )}
          <button type="button" className="pitch-btn" onClick={handleCopy} title="Copy document markdown">
            <Icon name={copied ? 'check' : 'copy'} /> {copied ? 'Copied' : 'Copy Document'}
          </button>
          <button type="button" className="pitch-btn" onClick={handleDownloadMd} title="Download document as Markdown">
            <Icon name="download" /> .md
          </button>
          <button type="button" className="pitch-btn pitch-btn--primary" onClick={handleDownloadDocx} title="Download formatted Word document (.docx)">
            <Icon name="download" /> Download .docx
          </button>
        </div>
      </div>

      {isDriveError && (
        <div className="deliv-alert">
          <span><Icon name="alert" /> Document generated, but it could not be saved to Google Drive.</span>
          <button type="button" className="pitch-link-btn" onClick={handleRetryDrive}>Retry now</button>
        </div>
      )}

      {/* Brief summary: what was created and what it contains */}
      {summaryText && <p className="deliv-note">{summaryText}</p>}
      <div className="deliv-sub">{isOnePager ? 'One-page brief includes' : 'Document includes'}</div>
      <div className="deliv-chips">
        {sectionChips.map((label) => <span key={label}>{label}</span>)}
      </div>
      <div>
        <button type="button" className="pitch-link-btn" onClick={() => setShowFull((v) => !v)} aria-expanded={showFull}>
          {showFull ? 'Hide full content' : 'View full content'}
        </button>
      </div>

      {/* Document sections (folded until asked for) */}
      {showFull && (
        <div className="deliv-sections">
          {entries.map(([key, val]) => (
            <section key={key} className="deliv-section">
              <h3>{key.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase())}</h3>
              {typeof val === 'string' ? (
                <p>{stripCitationTags(val)}</p>
              ) : Array.isArray(val) ? (
                <div className="deliv-stack">
                  {val.map((item, itemIdx) => {
                    if (typeof item === 'string') return <ul key={itemIdx}><li>{stripCitationTags(item)}</li></ul>;
                    if (typeof item !== 'object' || item === null) return null;
                    return (
                      <div key={itemIdx} className="deliv-item">
                        {item.component && <strong>{item.component} <small>({item.products})</small></strong>}
                        {item.what_it_does && <span>{item.what_it_does}</span>}
                        {item.deliverable && (
                          <span><strong>{item.id ? `${item.id}: ` : ''}{item.deliverable}</strong> <small>[{item.format} • Owner: {item.owner}]</small></span>
                        )}
                        {item.phase && (
                          <>
                            <strong>{item.phase} <small>({item.timeline})</small></strong>
                            <span>{item.activities}</span>
                            {item.exit_criteria && <small>Exit Criteria: {item.exit_criteria}</small>}
                          </>
                        )}
                        {item.role && <span><strong>{item.role}:</strong> Econz ({item.econz}) | Client ({item.customer})</span>}
                        {item.kpi && <span><strong>{item.kpi}:</strong> {item.target_measurement} <small>(Baseline: {item.baseline})</small></span>}
                      </div>
                    );
                  })}
                </div>
              ) : typeof val === 'object' && val !== null ? (
                <div className="deliv-stack">
                  {Object.entries(val).map(([k, v]) => (
                    <div key={k} className="deliv-item"><span><strong>{pretty(k)}:</strong> {String(v)}</span></div>
                  ))}
                </div>
              ) : null}
            </section>
          ))}
        </div>
      )}
    </div>
  );
}

export default DocumentCard;
