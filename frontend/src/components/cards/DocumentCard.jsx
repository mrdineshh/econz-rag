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
        if (showToast) showToast('Downloading template-generated document (.docx)...');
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
    <div className="document-card" style={{
      background: 'var(--surface)',
      border: '1px solid var(--border)',
      borderRadius: 'var(--radius-xl)',
      padding: '24px',
      boxShadow: 'var(--shadow-md)',
      marginTop: 12,
    }}>
      {/* Document Header */}
      <div style={{
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
        borderBottom: '1px solid var(--border)',
        paddingBottom: 14,
        marginBottom: 20,
        flexWrap: 'wrap',
        gap: 12,
      }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap', marginBottom: 6 }}>
            <span style={{
              fontSize: '0.75rem',
              fontWeight: 700,
              textTransform: 'uppercase',
              letterSpacing: '0.05em',
              padding: '4px 10px',
              borderRadius: 'var(--radius-sm)',
              background: 'var(--accent-subtle)',
              color: 'var(--accent)',
              display: 'inline-block',
            }}>
              <Icon name="file" /> Structured Document Deliverable
            </span>

            {isDriveSaved && (
              <span style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                fontSize: '0.78rem',
                fontWeight: 600,
                color: 'var(--success-text)',
                background: 'var(--success-bg)',
                border: '1px solid var(--success-border)',
                padding: '3px 10px',
                borderRadius: 'var(--radius-sm)',
              }}>
                <span><Icon name="check" /> </span>
                <span>Saved to Google Drive</span>
              </span>
            )}
          </div>

          <h2 style={{
            fontSize: '1.25rem',
            fontWeight: 700,
            margin: '4px 0 0 0',
            color: 'var(--text-primary)',
          }}>
            {docTitle}
          </h2>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
          {isDriveSaved && (
            <button
              onClick={handleOpenInDrive}
              style={{
                background: 'var(--bg-card)',
                color: 'var(--text-primary)',
                border: '1px solid var(--border)',
                borderRadius: 'var(--radius-full)',
                padding: '6px 12px',
                fontSize: '0.82rem',
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                fontWeight: 600,
                boxShadow: 'var(--shadow-sm)',
              }}
              title="Open document in Google Drive"
            >
              <svg width="14" height="14" viewBox="0 0 87.3 78" fill="none">
                <path d="m6.6 66.85 3.85 6.65c.8 1.4 1.95 2.5 3.3 3.3l13.75-23.8H0c0 1.55.4 3.1 1.2 4.5z" fill="#0066DA"/>
                <path d="m43.65 25-13.75-23.8c-1.35.8-2.5 1.9-3.3 3.3l-25.4 44h27.5z" fill="#00AC47"/>
                <path d="m73.55 76.8c1.35-.8 2.5-1.9 3.3-3.3l1.6-2.75 7.65-13.25c.8-1.4 1.2-2.95 1.2-4.5H59.8l6.05 10.5z" fill="#EA4335"/>
                <path d="M43.65 25 57.4 1.2C56.05.4 54.5 0 52.95 0H34.35c-1.55 0-3.1.4-4.45 1.2z" fill="#00832D"/>
                <path d="m59.8 53H27.5L13.75 76.8c1.35.8 2.9 1.2 4.45 1.2h50.9c1.55 0 3.1-.4 4.45-1.2z" fill="#2684FC"/>
                <path d="m73.4 26.5-12.7-22c-.8-1.4-1.95-2.5-3.3-3.3L43.65 25l16.15 28h27.5c0-1.55-.4-3.1-1.2-4.5z" fill="#FFBA00"/>
              </svg>
              <span>Open in Drive</span>
            </button>
          )}

          {!isDriveSaved && !isDriveError && onConnectDrive && (
            <button
              onClick={onConnectDrive}
              style={{
                background: 'var(--bg-card-alt)',
                color: 'var(--text-secondary)',
                border: '1px solid var(--border)',
                borderRadius: 'var(--radius-full)',
                padding: '6px 12px',
                fontSize: '0.82rem',
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                fontWeight: 500,
              }}
              title="Connect Google Drive to auto-save documents"
            >
              <span><Icon name="link" /> </span>
              <span>Connect Google Drive</span>
            </button>
          )}

          {isDriveError && (
            <button
              onClick={handleRetryDrive}
              disabled={retryingDrive}
              style={{
                background: 'var(--warning-bg)',
                color: 'var(--warning-text)',
                border: '1px solid var(--warning-border)',
                borderRadius: 'var(--radius-full)',
                padding: '6px 12px',
                fontSize: '0.82rem',
                cursor: retryingDrive ? 'not-allowed' : 'pointer',
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                fontWeight: 500,
              }}
              title="Retry saving to Google Drive"
            >
              <span><Icon name="refresh" /> </span>
              <span>{retryingDrive ? 'Saving...' : 'Retry Drive Save'}</span>
            </button>
          )}

          <button
            onClick={handleCopy}
            style={{
              background: 'var(--surface-hover)',
              border: '1px solid var(--border)',
              borderRadius: 'var(--radius-full)',
              padding: '6px 12px',
              fontSize: '0.82rem',
              cursor: 'pointer',
              display: 'flex',
              alignItems: 'center',
              gap: 6,
              fontWeight: 500,
            }}
            title="Copy document markdown"
          >
            <span><Icon name={copied ? 'check' : 'copy'} /></span>
            <span>{copied ? 'Copied' : 'Copy Document'}</span>
          </button>

          <button
            onClick={handleDownloadDocx}
            style={{
              background: 'var(--accent)',
              color: 'var(--text-inverted)',
              border: 'none',
              borderRadius: 'var(--radius-full)',
              padding: '6px 12px',
              fontSize: '0.82rem',
              cursor: 'pointer',
              display: 'flex',
              alignItems: 'center',
              gap: 6,
              fontWeight: 600,
            }}
            title="Download formatted Word document (.docx)"
          >
            <span><Icon name="download" /> </span>
            <span>Download .docx</span>
          </button>

          <button
            onClick={handleDownloadMd}
            style={{
              background: 'var(--surface-hover)',
              border: '1px solid var(--border)',
              borderRadius: 'var(--radius-full)',
              padding: '6px 12px',
              fontSize: '0.82rem',
              cursor: 'pointer',
              display: 'flex',
              alignItems: 'center',
              gap: 6,
              fontWeight: 500,
            }}
            title="Download document as Markdown"
          >
            <span><Icon name="download" /> </span>
            <span>.md</span>
          </button>
        </div>
      </div>

      {isDriveError && (
        <div style={{
          background: 'var(--error-bg)',
          border: '1px solid var(--error-border)',
          borderRadius: 'var(--radius-sm)',
          padding: '8px 12px',
          marginBottom: 14,
          fontSize: '0.82rem',
          color: 'var(--error-text)',
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
        }}>
          <span><Icon name="alert" /> Document generated, but it could not be saved to Google Drive.</span>
          <button
            onClick={handleRetryDrive}
            style={{
              background: 'transparent',
              border: 'none',
              color: 'var(--error-text)',
              textDecoration: 'underline',
              cursor: 'pointer',
              fontWeight: 600,
              fontSize: '0.82rem',
            }}
          >
            Retry now
          </button>
        </div>
      )}

      {/* Brief summary: what was created and what it contains */}
      <div style={{ marginBottom: 14 }}>
        {summaryText && (
          <p style={{ margin: '0 0 10px 0', fontSize: '0.92rem', lineHeight: 1.6, color: 'var(--text-primary)' }}>
            {summaryText}
          </p>
        )}
        <div style={{ fontSize: '0.78rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.04em', color: 'var(--text-secondary)', marginBottom: 6 }}>
          {isOnePager ? 'One-page brief includes' : 'Document includes'}
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          {sectionChips.map((label) => (
            <span key={label} style={{
              fontSize: '0.8rem', padding: '3px 10px', borderRadius: 'var(--radius-full)',
              background: 'var(--surface-subtle)', border: '1px solid var(--border)', color: 'var(--text-secondary)',
            }}>{label}</span>
          ))}
        </div>
        <button
          type="button"
          onClick={() => setShowFull((v) => !v)}
          aria-expanded={showFull}
          style={{ marginTop: 12, background: 'none', border: 'none', padding: 0, cursor: 'pointer', color: 'var(--accent)', fontWeight: 600, fontSize: '0.84rem' }}
        >
          {showFull ? 'Hide full content' : 'View full content'}
        </button>
      </div>

      {/* Document Sections (collapsed by default) */}
      {showFull && <div style={{
        display: 'flex',
        flexDirection: 'column',
        gap: 18,
      }}>
        {entries.map(([key, val], idx) => {
          const sectionHeader = key
            .replace(/_/g, ' ')
            .replace(/\b\w/g, c => c.toUpperCase());

          const isHighlight = key.includes('summary') || key.includes('impact') || key.includes('key_message');

          return (
            <div
              key={idx}
              style={{
                background: isHighlight ? 'var(--surface-subtle)' : 'var(--surface)',
                border: '1px solid var(--border)',
                borderRadius: 'var(--radius-sm)',
                padding: '16px 20px',
              }}
            >
              <h3 style={{
                fontSize: '0.92rem',
                fontWeight: 700,
                textTransform: 'uppercase',
                letterSpacing: '0.04em',
                color: isHighlight ? 'var(--accent)' : 'var(--text-secondary)',
                margin: '0 0 10px 0',
              }}>
                {sectionHeader}
              </h3>

              {typeof val === 'string' ? (
                <p style={{
                  fontSize: '0.9rem',
                  color: 'var(--text-primary)',
                  lineHeight: 1.6,
                  margin: 0,
                  whiteSpace: 'pre-line',
                }}>
                  {stripCitationTags(val)}
                </p>
              ) : Array.isArray(val) ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  {val.map((item, itemIdx) => {
                    if (typeof item === 'string') {
                      return (
                        <div key={itemIdx} style={{ display: 'flex', alignItems: 'flex-start', gap: 8 }}>
                          <span style={{ color: 'var(--accent)', fontWeight: 700 }}>•</span>
                          <span style={{ fontSize: '0.9rem', color: 'var(--text-primary)', lineHeight: 1.5 }}>
                            {stripCitationTags(item)}
                          </span>
                        </div>
                      );
                    }
                    if (typeof item === 'object' && item !== null) {
                      return (
                        <div key={itemIdx} style={{
                          background: 'var(--surface-hover)',
                          border: '1px solid var(--border)',
                          borderRadius: 'var(--radius-sm)',
                          padding: '10px 14px',
                          display: 'flex',
                          flexDirection: 'column',
                          gap: 4,
                        }}>
                          {item.component && (
                            <div style={{ fontWeight: 700, fontSize: '0.92rem', color: 'var(--text-primary)' }}>
                              {item.component} <span style={{ fontWeight: 500, fontSize: '0.8rem', color: 'var(--text-muted)' }}>({item.products})</span>
                            </div>
                          )}
                          {item.what_it_does && (
                            <div style={{ fontSize: '0.86rem', color: 'var(--text-secondary)', lineHeight: 1.4 }}>
                              {item.what_it_does}
                            </div>
                          )}
                          {item.deliverable && (
                            <div>
                              <span style={{ fontWeight: 700, fontSize: '0.88rem' }}>{item.id ? `${item.id}: ` : ''}{item.deliverable}</span>
                              <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginLeft: 8 }}>[{item.format} • Owner: {item.owner}]</span>
                            </div>
                          )}
                          {item.phase && (
                            <div>
                              <div style={{ fontWeight: 700, fontSize: '0.9rem' }}>{item.phase} <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>({item.timeline})</span></div>
                              <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginTop: 2 }}>{item.activities}</div>
                              {item.exit_criteria && (
                                <div style={{ fontSize: '0.8rem', color: 'var(--success-text)', fontWeight: 600, marginTop: 2 }}>Exit Criteria: {item.exit_criteria}</div>
                              )}
                            </div>
                          )}
                          {item.role && (
                            <div style={{ fontSize: '0.86rem' }}>
                              <strong style={{ color: 'var(--text-primary)' }}>{item.role}:</strong> Econz ({item.econz}) | Client ({item.customer})
                            </div>
                          )}
                          {item.kpi && (
                            <div style={{ fontSize: '0.86rem' }}>
                              <strong style={{ color: 'var(--text-primary)' }}>{item.kpi}:</strong> {item.target_measurement} <span style={{ color: 'var(--text-muted)', fontSize: '0.8rem' }}>(Baseline: {item.baseline})</span>
                            </div>
                          )}
                        </div>
                      );
                    }
                    return null;
                  })}
                </div>
              ) : typeof val === 'object' && val !== null ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  {Object.entries(val).map(([k, v], vIdx) => (
                    <div key={vIdx} style={{ fontSize: '0.88rem' }}>
                      <strong style={{ textTransform: 'capitalize' }}>{k.replace(/_/g, ' ')}:</strong> {String(v)}
                    </div>
                  ))}
                </div>
              ) : null}
            </div>
          );
        })}
      </div>}
    </div>
  );
}

export default DocumentCard;
