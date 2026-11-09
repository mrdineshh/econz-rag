/**
 * src/components/cards/OneSlideCard.jsx
 * Executive one-slide use case card.
 *
 * Displays:
 *   - Use case category badge
 *   - Executive Title & Subtitle
 *   - TODAY: MANUAL & FRAGMENTED (Current state pain points)
 *   - HOW THE AGENT WORKS (Exactly 4 numbered workflow steps)
 *   - DEEPER INSIGHTS UNLOCKED (Strategic insights)
 *   - POTENTIAL IMPACT (Grounded business outcomes)
 */

import { useState } from 'react';
import { stripCitationTags } from '../../lib/helpers.jsx';
import { exportPPTX } from '../../lib/pptx.js';
import { openDownload, uploadDeliverableToDrive } from '../../lib/api.js';
import { Icon } from '../Icon.jsx';

export function OneSlideCard({
  data,
  pptxFile,
  drive,
  onConnectDrive,
  onRetryUpload,
  showToast,
}) {
  const [copied, setCopied] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const [retryingDrive, setRetryingDrive] = useState(false);
  const [currentDrive, setCurrentDrive] = useState(drive || data?.drive);

  if (!data) return null;

  const content = data.content || data;
  const pptxFilename = pptxFile || data?.pptx_filename || content?.pptx_filename;
  const category = content.use_case_category || 'Enterprise AI Solution';
  const title = content.executive_title || content.title || 'Executive Use Case';
  const subtitle = content.subtitle || '';
  const today = content.today_section || content.today || '';
  const howItWorks = Array.isArray(content.how_it_works) ? content.how_it_works : [];
  const deeperInsights = Array.isArray(content.deeper_insights) ? content.deeper_insights : [];
  const potentialImpact = Array.isArray(content.potential_impact) ? content.potential_impact : [];

  const handleCopy = async () => {
    const lines = [
      `=== ${category.toUpperCase()} ===`,
      title,
      subtitle ? `(${subtitle})` : '',
      '',
      '--- TODAY: MANUAL & FRAGMENTED ---',
      today,
      '',
      '--- HOW THE AGENT WORKS ---',
      ...howItWorks.map((s, idx) => `Step ${s.step || idx + 1}: ${s.title}\n${s.description}`),
      '',
      '--- DEEPER INSIGHTS UNLOCKED ---',
      ...deeperInsights.map((i) => `• ${i}`),
      '',
      '--- POTENTIAL IMPACT ---',
      ...potentialImpact.map((p) => `• ${p}`),
    ].filter(Boolean).join('\n');

    try {
      await navigator.clipboard.writeText(lines);
      setCopied(true);
      setTimeout(() => setCopied(false), 2500);
      if (showToast) showToast('One-slide summary copied to clipboard!');
    } catch (e) {
      console.error('Copy failed:', e);
    }
  };

  const handleDownload = async () => {
    try {
      setDownloading(true);
      if (pptxFilename) {
        await openDownload(pptxFilename);
        if (showToast) showToast('Downloading template-generated slide (.pptx)...');
      } else {
        const slideData = {
          category,
          title,
          subtitle,
          currentStateHeading: 'TODAY: MANUAL & FRAGMENTED',
          currentStateBullets: [typeof today === 'string' ? today : JSON.stringify(today)],
          deeperInsightsHeading: 'DEEPER INSIGHTS UNLOCKED',
          deeperInsightsBullets: deeperInsights,
          agentWorkflow: howItWorks.map((s, idx) => ({
            step: `0${s.step || idx + 1}`,
            title: s.title || `Phase ${idx + 1}`,
            description: s.description || '',
          })),
          impactDescription: potentialImpact.join(' · '),
          capabilities: potentialImpact,
          evidenceFootnote: 'Grounded in enterprise case studies & technical documentation',
        };
        await exportPPTX([{ type: 'single_use_case', data: slideData }], title);
        if (showToast) showToast('One-slide presentation downloaded (.pptx)!');
      }
    } catch (err) {
      console.error('PPTX export error:', err);
      if (showToast) showToast('PPTX export failed: ' + err.message);
    } finally {
      setDownloading(false);
    }
  };

  const handleOpenInDrive = () => {
    const link = currentDrive?.web_view_link;
    if (link) {
      window.open(link, '_blank');
      if (showToast) showToast('Opening one-slide presentation in Google Drive...');
    }
  };

  const handleRetryDrive = async () => {
    if (!pptxFilename) return;
    setRetryingDrive(true);
    try {
      if (onRetryUpload) {
        const res = await onRetryUpload('ONE_SLIDE', pptxFilename);
        if (res) setCurrentDrive(res);
      } else {
        const res = await uploadDeliverableToDrive({ deliverableType: 'ONE_SLIDE', filename: pptxFilename });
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

  const isDriveSaved = Boolean(currentDrive?.connected && currentDrive?.web_view_link);
  const isDriveError = Boolean(currentDrive?.connected && currentDrive?.error);

  return (
    <div className="one-slide-card" style={{
      background: 'var(--surface)',
      border: '1px solid var(--border)',
      borderRadius: 'var(--radius-xl)',
      padding: '24px',
      boxShadow: 'var(--shadow-md)',
      marginTop: 12,
    }}>
      {/* Top Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 16, flexWrap: 'wrap', gap: 12 }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap', marginBottom: 6 }}>
            <span style={{
              display: 'inline-block',
              fontSize: '0.75rem',
              fontWeight: 700,
              textTransform: 'uppercase',
              letterSpacing: '0.05em',
              padding: '3px 10px',
              borderRadius: 'var(--radius-sm)',
              background: 'var(--accent-subtle)',
              color: 'var(--accent)',
            }}>
              {category}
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

          <h2 style={{ fontSize: '1.35rem', fontWeight: 700, margin: '4px 0 6px 0', color: 'var(--text-primary)' }}>
            {stripCitationTags(title)}
          </h2>
          {subtitle && (
            <p style={{ fontSize: '0.92rem', color: 'var(--text-secondary)', margin: 0 }}>
              {stripCitationTags(subtitle)}
            </p>
          )}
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
              title="Open presentation slide in Google Drive"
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
              title="Connect Google Drive to auto-save slides"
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
            title="Copy Slide Text"
          >
            <span><Icon name={copied ? 'check' : 'copy'} /></span>
            <span>{copied ? 'Copied!' : 'Copy Slide'}</span>
          </button>

          <button
            onClick={handleDownload}
            disabled={downloading}
            style={{
              background: 'var(--accent)',
              color: 'var(--text-inverted)',
              border: 'none',
              borderRadius: 'var(--radius-full)',
              padding: '6px 14px',
              fontSize: '0.82rem',
              cursor: downloading ? 'not-allowed' : 'pointer',
              display: 'flex',
              alignItems: 'center',
              gap: 6,
              fontWeight: 600,
              opacity: downloading ? 0.7 : 1,
            }}
            title="Download PowerPoint slide"
          >
            <span><Icon name="download" /> </span>
            <span>{downloading ? 'Exporting...' : 'Download .pptx'}</span>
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
          <span><Icon name="alert" /> Presentation generated, but it could not be saved to Google Drive.</span>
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

      {/* TODAY: MANUAL & FRAGMENTED */}
      {today && (
        <div style={{
          background: 'var(--surface-warning-subtle)',
          borderLeft: '4px solid var(--warning)',
          padding: '12px 16px',
          borderRadius: '0 14px 14px 0',
          marginBottom: 20,
        }}>
          <div style={{ fontSize: '0.78rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--warning-text)', marginBottom: 4 }}>
            Today: Manual & Fragmented
          </div>
          <div style={{ fontSize: '0.9rem', color: 'var(--text-primary)', lineHeight: 1.5 }}>
            {stripCitationTags(typeof today === 'string' ? today : JSON.stringify(today))}
          </div>
        </div>
      )}

      {/* HOW THE AGENT WORKS (4 Steps Grid) */}
      {howItWorks.length > 0 && (
        <div style={{ marginBottom: 20 }}>
          <div style={{ fontSize: '0.8rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--text-secondary)', marginBottom: 10, letterSpacing: '0.04em' }}>
            How the Agent Works
          </div>
          <div style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
            gap: 12,
          }}>
            {howItWorks.map((step, idx) => (
              <div key={idx} style={{
                background: 'var(--surface-subtle)',
                border: '1px solid var(--border)',
                borderRadius: 'var(--radius-sm)',
                padding: '12px 14px',
                display: 'flex',
                flexDirection: 'column',
              }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 6 }}>
                  <span style={{
                    width: 22,
                    height: 22,
                    borderRadius: 'var(--radius-xl)',
                    background: 'var(--accent)',
                    color: 'var(--text-inverted)',
                    fontSize: '0.75rem',
                    fontWeight: 700,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                  }}>
                    {step.step || idx + 1}
                  </span>
                  <span style={{ fontWeight: 600, fontSize: '0.88rem', color: 'var(--text-primary)' }}>
                    {stripCitationTags(step.title || `Phase ${idx + 1}`)}
                  </span>
                </div>
                <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', margin: 0, lineHeight: 1.45 }}>
                  {stripCitationTags(step.description || '')}
                </p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* 2-Column: Deeper Insights & Potential Impact */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
        gap: 16,
      }}>
        {deeperInsights.length > 0 && (
          <div style={{
            background: 'var(--surface-subtle)',
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius-sm)',
            padding: '14px 16px',
          }}>
            <div style={{ fontSize: '0.78rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--accent)', marginBottom: 8 }}>
              <Icon name="bulb" /> Deeper Insights Unlocked
            </div>
            <ul style={{ margin: 0, paddingLeft: 18, fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
              {deeperInsights.map((insight, idx) => (
                <li key={idx} style={{ marginBottom: 4 }}>
                  {stripCitationTags(insight)}
                </li>
              ))}
            </ul>
          </div>
        )}

        {potentialImpact.length > 0 && (
          <div style={{
            background: 'var(--surface-subtle)',
            border: '1px solid var(--success-border)',
            borderRadius: 'var(--radius-sm)',
            padding: '14px 16px',
          }}>
            <div style={{ fontSize: '0.78rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--success-text)', marginBottom: 8 }}>
              <Icon name="chart" /> Potential Business Impact
            </div>
            <ul style={{ margin: 0, paddingLeft: 18, fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
              {potentialImpact.map((impact, idx) => (
                <li key={idx} style={{ marginBottom: 4 }}>
                  {stripCitationTags(impact)}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </div>
  );
}

export default OneSlideCard;
