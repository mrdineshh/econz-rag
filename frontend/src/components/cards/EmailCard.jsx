/**
 * src/components/cards/EmailCard.jsx
 * Professional email card rendering:
 *   - Subject
 *   - Greeting
 *   - Body paragraphs
 *   - Call to Action (CTA)
 *   - Sign-off
 */

import { useState } from 'react';
import { stripCitationTags } from '../../lib/helpers.jsx';
import { DEFAULT_EMAIL_SIGN_OFF } from '../../lib/uiText.js';
import { exportEML } from '../../lib/pptx.js';
import { Icon } from '../Icon.jsx';

export function EmailCard({ data, flaggedClaims, editMode, editedEmailSubject, editedEmailBody, onSubjectChange, onBodyChange, showToast }) {
  const [copied, setCopied] = useState(false);
  if (!data) return null;

  const content = data.content || data;
  const subject = content.subject || '';
  const greeting = content.greeting || 'Hi there,';
  const body = content.body || content.main_content || content.intro || '';
  const cta = content.cta || content.closing || '';
  const signOff = content.sign_off || DEFAULT_EMAIL_SIGN_OFF;

  const hasFlagged = !data.verified && flaggedClaims && flaggedClaims.length > 0;

  const fullEmailText = [
    `Subject: ${stripCitationTags(subject)}`,
    '',
    stripCitationTags(greeting),
    '',
    stripCitationTags(body),
    '',
    stripCitationTags(cta),
    '',
    stripCitationTags(signOff),
  ].filter(Boolean).join('\n\n').trim();

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(fullEmailText);
      setCopied(true);
      setTimeout(() => setCopied(false), 2500);
      if (showToast) showToast('Professional email copied to clipboard!');
    } catch (e) {
      console.error('Failed to copy email:', e);
    }
  };

  const handleDownloadEml = () => {
    try {
      exportEML(stripCitationTags(subject) || 'Outreach_Email', fullEmailText);
      if (showToast) showToast('Email downloaded (.eml)!');
    } catch (e) {
      console.error('Failed to export EML:', e);
    }
  };

  if (editMode) {
    return (
      <div className={`email-card edit-mode-card${hasFlagged ? ' flagged-card' : ''}`}>
        <div className="email-edit-wrap">
          <div>
            <div className="email-subject-label">Subject</div>
            <input
              className="edit-field-title"
              style={{ marginTop: 4 }}
              value={editedEmailSubject}
              onChange={(e) => onSubjectChange(e.target.value)}
              id="edit-email-subject"
            />
          </div>
          <div>
            <div className="email-subject-label">Body</div>
            <textarea
              className="edit-field"
              rows={8}
              style={{ marginTop: 4 }}
              value={editedEmailBody}
              onChange={(e) => onBodyChange(e.target.value)}
              id="edit-email-body"
            />
          </div>
          <div className="edit-hint"><Icon name="bulb" /> Citation tags are stripped for clean sending.</div>
        </div>
      </div>
    );
  }

  return (
    <div className={`email-card${hasFlagged ? ' flagged-card' : ''}`} style={{
      background: 'var(--surface)',
      border: '1px solid var(--border)',
      borderRadius: 'var(--radius-xl)',
      padding: '24px',
      boxShadow: 'var(--shadow-md)',
      marginTop: 12,
    }}>
      {/* Top Header */}
      <div className="email-card-top" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', borderBottom: '1px solid var(--border)', paddingBottom: 16 }}>
        <div style={{ flex: 1 }}>
          <div className="email-subject-label" style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.78rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--text-secondary)', letterSpacing: '0.04em' }}>
            <span><Icon name="mail" /> </span>
            <span>Executive Outreach Email</span>
          </div>
          <div className="email-subject-text" style={{ fontWeight: 700, fontSize: '1.05rem', marginTop: 6, color: 'var(--text-primary)' }}>
            {stripCitationTags(subject)}
          </div>
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          <button
            className="btn-copy-email"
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
              gap: 5,
              fontWeight: 500,
              transition: 'all 0.15s ease',
            }}
            title="Copy email to clipboard"
          >
            <span><Icon name={copied ? 'check' : 'copy'} /></span>
            <span>{copied ? 'Copied!' : 'Copy'}</span>
          </button>

          <button
            onClick={handleDownloadEml}
            style={{
              background: 'var(--accent)',
              color: 'var(--text-inverted)',
              border: 'none',
              borderRadius: 'var(--radius-full)',
              padding: '6px 14px',
              fontSize: '0.82rem',
              cursor: 'pointer',
              display: 'flex',
              alignItems: 'center',
              gap: 6,
              fontWeight: 600,
            }}
            title="Download email file (.eml)"
          >
            <span><Icon name="download" /> </span>
            <span>Download .eml</span>
          </button>
        </div>
      </div>

      {/* Structured Email Content */}
      <div className="email-body-content" style={{ marginTop: 18, display: 'flex', flexDirection: 'column', gap: 16 }}>
        {/* Greeting */}
        <div style={{ fontWeight: 600, color: 'var(--text-primary)', fontSize: '0.94rem' }}>
          {stripCitationTags(greeting)}
        </div>

        {/* Body Paragraphs */}
        <div style={{
          fontSize: '0.93rem',
          color: 'var(--text-primary)',
          lineHeight: 1.65,
          whiteSpace: 'pre-wrap',
        }}>
          {stripCitationTags(body)}
        </div>

        {/* Call to Action */}
        {cta && (
          <div style={{
            background: 'var(--surface-accent-subtle)',
            borderLeft: '4px solid var(--accent)',
            padding: '12px 16px',
            borderRadius: '0 14px 14px 0',
            fontSize: '0.92rem',
            color: 'var(--accent)',
            lineHeight: 1.5,
          }}>
            <div style={{ fontSize: '0.72rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--accent)', marginBottom: 3 }}>
              Call to Action
            </div>
            {stripCitationTags(cta)}
          </div>
        )}

        {/* Sign-off */}
        {signOff && (
          <div style={{ fontSize: '0.92rem', color: 'var(--text-secondary)', lineHeight: 1.5, whiteSpace: 'pre-wrap' }}>
            {stripCitationTags(signOff)}
          </div>
        )}
      </div>

      {hasFlagged && (
        <div className="flagged-box" style={{ marginTop: 16 }}>
          <div className="flagged-box-title"><span><Icon name="alert" /> Claims to Review:</span></div>
          {flaggedClaims.map((claim, i) => (
            <div key={i} className="flagged-item">• {claim.text} — {claim.reason}</div>
          ))}
        </div>
      )}
    </div>
  );
}

export default EmailCard;
