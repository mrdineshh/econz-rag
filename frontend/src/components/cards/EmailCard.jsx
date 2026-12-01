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
    <div className={`email-card${hasFlagged ? ' flagged-card' : ''}`}>
      <div className="deliv-head">
        <div className="deliv-id">
          <span className="deliv-icon" aria-hidden="true"><Icon name="mail" /></span>
          <div>
            <div className="email-subject-label">Email</div>
            <div className="email-subject-text">{stripCitationTags(subject)}</div>
          </div>
        </div>
        <div className="deliv-actions">
          <button type="button" className="pitch-btn btn-copy-email" onClick={handleCopy} title="Copy email to clipboard">
            <Icon name={copied ? 'check' : 'copy'} /> {copied ? 'Copied!' : 'Copy'}
          </button>
          <button type="button" className="pitch-btn pitch-btn--primary" onClick={handleDownloadEml} title="Download email file (.eml)">
            <Icon name="download" /> Download .eml
          </button>
        </div>
      </div>

      <div className="email-body-content">
        <div>{stripCitationTags(greeting)}</div>
        <div>{stripCitationTags(body)}</div>
        {cta && (
          <div className="email-cta">
            <strong>Call to Action</strong>
            {stripCitationTags(cta)}
          </div>
        )}
        {signOff && <div className="email-signoff">{stripCitationTags(signOff)}</div>}
      </div>

      {hasFlagged && (
        <div className="flagged-box">
          <div className="flagged-box-title"><Icon name="alert" /> Claims to Review:</div>
          {flaggedClaims.map((claim, i) => (
            <div key={i} className="flagged-item">• {claim.text} — {claim.reason}</div>
          ))}
        </div>
      )}
    </div>
  );
}

export default EmailCard;
