/**
 * src/components/cards/SummaryCard.jsx
 * Executive summary card — supports view & edit mode.
 */

import { parseSummarySections, renderWithCitations } from '../../lib/helpers.jsx';
import { Icon } from '../Icon.jsx';

export function SummaryCard({ data, editMode, editedTitle, editedSections, onTitleChange, onSectionChange }) {
  const sections = parseSummarySections(data.body);

  if (editMode) {
    return (
      <div className="card edit-mode-card">
        <div className="card-header-row">
          <div className="card-label">
            One-Slide Executive Summary{' '}
            <span style={{ color: 'var(--accent)', fontSize: 10 }}>● Editing</span>
          </div>
          {data.citation && <span className="doc-badge">{data.citation}</span>}
        </div>

        <div>
          <div className="summary-section-label" style={{ marginBottom: 4 }}>Title</div>
          <input
            className="edit-field-title"
            value={editedTitle}
            onChange={(e) => onTitleChange(e.target.value)}
            id="edit-summary-title"
          />
        </div>

        {sections ? (
          <div className="summary-sections">
            {sections.map((sec, i) => (
              <div key={i} className="summary-section">
                <div className="summary-section-label">{sec.label}</div>
                <textarea
                  className="edit-field"
                  rows={3}
                  value={editedSections[i] !== undefined ? editedSections[i] : sec.text}
                  onChange={(e) => onSectionChange(i, e.target.value)}
                  id={`edit-section-${i}`}
                />
              </div>
            ))}
          </div>
        ) : (
          <div>
            <div className="summary-section-label" style={{ marginBottom: 4 }}>Content</div>
            <textarea
              className="edit-field"
              rows={5}
              value={editedSections[0] !== undefined ? editedSections[0] : data.body}
              onChange={(e) => onSectionChange(0, e.target.value)}
              id="edit-section-0"
            />
          </div>
        )}

        <div className="edit-hint">
          <Icon name="bulb" /> Citation tags like [FIN-001] are preserved as plain text — keep them to maintain grounding.
        </div>
      </div>
    );
  }

  return (
    <div className="card">
      <div className="card-header-row">
        <div className="card-label">One-Slide Executive Summary</div>
        {data.citation && <span className="doc-badge">{data.citation}</span>}
      </div>
      <div className="card-title">{data.title}</div>
      {sections ? (
        <div className="summary-sections">
          {sections.map((sec, i) => (
            <div key={i} className="summary-section">
              <div className="summary-section-label">{sec.label}</div>
              <div className="summary-section-text">{renderWithCitations(sec.text)}</div>
            </div>
          ))}
        </div>
      ) : (
        <div style={{ fontSize: 14, lineHeight: 1.65, color: 'var(--text-secondary)' }}>
          {renderWithCitations(data.body)}
        </div>
      )}
    </div>
  );
}
