/**
 * src/components/cards/SynthesisCard.jsx
 *
 * Renders a SYNTHESIS mode response — a tinted card with a lightbulb badge.
 * Data shape (SynthesisOutput from generator.py):
 *   {
 *     idea_title: string
 *     rationale: string
 *     new_use_case_description: string
 *     source_building_blocks: [{ doc_id, fact_used }]
 *     flagged_extrapolations: string[]
 *     overall_status: "grounded_synthesis" | "speculative"
 *   }
 */
import { Icon } from '../Icon.jsx';

export function SynthesisCard({ data }) {
  if (!data) return null;

  const {
    idea_title,
    rationale,
    new_use_case_description,
    source_building_blocks = [],
    flagged_extrapolations = [],
    overall_status,
  } = data;

  const isSpeculative = overall_status === 'speculative';

  return (
    <div className="synthesis-card">
      {/* ── Header ── */}
      <div className="synthesis-header">
        <span className="synthesis-badge"><Icon name="bulb" /> Synthesis</span>
        {isSpeculative && (
          <span className="synthesis-speculative-badge"><Icon name="alert" /> Speculative</span>
        )}
      </div>

      {/* ── Idea Title ── */}
      <h2 className="synthesis-title">{idea_title}</h2>

      {/* ── Rationale ── */}
      <p className="synthesis-rationale">{rationale}</p>

      {/* ── Full Description ── */}
      <div className="synthesis-description-block">
        <div className="synthesis-section-label">New Use Case</div>
        <p className="synthesis-description">{new_use_case_description}</p>
      </div>

      {/* ── Source Building Blocks ── */}
      {source_building_blocks.length > 0 && (
        <div className="synthesis-sources-block">
          <div className="synthesis-section-label">Source Building Blocks</div>
          <ul className="synthesis-blocks-list">
            {source_building_blocks.map((block, i) => (
              <li key={i} className="synthesis-block-item">
                <span className="synthesis-doc-tag">{block.doc_id}</span>
                <span className="synthesis-fact">{block.fact_used}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* ── Flagged Extrapolations ── */}
      {flagged_extrapolations.length > 0 && (
        <div className="synthesis-flags-block">
          <div className="synthesis-section-label synthesis-flags-label">
            <Icon name="alert" /> Flagged Extrapolations
          </div>
          <ul className="synthesis-flags-list">
            {flagged_extrapolations.map((flag, i) => (
              <li key={i} className="synthesis-flag-item">{flag}</li>
            ))}
          </ul>
        </div>
      )}

      {/* ── Status Footer ── */}
      <div className={`synthesis-status-row ${isSpeculative ? 'speculative' : 'grounded'}`}>
        {isSpeculative ? (
          <>
            <svg viewBox="0 0 20 20" width="15" height="15" fill="currentColor" aria-hidden="true">
              <path fillRule="evenodd" d="M8.485 2.495c.673-1.167 2.357-1.167 3.03 0l6.28 10.875c.673 1.167-.17 2.625-1.516 2.625H3.72c-1.347 0-2.189-1.458-1.515-2.625L8.485 2.495zM10 5a.75.75 0 01.75.75v3.5a.75.75 0 01-1.5 0v-3.5A.75.75 0 0110 5zm0 9a1 1 0 100-2 1 1 0 000 2z" clipRule="evenodd" />
            </svg>
            Speculative — source library had limited relevant content. Review extrapolations before sharing.
          </>
        ) : (
          <>
            <svg viewBox="0 0 20 20" width="15" height="15" fill="currentColor" aria-hidden="true">
              <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.857-9.809a.75.75 0 00-1.214-.882l-3.483 4.79-1.88-1.88a.75.75 0 10-1.06 1.061l2.5 2.5a.75.75 0 001.137-.089l4-5.5z" clipRule="evenodd" />
            </svg>
            Grounded synthesis — all building blocks cited from authored source documents.
          </>
        )}
      </div>
    </div>
  );
}
