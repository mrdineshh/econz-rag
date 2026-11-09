/**
 * src/components/cards/DeckCards.jsx
 * Presentation generation action card and presentation preview.
 */

export function GeneratePresentationCard({ onGenerate, loading, onDismiss }) {
  return (
    <div className="generate-deck-card">
      <div className="generate-deck-header">
        <span className="generate-deck-icon">▣</span>
        <span className="generate-deck-title">Generate a presentation</span>
      </div>
      <p className="generate-deck-desc">
        Create a polished presentation from this use case and its supporting evidence.
      </p>
      <div className="generate-deck-actions">
        <button
          className="btn btn-primary btn-generate-deck"
          onClick={onGenerate}
          disabled={loading}
          id="generate-presentation-btn"
        >
          {loading ? 'Generating Presentation...' : 'Generate Presentation →'}
        </button>
        {onDismiss && (
          <button className="btn btn-outline" onClick={onDismiss} id="dismiss-presentation-btn">
            Dismiss
          </button>
        )}
      </div>
    </div>
  );
}

export function GeneratedDeckPreview({ slides, totalGenerated, onDownload }) {
  return (
    <div className="generated-deck-preview">
      <div className="deck-preview-header">
        <div className="deck-preview-label-wrap">
          <span className="deck-preview-icon">▣</span>
          <span className="deck-preview-label">Presentation Ready</span>
        </div>
        <div className="deck-preview-count">{totalGenerated} slide{totalGenerated !== 1 ? 's' : ''}</div>
      </div>
      <div className="deck-slide-list">
        {slides.map((slide, i) => {
          const title = slide.title || (slide.data?.title ? `${slide.data.title} (Use Case)` : `Slide ${i + 1}`);
          const meta = slide.data
            ? 'Workforce Intelligence Consulting Layout'
            : `${slide.bullets?.length || 0} key points`;
          return (
            <div key={i} className="deck-slide-row">
              <span className="deck-slide-num">{i + 1}</span>
              <span className="deck-slide-title">{title}</span>
              <span className="deck-slide-meta">{meta}</span>
            </div>
          );
        })}
      </div>
      {onDownload && (
        <div className="deck-preview-footer">
          <button className="btn btn-primary btn-download-deck" onClick={onDownload}>
            Download .pptx
          </button>
        </div>
      )}
    </div>
  );
}

