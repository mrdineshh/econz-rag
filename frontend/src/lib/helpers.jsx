/**
 * src/lib/helpers.jsx
 * JSX-aware helpers. Re-exports everything from helpers.js so existing
 * imports from helpers.jsx continue to work, and adds the JSX-only
 * renderWithCitations function here.
 */

export {
  CITATION_REGEX,
  TEMPLATE_DOC_TYPES,
  GOOGLE_CLIENT_ID,
  docTypeTag,
  parseSummarySections,
  extractCitationIds,
  stripCitationTags,
  stripAllInternalTags,
  getStatusBadgeLabel,
  getRelevanceLabel,
} from './helpers.js';

/**
 * Render text with inline [SOURCE-ID] citation tags as React spans.
 * Returns an array of React elements — must be used inside JSX.
 */
export function renderWithCitations(text) {
  const parts = text.split(/(\[[A-Z]+-\d+\](?:\[[A-Z]+-\d+\])*)/g);
  return parts.map((part, i) => {
    const tagMatches = part.match(/\[([A-Z]+-\d+)\]/g);
    if (tagMatches) {
      return (
        <span key={i}>
          {tagMatches.map((tag, j) => (
            <span key={j} className="citation-tag">{tag}</span>
          ))}
        </span>
      );
    }
    if (part.includes('[unverified]')) {
      const sub = part.split('[unverified]');
      return (
        <span key={i}>
          {sub.map((s, j) => (
            <span key={j}>
              {s}
              {j < sub.length - 1 && (
                <span className="citation-tag amber">[unverified]</span>
              )}
            </span>
          ))}
        </span>
      );
    }
    return <span key={i}>{part}</span>;
  });
}
