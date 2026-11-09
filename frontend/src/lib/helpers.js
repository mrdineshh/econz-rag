/**
 * src/lib/helpers.js
 * Pure JS/text processing helpers (no JSX).
 * Kept as .js so pptx.js and other non-JSX modules can import without
 * triggering Rollup's TDZ circular-dependency issue.
 */

// Citation tag regex e.g. [FIN-001]
export const CITATION_REGEX = /\[([A-Z]+-\d+)\]/g;

export const TEMPLATE_DOC_TYPES = new Set(['email_template', 'persona_template', 'template']);

export const GOOGLE_CLIENT_ID = ''; // Set to your OAuth Client ID to enable Gmail send

/**
 * Human-readable industry / doc-type label for a source file badge.
 */
export function docTypeTag(docType, industry) {
  if (docType === 'email_template') return 'Cross Industry';
  if (industry && industry !== 'General') {
    return industry.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
  }
  return docType ? docType.replace(/_/g, ' ') : 'General';
}

/**
 * Parse "Problem: ... Solution: ..." body into labelled sections.
 */
export function parseSummarySections(body) {
  const LABELS = ["Problem", "Solution", "Why it's different", "Proof point"];
  const regex = new RegExp(`(${LABELS.join('|')}):`, 'gi');
  const parts = body.split(regex).filter((s) => s.trim());
  const sections = [];
  for (let i = 0; i < parts.length; i++) {
    const part = parts[i].trim();
    const isLabel = LABELS.some((l) => l.toLowerCase() === part.toLowerCase());
    if (isLabel && i + 1 < parts.length) {
      sections.push({ label: part, text: parts[i + 1].trim() });
      i++;
    }
  }
  return sections.length > 0 ? sections : null;
}

/**
 * Extract all citation IDs (e.g. FIN-001) from a text string.
 */
export function extractCitationIds(text) {
  if (!text) return [];
  const matches = [...text.matchAll(new RegExp(CITATION_REGEX.source, CITATION_REGEX.flags))];
  return [...new Set(matches.map((m) => m[1]))];
}

/**
 * Strip ALL internal citation and provenance tags from text for clean ChatGPT/Gemini-style output.
 *
 * Handles two citation formats:
 *   1. Short IDs:      [FIN-001], [CLD-042]   (legacy pipeline, old prompt-builder)
 *   2. Snake-case IDs: [bfsi_technical_overview_reference_architecture_textual_003]
 *                      (new grounded pipeline chunk_ids — should not appear in prose,
 *                      but stripped here as a defensive safety net in case they leak)
 */
export function stripCitationTags(text) {
  if (!text) return '';
  return text
    // Short uppercase IDs: [FIN-001], [GW-003], [CLD-042]
    .replace(/\[([A-Z]{2,6}-\d{2,4})\]/gi, '')
    // Snake-case chunk IDs: [bfsi_technical_overview_..._003] — one or more words joined by underscores, optionally ending with digits
    .replace(/\[[a-z][a-z0-9]*(?:_[a-z0-9]+){2,}\]/g, '')
    // Internal provenance markers
    .replace(/\[(?:Domain pattern:[^\]]+|Adapted from:[^\]]+|Grounded:[^\]]+|Generated|unverified|user-provided|web)\]/gi, '')
    // Status suffixes
    .replace(/(?:STATUS:\s*.*|Draft solution proposal\s*—\s*.*|Conceptual proposal\s*—\s*.*)$/gim, '')
    // Clean up punctuation spacing left by removed tags
    .replace(/\s+([.,;:!?])/g, '$1')
    .replace(/[ \t]{2,}/g, ' ')
    .trim();
}

export const stripAllInternalTags = stripCitationTags;

/**
 * Maps internal verdicts or statuses to user-friendly business labels.
 */
export function getStatusBadgeLabel(statusOrVerdict) {
  const map = {
    MATCH: 'Evidence-backed',
    verified: 'Evidence-backed',
    grounded: 'Evidence-backed',
    TOPIC_COVERED: 'Adapted from related capabilities',
    topic_informed: 'Adapted from related capabilities',
    grounded_synthesis: 'Adapted from related capabilities',
    NO_MATCH: 'Proposed application',
    unverified: 'Proposed application',
    speculative: 'Proposed application',
    template_match: 'Illustrative template match',
  };
  return map[statusOrVerdict] || 'Evidence-backed';
}

/**
 * Relevance score → human label.
 */
export function getRelevanceLabel(score) {
  if (score === undefined || score === null) return '';
  if (score > 2.0) return 'Rel: High';
  if (score >= 0.0) return 'Rel: Medium';
  return 'Rel: Low';
}
