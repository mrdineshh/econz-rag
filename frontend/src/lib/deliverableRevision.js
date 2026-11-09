/**
 * src/lib/deliverableRevision.js
 * The pure logic behind "Revise with AI" and "Regenerate" on the email, document and presentation
 * cards (the pitch card has its own, with manual editing). No React, no network: easy to test.
 */

import { addVersion } from './pitchVersions.js';

/** Deliverable types whose card offers revise / regenerate. */
export const REVISABLE_TYPES = new Set(['EMAIL', 'DOCUMENT', 'PRESENTATION']);

/**
 * The type the server should revise or regenerate. A one-pager is a concise DOCUMENT (its content
 * carries `_format: "one_pager"`), and must stay one-page when it is regenerated.
 */
export function revisionTypeFor(type, content) {
  return type === 'DOCUMENT' && content?._format === 'one_pager' ? 'ONE_PAGER' : type;
}

/** The files a revision rebuilt (a presentation's .pptx, a document's .docx) and the Drive copy. */
export function filesFromResult(result) {
  const f = result?.files || {};
  return {
    pptxFile: f.pptx_filename || null,
    docxFile: f.docx_filename || null,
    drive: f.drive || null,
  };
}

export const NOT_VALID_MESSAGE = 'The new version did not pass validation, so your current draft was kept.';

/**
 * Add the server's validated result to the version history as the new current version.
 * Throws (and so changes nothing) unless the server reports a validated result.
 */
export function applyRevisionResult(hist, result, action, instruction = '') {
  const content = result?.deliverable?.content;
  if (!content || result?.validation?.status !== 'PASS') throw new Error(NOT_VALID_MESSAGE);
  return addVersion(
    hist,
    content,
    action === 'revise' ? 'ai-revision' : 'regenerated',
    instruction || '',
    filesFromResult(result),
  );
}

/** The files to show for a version: the original's come from the turn, a later one's from its revision. */
export function filesForVersion(version, originalFiles) {
  return version?.id === 'v1' ? originalFiles : (version?.files || {});
}
