/**
 * src/lib/pitchVersions.js
 * Session-level version history and plain-text conversion for a generated sales pitch.
 * Pure functions, no React. Nothing here is persisted — the UI says so.
 *
 * A pitch is an object of text sections / lists (see the PITCH schema in
 * src/generation/content_agent). Manual edits keep that exact shape so downstream consumers
 * (copy, download, further AI revisions) never see a different structure.
 */

/** Section order + labels used for display, editing and copy. `list` sections are one item per line. */
export const PITCH_SECTIONS = [
  { key: 'opening', label: 'Opening Hook', list: false },
  { key: 'positioning', label: 'Positioning', list: false },
  { key: 'discovery_questions', label: 'Discovery Questions', list: true },
  { key: 'value_proposition', label: 'Value Proposition', list: false },
  { key: 'objection_handling', label: 'Objection Handling', list: true },
  { key: 'differentiation', label: 'Why Econz (Differentiation)', list: false },
  { key: 'close', label: 'Close / Next Steps', list: false },
];

const clean = (s) => (typeof s === 'string' ? s : '');

// Internal evidence markers must never reach the clipboard or a .txt export: "[FIN-001]" style
// ids and snake_case chunk ids. (Only the markers are removed — the user's own text is untouched.)
export function stripCitationMarkers(text) {
  return String(text ?? '')
    .replace(/[ \t]*\[[A-Z]{2,6}-\d{2,4}\]/gi, '')
    .replace(/[ \t]*\[[a-z][a-z0-9]*(?:_[a-z0-9]+){2,}\]/g, '');
}

/** Section value as the string shown in an editor (lists: one item per line). */
export function sectionToText(content, section) {
  const v = content?.[section.key];
  if (section.list) return Array.isArray(v) ? v.map(clean).join('\n') : '';
  return clean(v);
}

/** Inverse of sectionToText. Text sections keep their line breaks exactly; list items are trimmed lines. */
export function textToSection(text, section) {
  if (section.list) {
    return text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  }
  return text.replace(/\r\n/g, '\n');
}

/** Build a new pitch object from editor texts, leaving any non-edited fields untouched. */
export function applyEdits(content, editedTexts) {
  const next = { ...content };
  for (const section of PITCH_SECTIONS) {
    if (Object.prototype.hasOwnProperty.call(editedTexts, section.key)) {
      next[section.key] = textToSection(editedTexts[section.key], section);
    }
  }
  return next;
}

/** True when two pitch objects are equal across the sections the editor can change. */
export function pitchesEqual(a, b) {
  return PITCH_SECTIONS.every((s) => sectionToText(a, s) === sectionToText(b, s));
}

/**
 * Plain-text rendering of a pitch (clipboard / .txt download). Empty sections are skipped.
 * `texts` may override sections (used to copy the in-progress editor contents).
 */
export function pitchToText(content, texts = {}) {
  const blocks = [];
  for (const section of PITCH_SECTIONS) {
    const raw = Object.prototype.hasOwnProperty.call(texts, section.key)
      ? texts[section.key]
      : sectionToText(content, section);
    const body = section.list
      ? raw.split(/\r?\n/).map((l) => l.trim()).filter(Boolean).map((l) => `• ${l}`).join('\n')
      : raw.trim();
    if (body) blocks.push(`--- ${section.label.toUpperCase()} ---\n${stripCitationMarkers(body)}`);
  }
  return blocks.join('\n\n');
}

// ── Manual editing (separate from AI revision) ───────────────────────────────

/** Open an editing session on `content`. The saved content is not touched until saveEditing. */
export function startEditing(content) {
  const texts = {};
  for (const section of PITCH_SECTIONS) texts[section.key] = sectionToText(content, section);
  return { texts };
}

export function updateEditing(editing, key, text) {
  return { texts: { ...editing.texts, [key]: text } };
}

/** Core sections that are empty in an editing session (a pitch must keep these). */
export function emptyCoreSections(editing) {
  const core = new Set(['opening', 'positioning', 'discovery_questions', 'value_proposition', 'close']);
  return PITCH_SECTIONS.filter((s) => core.has(s.key) && !editing.texts[s.key].trim());
}

/** True when the editing session differs from the saved content. */
export function isDirty(content, editing) {
  return !pitchesEqual(content, applyEdits(content, editing.texts));
}

// Unsaved edits survive the card being unmounted (e.g. switching conversation and coming back).
// In memory only — cleared on save/cancel and gone on reload, like everything else in the draft.
const drafts = new Map();
export const loadDraft = (key) => drafts.get(key) || null;
export const storeDraft = (key, editing) => { drafts.set(key, editing); };
export const clearDraft = (key) => { drafts.delete(key); };

/**
 * Commit an editing session. If anything changed, the edit becomes a NEW version (the previous
 * one stays in the history); otherwise the history is returned unchanged. Never calls the AI.
 */
export function saveEditing(history, editing) {
  const base = currentVersion(history).content;
  const next = applyEdits(base, editing.texts);
  if (pitchesEqual(base, next)) return { history, changed: false };
  return { history: addVersion(history, next, 'edited'), changed: true };
}

/**
 * Text that Copy puts on the clipboard: while editing, what is on screen in the editor;
 * otherwise the displayed (current) version.
 */
export function copyText(history, editing) {
  const content = currentVersion(history).content;
  return editing ? pitchToText(content, editing.texts) : pitchToText(content);
}

// ── Version history ──────────────────────────────────────────────────────────

/** @typedef {{id: string, content: object, kind: 'generated'|'edited'|'ai-revision'|'regenerated', note?: string}} PitchVersion */

export function initVersions(content) {
  return { versions: [{ id: 'v1', content, kind: 'generated' }], currentId: 'v1', seq: 1 };
}

export function currentVersion(state) {
  return state.versions.find((v) => v.id === state.currentId) || state.versions[state.versions.length - 1];
}

/**
 * Append a version and make it current. Earlier versions are kept untouched.
 * `files` (optional) are the files built for this version, e.g. a revised presentation's .pptx.
 */
export function addVersion(state, content, kind, note = '', files) {
  const seq = state.seq + 1;
  const id = `v${seq}`;
  return {
    versions: [...state.versions, files ? { id, content, kind, note, files } : { id, content, kind, note }],
    currentId: id,
    seq,
  };
}

/** Make an existing version current (viewing/restoring); history is not modified. */
export function selectVersion(state, id) {
  return state.versions.some((v) => v.id === id) ? { ...state, currentId: id } : state;
}

export const VERSION_KIND_LABEL = {
  generated: 'Original',
  edited: 'Edited',
  'ai-revision': 'AI revision',
  regenerated: 'Regenerated',
};
