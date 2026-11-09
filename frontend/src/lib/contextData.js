/**
 * src/lib/contextData.js
 * What the right-hand context panel shows for a turn. Everything is derived from data the backend
 * already returned (answer markdown, suggestions, status badge, provenance); nothing is invented.
 */

const MAX_FACTS = 4;
const MAX_SOURCES = 6;
const FACT_CHARS = 150;

function clean(value) {
  return typeof value === 'string' ? value.trim() : '';
}

/** "CLD-007_Cloud_Disaster_Recovery.pdf" -> "Cloud Disaster Recovery". */
export function friendlyTitle(raw) {
  return clean(raw)
    .replace(/\.(pdf|docx?|pptx?|md|txt)$/i, '')
    .replace(/^[A-Z]{2,6}-\d+[_\s-]+/, '')
    .replace(/[_]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

/** "google_workspace" -> "Google Workspace"; labels that already have capitals are kept. */
export function friendlyLabel(raw) {
  const text = clean(raw).replace(/_/g, ' ');
  if (!text) return '';
  return text === text.toLowerCase() ? text.replace(/\b[a-z]/g, (c) => c.toUpperCase()) : text;
}

function unique(values) {
  const seen = new Set();
  const out = [];
  for (const v of values) {
    const key = v.toLowerCase();
    if (!key || seen.has(key)) continue;
    seen.add(key);
    out.push(v);
  }
  return out;
}

function firstSentence(text) {
  const t = text.replace(/\*\*|\*/g, '').trim();
  const m = t.match(/^.*?[.!?](?=\s|$)/);
  const s = m ? m[0] : t;
  return s.length > FACT_CHARS ? `${s.slice(0, FACT_CHARS - 1).trimEnd()}…` : s;
}

/** The Outcome line of each section of the answer: the part a person would repeat to a client. */
export function keyFacts(markdown) {
  const facts = [];
  let heading = '';
  for (const line of String(markdown || '').split('\n')) {
    const h = line.match(/^###\s+(.*)$/);
    if (h) { heading = h[1].replace(/\*+/g, '').trim(); continue; }
    const m = line.match(/^\s*[-*]\s+\*\*Outcome:\*\*\s*(.+)$/i);
    if (m) {
      facts.push({ label: heading, text: firstSentence(m[1]) });
      if (facts.length >= MAX_FACTS) break;
    }
  }
  return facts;
}

/**
 * @param {object|null} turn  a conversation turn (live or loaded from history)
 */
export function buildContext(turn) {
  const response = turn?.response || {};
  const cited = response.provenance?.evidence_drawer || [];

  // Industries come from what the answer actually cites. The files that merely turned up in the search are not used:
  // a refusal or an answer about something else would otherwise show unrelated industries (IT/ITES, BFSI ...).
  const industries = unique(cited.map((d) => friendlyLabel(d.industry)).filter(Boolean)).slice(0, 4);

  const actions = (Array.isArray(response.suggestions) ? response.suggestions : [])
    .filter((s) => clean(s.label) && clean(s.prompt))
    .slice(0, 4);

  const facts = keyFacts(response.user_facing?.formatted_markdown);

  const titles = unique(cited.map((s) => friendlyTitle(s.document_title || s.title)).filter(Boolean));
  const sources = titles.slice(0, MAX_SOURCES);

  const badge = clean(response.user_facing?.status_badge);
  const generated = Boolean(turn?.response?.user_facing?.formatted_markdown?.startsWith('> **'));

  return {
    industries,
    actions,
    facts,
    sources,
    confidence: { badge, sourceCount: titles.length, generated },
    empty: !actions.length && !facts.length && !industries.length && !badge,
  };
}

/** The latest turn that finished with an answer, or null (the panel follows the conversation). */
export function latestAnsweredTurn(turns) {
  for (let i = (turns?.length || 0) - 1; i >= 0; i -= 1) {
    const t = turns[i];
    if (!t.loading && !t.interrupted && !t.offline && t.response) return t;
  }
  return null;
}
