/**
 * src/lib/uiText.js
 * User-facing wording that is product- or deployment-specific lives here, not scattered through
 * components, so rebranding or localising is a one-file change and nothing industry-specific is
 * baked into component logic.
 */

export const PITCH_CARD_TITLE = 'Sales Pitch & Talk Track';
export const PITCH_DOWNLOAD_FILENAME = 'sales_pitch_talk_track.txt';

export const PITCH_REVISE_LABEL = 'How would you like to change this pitch?';
export const PITCH_REVISE_PLACEHOLDER =
  'e.g. Make it shorter · Rewrite it for a technical audience · Strengthen the closing';

import { BRAND } from './brand.js';
import { GREETING } from './robot.js';

/** Wording of the revise / regenerate panel under an email, document, one-pager or presentation. */
export const REVISE_COPY = {
  EMAIL: {
    noun: 'email',
    label: 'How would you like to change this email?',
    placeholder: 'e.g. Make it shorter · Warmer tone · Ask for a 20-minute call',
    revising: 'Revising the email',
    regenerating: 'Writing a fresh email',
    revised: 'Email revised',
  },
  DOCUMENT: {
    noun: 'document',
    label: 'How would you like to change this document?',
    placeholder: 'e.g. Shorten the summary · Write it for a technical audience · Expand the delivery plan',
    revising: 'Revising the document',
    regenerating: 'Writing a fresh document',
    revised: 'Document revised',
  },
  ONE_PAGER: {
    noun: 'one-pager',
    label: 'How would you like to change this one-pager?',
    placeholder: 'e.g. Tighten the summary · Lead with the outcomes · Write it for a CFO',
    revising: 'Revising the one-pager',
    regenerating: 'Writing a fresh one-pager',
    revised: 'One-pager revised',
  },
  PRESENTATION: {
    noun: 'presentation',
    label: 'How would you like to change this presentation?',
    placeholder: 'e.g. Sharpen the subtitles · Focus on the data platform · Simplify the architecture slide',
    revising: 'Revising the presentation',
    regenerating: 'Writing a fresh presentation',
    revised: 'Presentation revised',
  },
};

/** Suggested next steps shown under the latest answer. `topic` is the current solution title. */
export function followUpChips(topic) {
  const subject = topic || 'this solution';
  return [
    { icon: 'mail', label: 'Draft sales outreach email', prompt: `Draft a tailored executive cold email based on this solution: ${subject}` },
    { icon: 'deck', label: 'Create a presentation', prompt: 'Create a presentation for this solution' },
    { icon: 'mic', label: 'Prepare a sales pitch', prompt: 'Prepare a sales pitch for this solution' },
  ];
}

/** The administrator's pages: what the top bar shows while one is open. */
export const ADMIN_PAGES = {
  ingestion: { icon: 'layers', title: 'Admin console', subtitle: 'Knowledge: add documents the assistant answers from.' },
  requests: { icon: 'inbox', title: 'Admin console', subtitle: 'Requests: what people need that the library does not have.' },
  bugs: { icon: 'bug', title: 'Admin console', subtitle: 'Bug reports sent by users.' },
  users: { icon: 'users', title: 'Admin console', subtitle: 'Users: who can sign in, and who is an administrator.' },
  health: { icon: 'pulse', title: 'Admin console', subtitle: 'System health: checks, problems and weak answers.' },
};

/** Used when the model returns an email without a sign-off. */
export const DEFAULT_EMAIL_SIGN_OFF = 'Best regards,';

export const OFFLINE_NOTICE = {
  title: 'Service Temporarily Unavailable',
  body: 'Unable to reach the backend service or database. Please ensure the backend server is running and check network connectivity.',
};

/** Welcome screen. Prompts are generic on purpose: the assistant asks for client details when it needs them. */
export const WELCOME = {
  heading: `How can ${BRAND.name} help your sales team today?`,
  subheading: 'Explore use cases by industry, then turn them into a pitch, an email, a presentation or a one-pager.',
  robotSays: GREETING,
  cards: [
    { id: 'start-usecases', icon: 'search', category: 'Explore', title: 'Use cases by industry',
      desc: 'See what has been built, with the challenge, solution and outcome for each.',
      prompt: 'What use cases does Econz have, by industry?' },
    { id: 'start-pitch', icon: 'mic', category: 'Sales pitch', title: 'Prepare a pitch',
      desc: 'A spoken call script grounded in verified case studies.',
      prompt: 'Prepare a sales pitch for a prospect' },
    { id: 'start-email', icon: 'mail', category: 'Outreach', title: 'Draft an outreach email',
      desc: 'I will ask who it is for, then write it and sign it as you.',
      prompt: 'Draft a tailored outreach email for a prospect' },
    { id: 'start-deck', icon: 'deck', category: 'Presentation', title: 'Build a client deck',
      desc: 'A branded deck with the architecture and recommended next steps.',
      prompt: 'Create a presentation for a prospect' },
  ],
};
