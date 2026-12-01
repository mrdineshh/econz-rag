/**
 * Render-state tests for the real React components (no browser, no DOM).
 * The JSX is bundled with esbuild and rendered with react-dom/server, so these verify what is
 * on screen in each state — they do not exercise clicks or timers (see the README of this task).
 */
import test, { before } from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import os from 'node:os';
import fs from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { createElement as h } from 'react';

const here = path.dirname(fileURLToPath(import.meta.url));
let R; // { html, Turn, MarkdownRenderer, PitchCard }

before(async () => {
  const outfile = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'econz-render-')), 'bundle.mjs');
  await build({
    entryPoints: [path.join(here, 'fixtures', 'render-entry.jsx')],
    outfile,
    bundle: true,
    platform: 'node',
    format: 'esm',
    jsx: 'automatic',
    loader: { '.js': 'jsx' },
    logLevel: 'silent',
    // lib/api.js drags in Firebase; swap it for a stub.
    plugins: [{
      name: 'stub-api',
      setup(b) {
        b.onResolve({ filter: /lib[\\/]api\.js$/ }, () => ({ path: path.join(here, 'fixtures', 'api-stub.js') }));
      },
    }],
    banner: { js: "import { createRequire } from 'module'; const require = createRequire(import.meta.url);" },
  });
  R = await import(pathToFileURL(outfile).href);
});

const chatTurn = (over = {}) => ({
  id: 1,
  user_query: 'hello',
  loading: false,
  response: {
    chat_response: 'Hello there, this is the final answer.',
    user_facing: { formatted_markdown: 'Hello there, this is the final answer.', status_badge: '' },
  },
  ...over,
});

const PITCH = {
  opening: 'Quality escapes cost your plant rework every week.',
  positioning: 'We add computer-vision inspection.',
  discovery_questions: ['How do you inspect today?'],
  value_proposition: 'Consistent inspection between shifts.',
  objection_handling: [],
  differentiation: '',
  close: 'Could we book 30 minutes?',
};

const pitchTurn = (over = {}) => ({
  id: 2,
  user_query: 'Prepare a pitch',
  loading: false,
  deliverable_type: 'PITCH',
  deliverable: { type: 'PITCH', format: 'json', content: PITCH },
  validation: { status: 'PASS', issues: [] },
  source_documents: [{ chunk_id: 'c1' }, { chunk_id: 'c2' }],
  response: { user_facing: { formatted_markdown: 'ignored', status_badge: '' } },
  ...over,
});

const render = (turn, props = {}) => R.html(h(R.Turn, { turn, sessionId: 's1', onSelectPrompt: () => {}, ...props }));

// ── Streaming display ─────────────────────────────────────────────────────────

test('before any content exists the real pipeline stage is shown, not an empty box', () => {
  const out = render({ id: 1, user_query: 'q', loading: true, response: null, stream: { text: '', label: 'Searching the knowledge base' } });
  assert.match(out, /Searching the knowledge base…/);
  assert.match(out, /role="status"/);
});

test('once text is streaming, the answer card shows a typing cursor and no actions yet', () => {
  // Server-side rendering never runs the reveal timer, so this is the very first paint: the
  // reveal starts from zero (the text is not dropped in as a block) and the cursor is present.
  const out = render({ id: 1, user_query: 'q', loading: true, response: null, stream: { text: 'Partial answer so far **bol', label: '' } });
  assert.match(out, /answer-body is-typing/);
  assert.match(out, /aria-busy="true"/);
  assert.doesNotMatch(out, /Partial answer so far/);
  assert.doesNotMatch(out, /Suggested next steps/);
  assert.doesNotMatch(out, /Evidence \(/);
  assert.doesNotMatch(out, /status-pill-badge/);                // no "Evidence-backed" badge before validation
});

test('a finished answer that should animate starts from nothing and keeps the cursor until revealed', () => {
  const out = render(chatTurn({ animate: true }));
  assert.match(out, /answer-body is-typing/);
  assert.doesNotMatch(out, /final answer/);                    // not dropped in as one block
});

test('historical responses are rendered in full immediately and never re-animated', () => {
  const out = render(chatTurn({ animate: false }), { isLatest: true });
  assert.match(out, /Hello there, this is the final answer\./);
  assert.doesNotMatch(out, /is-typing/);
  assert.equal(out.match(/final answer/g).length, 1);          // not duplicated
  assert.doesNotMatch(out, /Suggested next steps/);          // next steps live in the side panel, not the chat
});

test('the chat thread never shows a "Suggested next steps" block', () => {
  const latest = render(chatTurn(), { isLatest: true, onSelectPrompt: () => {} });
  assert.doesNotMatch(latest, /Suggested next steps|follow-up-chip/);
  assert.doesNotMatch(render(chatTurn()), /Suggested next steps|follow-up-chip/);
  assert.doesNotMatch(latest, /2-minute/i);
});

test('cancelled and failed streams show their partial text with an explicit warning, never as success', () => {
  const cancelled = render({ id: 1, user_query: 'q', loading: false, response: null, interrupted: 'cancelled', partialText: 'Half an ans' });
  assert.match(cancelled, /Half an ans/);
  assert.match(cancelled, /Generation stopped\. This answer is incomplete\./);
  assert.doesNotMatch(cancelled, /is-typing|Suggested next steps|status-pill-badge/);

  const failed = render({ id: 1, user_query: 'q', loading: false, response: null, interrupted: 'error', partialText: 'Half an ans' });
  assert.match(failed, /stream-note--error/);
  assert.match(failed, /interrupted and may be incomplete/);
});

test('each turn renders only its own text (no concatenation across turns)', () => {
  const a = render(chatTurn({ id: 1, user_query: 'first', response: { user_facing: { formatted_markdown: 'ANSWER-ONE' } } }));
  const b = render({ id: 2, user_query: 'second', loading: false, response: null, interrupted: 'cancelled', partialText: 'ANSWER-TWO' });
  assert.ok(a.includes('ANSWER-ONE') && !a.includes('ANSWER-TWO'));
  assert.ok(b.includes('ANSWER-TWO') && !b.includes('ANSWER-ONE'));
});

// ── Markdown ──────────────────────────────────────────────────────────────────

test('markdown tables, headings, lists, bold and paragraph breaks are rendered', () => {
  const md = '### Heading\n\nPara one.\n\nPara two with **bold**.\n\n- a\n- b\n\n1. x\n2. y\n\n| Name | Fit |\n|:--|--:|\n| Alpha | **High** |\n| Beta | Low |\n';
  const out = R.html(h(R.MarkdownRenderer, null, md));
  assert.match(out, /<h3[^>]*>Heading<\/h3>/);
  assert.equal(out.match(/<p /g).length, 2);
  assert.match(out, /<ul[^>]*>.*<li[^>]*>a<\/li>.*<\/ul>/);
  assert.match(out, /<ol[^>]*>.*<li[^>]*>x<\/li>.*<\/ol>/);
  assert.match(out, /<table[^>]*>.*<th[^>]*>Name<\/th>.*<th[^>]*text-align:right[^>]*>Fit<\/th>/);
  assert.match(out, /<td[^>]*>Alpha<\/td>/);
  assert.match(out, /<td[^>]*text-align:right[^>]*><strong[^>]*>High<\/strong><\/td>/);
});

// ── Sales pitch controls ──────────────────────────────────────────────────────

test('a generated pitch shows edit / copy / regenerate / revise controls and the revision prompt', () => {
  const out = render(pitchTurn());
  assert.match(out, />Edit</);
  assert.match(out, />Copy</);
  assert.match(out, />Regenerate</);
  assert.match(out, /How would you like to change this pitch\?/);
  assert.match(out, />Revise with AI</);
  assert.doesNotMatch(out, /Save Changes|Cancel/);              // only while editing
  assert.doesNotMatch(out, /2-Minute|2-MINUTE/);                // duration is not hard-coded
  assert.match(out, /Quality escapes cost your plant rework/);
  assert.doesNotMatch(out, /Objection Handling/);               // empty optional section is omitted
  assert.doesNotMatch(out, /Versions/);                         // no history until something changes
});

test('revision input is disabled until text is entered', () => {
  const out = render(pitchTurn());
  assert.match(out, /<button[^>]*disabled=""[^>]*>Revise with AI<\/button>/);
});

test('pitch edits stay in this turn: another turn is unaffected', () => {
  const edited = { ...PITCH, close: 'EDITED CLOSE' };
  const history = { versions: [{ id: 'v1', content: PITCH, kind: 'generated' }, { id: 'v2', content: edited, kind: 'edited' }], currentId: 'v2', seq: 2 };
  const a = render(pitchTurn({ id: 2, pitchHistory: history }));
  const b = render(pitchTurn({ id: 3 }));
  assert.match(a, /EDITED CLOSE/);
  assert.match(a, /Versions/);
  assert.match(a, /kept for this session only/);
  assert.doesNotMatch(b, /EDITED CLOSE/);
  assert.match(b, /Could we book 30 minutes\?/);
});

test('ordinary chat answers get no revise controls, and other deliverables get their own, not the pitch\'s', () => {
  const chat = render(chatTurn());
  assert.doesNotMatch(chat, /Revise with AI|>Edit<|Regenerate/);

  const email = render({
    id: 4, user_query: 'draft an email', loading: false,
    deliverable_type: 'EMAIL',
    deliverable: { type: 'EMAIL', format: 'json', content: { subject: 'S', greeting: 'Hi', body: 'Body text', cta: 'Call?', sign_off: 'Bye' } },
    validation: { status: 'PASS', issues: [] }, response: { user_facing: { formatted_markdown: 'x' } },
  });
  assert.match(email, /Revise with AI/);
  assert.match(email, /How would you like to change this email\?/);
  assert.doesNotMatch(email, /How would you like to change this pitch|>Edit</);      // no manual edit, no pitch wording
});

test('a pitch that failed validation is not presented as a deliverable', () => {
  const out = render(pitchTurn({ validation: { status: 'FAIL', issues: ['Unsupported figure'] }, deliverable: null }));
  assert.doesNotMatch(out, /Revise with AI|Quality escapes cost/);
});

// ── Error states, retry, safety ───────────────────────────────────────────────

test('a server-side failure shows the real message with a Retry, not the offline notice', () => {
  const turn = { id: 9, user_query: 'q', loading: false, response: null, interrupted: 'error',
    errorMessage: 'Query too long.', errorIssues: ['max 8000 characters'], partialText: '' };
  const out = render(turn, { onRetryTurn: () => {} });
  assert.match(out, /Query too long\./);
  assert.match(out, /max 8000 characters/);
  assert.match(out, />Retry</);
  assert.doesNotMatch(out, /Service Temporarily Unavailable/);
});

test('a stopped answer can be retried; without a handler there is no dangling button', () => {
  const turn = { id: 9, user_query: 'q', loading: false, response: null, interrupted: 'cancelled', partialText: 'Half' };
  assert.match(render(turn, { onRetryTurn: () => {} }), />Retry</);
  assert.doesNotMatch(render(turn), />Retry</);
});

test('the offline notice offers a Retry', () => {
  const turn = chatTurn({ offline: true, response: { user_facing: { formatted_markdown: '### Service Temporarily Unavailable\nUnable to reach the backend service.', status_badge: 'Offline / Disconnected' } } });
  assert.match(render(turn, { onRetryTurn: () => {} }), />Retry</);
});

test('a deliverable that failed validation says so, with reasons, instead of silently showing plain text', () => {
  const turn = pitchTurn({ validation: { status: 'FAIL', issues: ['Unsupported figure(s) not found in the provided evidence: [\'45%\']'] }, deliverable: null });
  const out = render(turn, { onRetryTurn: () => {} });
  assert.match(out, /could not be validated, so it was not produced/);
  assert.match(out, /Unsupported figure/);
  assert.match(out, />Try again</);
  assert.doesNotMatch(out, /Revise with AI/);
});

test('model/KB text cannot create a clickable javascript: link', () => {
  const out = R.html(h(R.MarkdownRenderer, null,
    'Click [bad](javascript:alert(1)) or [data](data:text/html;base64,AAAA) or [ok](https://example.com/x) or [rel](/docs).'));
  assert.doesNotMatch(out, /javascript:/i);
  assert.doesNotMatch(out, /data:text/i);
  assert.match(out, /<a [^>]*href="https:\/\/example\.com\/x"[^>]*rel="noopener noreferrer"/);
  assert.match(out, /href="\/docs"/);
  assert.match(out, /Click bad\S* or data or/);                 // labels survive as plain text, no <a>
  assert.equal((out.match(/<a /g) || []).length, 2);            // only the https and relative links
});

test('two pitch cards on one page never share element ids', () => {
  const a = render(pitchTurn({ id: 2 }));
  const b = render(pitchTurn({ id: 3 }));
  const ids = (html) => [...html.matchAll(/ id="([^"]+)"/g)].map((m) => m[1]);
  const within = (html) => new Set(ids(html)).size === ids(html).length;
  assert.ok(within(a) && within(b));
  assert.match(a, /htmlFor|for="[^"]+-revise"/);
});

// ── Honest badges ─────────────────────────────────────────────────────────────

test('a conversational reply is never badged "Evidence-backed"', () => {
  // server shape for CHAT: chat_response set, empty badge
  const out = render(chatTurn());
  assert.match(out, /final answer/);
  assert.doesNotMatch(out, /status-pill-badge/);
  assert.doesNotMatch(out, /Evidence-backed/);
});

test('"send this to the team" is offered only for attached material the library has nothing close to', () => {
  const answer = (badge, attachments) => ({
    id: 9, user_query: 'find me relevant use cases for this', loading: false, retrieval_verdict: 'MATCH', attachments,
    response: { rag_response: 'Body', user_facing: { formatted_markdown: 'Body text here', status_badge: badge } },
  });
  const files = [{ name: 'brief.txt', text: 'Customer brief: a tea estate wants a picker app.' }];
  assert.match(render(answer('Out of Scope', files)), /Send this to the team as a proposed new case/);
  assert.match(render(answer('Ideas from existing capabilities', files)), /Send this to the team/);
  assert.doesNotMatch(render(answer('Out of Scope', undefined)), /Send this to the team/);          // nothing was attached
  assert.doesNotMatch(render(answer('Grounded Case Library', files)), /Send this to the team/);     // the library covered it
  assert.doesNotMatch(render(answer('Out of Scope', [{ name: 'empty.txt', text: '' }])), /Send this to the team/);
});

test('a knowledge-base answer shows the badge the server computed, and falls back only when absent', () => {
  const rag = (badge) => ({
    id: 5, user_query: 'q', loading: false, retrieval_verdict: 'MATCH',
    response: { rag_response: 'Body', user_facing: { formatted_markdown: 'Body text here', status_badge: badge } },
  });
  assert.match(render(rag('Capability overview')), /Capability overview/);
  assert.match(render(rag('Grounded Case Library')), /Grounded Case Library/);
  assert.match(render(rag('')), /Evidence-backed/);              // legacy payloads without a badge
});

// ── Follow-up suggestions and the removed evidence panel ──────────────────────

test('server suggestions are not drawn in the chat (the drawer above the chat box owns them)', () => {
  const out = render(chatTurn({ response: { suggestions: [{ label: 'More on Quality', prompt: 'Tell me more about Quality' }] } }),
    { isLatest: true, onSelectPrompt: () => {} });
  assert.doesNotMatch(out, /Suggested next steps|More on Quality|Draft sales outreach email/);
});

test('no evidence button or evidence panel anywhere in a conversation turn', () => {
  const rag = {
    id: 7, user_query: 'q', loading: false,
    response: { rag_response: 'Body', user_facing: { formatted_markdown: 'Body text', status_badge: 'Grounded Case Library' },
      provenance: { evidence_drawer: [{ chunk_id: 'c1' }, { chunk_id: 'c2' }] } },
    related_files: [{ doc_id: 'd1' }], source_documents: [{ chunk_id: 'c1' }],
  };
  const out = render(rag, { isLatest: true });
  assert.doesNotMatch(out, /Evidence \(|View Evidence|btn-evidence/);
  assert.match(out, /Grounded Case Library/);                   // the badge stays
});

test('the top bar has no evidence toggle, just the sidebar button and the title', () => {
  const out = R.html(h(R.TopBar, { activeSession: { id: 's', title: 'My chat' }, onToggleSidebar: () => {}, onRenameSession: () => {} }));
  assert.match(out, /My chat/);
  assert.match(out, /Toggle sidebar/);
  assert.doesNotMatch(out, /Evidence|Trace|btn-toggle-context/);
});


// ── Glass UI rewrite: composer, sidebar, profile page ─────────────────────────

test('the composer has no hint line under it', () => {
  const out = R.html(h(R.Composer, { value: '', onChange: () => {}, onSubmit: () => {}, disabled: false }));
  assert.match(out, /composer-card/);
  assert.doesNotMatch(out, /composer-footer-hints|to send|Grounded against|auto-synthesizer|hint-item/i);
});

test('the sidebar is only about conversations: no Google Drive block and no user footer', () => {
  const sessions = [{ id: 's1', title: 'First chat', turns: [{ id: 1 }], turnCount: 1 }];
  const out = R.html(h(R.Sidebar, { isOpen: true, sessions, activeSessionId: 's1', onNewChat: () => {}, onSelectSession: () => {}, onDeleteSession: () => {}, onRenameSession: () => {} }));
  assert.match(out, /New Conversation/);
  assert.match(out, /First chat/);
  assert.doesNotMatch(out, /Google Drive|Sign out|sidebar-footer|sidebar-drive/);
});

const sidebarProps = { sessions: [{ id: 's1', title: 'First chat', turns: [{ id: 1 }], turnCount: 1 }], activeSessionId: 's1', onNewChat: () => {}, onSelectSession: () => {}, onDeleteSession: () => {}, onRenameSession: () => {}, onToggle: () => {} };

test('the sidebar folds with its own arrow, and the recent chats fold under their heading', () => {
  const open = R.html(h(R.Sidebar, { ...sidebarProps, isOpen: true }));
  assert.match(open, /class="sidebar-toggle"[^>]*aria-expanded="true"[^>]*aria-label="Collapse sidebar"/);
  assert.match(open, /class="recent-toggle"[^>]*aria-expanded="true"/);
  const rail = R.html(h(R.Sidebar, { ...sidebarProps, isOpen: false }));
  assert.match(rail, /class="sidebar collapsed"/);
  assert.match(rail, /aria-label="Open sidebar"/);                      // the way back stays on screen
});

test('follow-up questions: at most four, folded to a tab at the right edge, with a count until they are looked at', () => {
  const turn = { response: { suggestions: [1, 2, 3, 4, 5, 6].map((n) => ({ label: `L${n}`, prompt: `Question ${n}?` })) } };
  assert.deepEqual(R.questionsOf(turn), ['Question 1?', 'Question 2?', 'Question 3?', 'Question 4?']);
  assert.deepEqual(R.questionsOf(null), []);
  const closed = R.html(h(R.SuggestionDrawer, { questions: R.questionsOf(turn) }));
  assert.match(closed, /class="suggest-tab"/);
  assert.match(closed, /Suggested questions/);
  assert.match(closed, /class="suggest-badge" aria-label="4 new">4</);
  assert.doesNotMatch(closed, /Question 1\?/);                          // folded until asked for
  const open = R.html(h(R.SuggestionDrawer, { questions: R.questionsOf(turn), defaultOpen: true }));
  assert.match(open, /<aside class="suggest" aria-label="Suggested questions">/);
  assert.equal((open.match(/class="suggest-item"/g) || []).length, 4);
  assert.doesNotMatch(open, /L1|Sources|Evidence/);                      // questions only
});

test('while an answer is prepared the tab shows it is working; with nothing to offer it is not there', () => {
  const busy = R.html(h(R.SuggestionDrawer, { questions: [], busy: true }));
  assert.match(busy, /Finding follow-up questions/);
  assert.match(busy, /suggest-pulse/);
  assert.match(R.html(h(R.SuggestionDrawer, { questions: [], busy: true, defaultOpen: true })), /suggest-wait/);
  assert.equal(R.html(h(R.SuggestionDrawer, { questions: [] })), '');
});

test('the conversation list shows the short names it is given, one line each, with the open one marked', () => {
  const sessions = [
    { id: 's1', title: 'Use cases for HRM', turns: [{ id: 1 }], turnCount: 1 },
    { id: 's2', title: 'Presentation on remote patient monitoring', turns: [{ id: 1 }], turnCount: 1 },
  ];
  const out = R.html(h(R.Sidebar, { isOpen: true, sessions, activeSessionId: 's1', onNewChat: () => {}, onSelectSession: () => {}, onDeleteSession: () => {}, onRenameSession: () => {} }));
  assert.match(out, /Use cases for HRM/);
  assert.match(out, /history-item-wrap active/);
  assert.equal((out.match(/class="history-item-text"/g) || []).length, 2);              // the text is a single clipped line (ellipsis in the stylesheet)
});

test('the account button sits at the foot of the sidebar (and the sidebar still works without a user)', () => {
  const withProfile = R.html(h(R.Sidebar, { ...sidebarProps, isOpen: true, user: { displayName: 'Vaishnavi N', email: 'v@econz.net' }, driveConnected: true, onOpenProfile: () => {} }));
  assert.match(withProfile, /id="profile-btn"/);
  assert.match(withProfile, /Open profile/);
  assert.match(withProfile, /Vaishnavi N/);
  assert.ok(withProfile.indexOf('history-list') < withProfile.indexOf('id="profile-btn"'));
  assert.doesNotMatch(R.html(h(R.Sidebar, { ...sidebarProps, isOpen: true })), /profile-btn/);
  assert.doesNotMatch(R.html(h(R.TopBar, { activeSession: { id: 's', title: 'My chat' }, onToggleSidebar: () => {}, onRenameSession: () => {} })), /profile-btn/);
});

const profilePage = (props = {}) => R.html(h(R.ProfilePage, { open: true, user: { displayName: 'Vaishnavi N', email: 'v@econz.net' }, driveStatus: { connected: false }, conversationCount: 4, ...props }));

test('the profile page holds the account, role, theme, Google Drive and sign out', () => {
  const off = profilePage({ role: 'Account Executive', theme: 'dark' });
  assert.match(off, /aria-label="Profile"/);
  assert.match(off, /Vaishnavi N/);
  assert.match(off, /v@econz\.net/);
  assert.match(off, /value="Account Executive"/);
  assert.match(off, /class="is-on" aria-pressed="true"[^>]*>(<svg[\s\S]*?<\/svg>)? Dark</);
  assert.match(off, /Not connected/);
  assert.match(off, />Connect Google Drive</);
  assert.match(off, /Sign out/);
  assert.match(off, />4</);
  const on = profilePage({ driveStatus: { connected: true, google_account_email: 'drive@econz.net' } });
  assert.match(on, /drive@econz\.net/);
  assert.match(on, /Disconnect Google Drive/);
  assert.equal(profilePage({ open: false }), '');
});

test('the welcome screen keeps all four starting points under the logo mark, with no badge or extra sparkle', () => {
  const out = R.html(h(R.EmptyState, { onSelectPrompt: () => {} }));
  assert.match(out, /class="brand-svg brand-mark empty-state-mark"/);
  assert.equal((out.match(/class="brand-accent"/g) || []).length, 1);          // one sparkle: the logo's own
  assert.doesNotMatch(out, /empty-state-(orb|badge)|badge-sparkle/);
  for (const id of ['start-usecases', 'start-pitch', 'start-email', 'start-deck']) assert.match(out, new RegExp(id));
});


// ── Revise / regenerate on the email, document and presentation cards ─────────

const EMAIL_CONTENT = { subject: 'Cut downtime', greeting: 'Hi Priya,', body: 'Original body text.', cta: 'Call?', sign_off: 'Best,' };
const REVISED_EMAIL = { ...EMAIL_CONTENT, body: 'The REVISED body text.' };
const panel = (props = {}) => R.html(h(R.RevisableDeliverable, {
  type: 'EMAIL', data: EMAIL_CONTENT, sessionId: 's1', originalQuery: 'email for plant managers', chunkIds: ['c1'],
  children: ({ content, files }) => h('div', { className: 'probe' }, `${content.body}|${files.docxFile || ''}|${files.pptxFile || ''}`),
  ...props,
}));

test('the panel shows the current card plus Revise with AI and Regenerate', () => {
  const out = panel();
  assert.match(out, /Original body text\./);
  assert.match(out, /How would you like to change this email\?/);
  assert.match(out, />Revise with AI</);
  assert.match(out, />Regenerate</);
  assert.doesNotMatch(out, /Versions|kept for this session only/);        // nothing changed yet
});

test('Revise with AI is disabled until there is an instruction', () => {
  assert.match(panel(), /<button[^>]*disabled=""[^>]*>Revise with AI</);
});

test('the wording follows the kind of deliverable', () => {
  const doc = panel({ type: 'DOCUMENT', data: { executive_summary: 'x' } });
  assert.match(doc, /change this document\?/);
  const onePager = panel({ type: 'DOCUMENT', data: { executive_summary: 'x', _format: 'one_pager' } });
  assert.match(onePager, /change this one-pager\?/);
  assert.match(panel({ type: 'PRESENTATION', data: { slides: [] } }), /change this presentation\?/);
});

test('after a revision the card shows the NEW content and the NEW file, and the history says so', () => {
  const history = {
    versions: [
      { id: 'v1', content: EMAIL_CONTENT, kind: 'generated' },
      { id: 'v2', content: REVISED_EMAIL, kind: 'ai-revision', note: 'shorter', files: { docxFile: 'new.docx', pptxFile: null } },
    ],
    currentId: 'v2', seq: 2,
  };
  const out = panel({ history });
  assert.match(out, /The REVISED body text\./);
  assert.doesNotMatch(out, /Original body text\./);
  assert.match(out, /new\.docx/);                                          // the card gets the rebuilt file
  assert.match(out, /Versions/);
  assert.match(out, /kept for this session only/);
});

test('switching back to the original shows the original content and the turn\'s own files', () => {
  const history = {
    versions: [
      { id: 'v1', content: EMAIL_CONTENT, kind: 'generated' },
      { id: 'v2', content: REVISED_EMAIL, kind: 'ai-revision', files: { docxFile: 'new.docx' } },
    ],
    currentId: 'v1', seq: 2,
  };
  const out = panel({ history, files: { docxFile: 'original.docx' } });
  assert.match(out, /Original body text\.\|original\.docx/);
  assert.doesNotMatch(out, /new\.docx/);
});

test('the email, document and presentation turns each get the panel; a one-slide card does not', () => {
  const turn = (type, content, over = {}) => ({
    id: 10, user_query: 'make it', loading: false, deliverable_type: type,
    deliverable: { type, format: 'json', content }, validation: { status: 'PASS', issues: [] },
    response: { user_facing: { formatted_markdown: 'x' }, docx_filename: 'a.docx', pptx_filename: 'a.pptx' },
    source_documents: [{ chunk_id: 'c1' }], ...over,
  });
  assert.match(render(turn('EMAIL', EMAIL_CONTENT)), /Revise with AI/);
  assert.match(render(turn('DOCUMENT', { executive_summary: 'Summary text here.' })), /change this document\?/);
  assert.match(render(turn('PRESENTATION', { slides: [{ slide_type: 'title_slide', title: 'T' }] })), /change this presentation\?/);
  assert.doesNotMatch(render(turn('ONE_SLIDE', { slides: [] })), /Revise with AI/);
});

test('a revised pitch still uses the pitch card, not the generic panel', () => {
  const out = render(pitchTurn());
  assert.match(out, /How would you like to change this pitch\?/);
  assert.doesNotMatch(out, /revise-panel/);
});


// ── Message box: Enter sends, Shift+Enter is a new line ───────────────────────

test('the message box is a multi-line text area, not a single-line input', () => {
  const out = R.html(h(R.Composer, { value: 'line one\nline two', onChange: () => {}, onSubmit: () => {}, disabled: false }));
  assert.match(out, /<textarea[^>]*id="pitch-input"/);
  assert.doesNotMatch(out, /<input[^>]*id="pitch-input"/);
  assert.match(out, /line one\nline two/);                       // a typed new line is kept
});

test('Enter sends the message; Shift+Enter, and Enter while composing text, do not', () => {
  const key = (over) => ({ key: 'Enter', shiftKey: false, nativeEvent: { isComposing: false }, ...over });
  assert.equal(R.isSubmitKey(key({})), true);
  assert.equal(R.isSubmitKey(key({ shiftKey: true })), false);                       // new line
  assert.equal(R.isSubmitKey(key({ nativeEvent: { isComposing: true } })), false);    // choosing an IME candidate
  assert.equal(R.isSubmitKey(key({ key: 'a' })), false);
  assert.equal(R.isSubmitKey({ key: 'Enter', shiftKey: false }), true);               // no nativeEvent: still sends
});

test('the sign-in page is split: a short explanation on the left, the sign-in box on the right', () => {
  const out = R.html(h(R.AuthGate, { onLogin: () => {} }));
  assert.match(out, /id="google-login-btn"/);                                   // signing in is still the main action
  assert.match(out, /<aside[^>]*aria-label="About Repository AI"/);        // the explanation is its own labelled region
  assert.match(out, /<main[^>]*class="login-side"/);                            // and the sign-in box is the main content
  assert.match(out, /<h1[^>]*>Sign in to Repository AI<\/h1>/);
  assert.match(out, /What it does/);
  assert.match(out, /How it helps/);
  assert.equal((out.match(/class="login-benefit"/g) || []).length, 4);          // kept to four short points
  assert.doesNotMatch(out, /How it works|login-step/);                          // no long step-by-step section
  for (const point of [/Find the right use case/, /customer&#x27;s file/, /Create sales material/, /Stay grounded/]) {
    assert.match(out, point);
  }
  // left to right: the explanation comes first in the page, the sign-in box second
  assert.ok(out.indexOf('login-about') < out.indexOf('google-login-btn'));
});

test('the sign-in page shows the logo and who to ask for help, and no sample answer', () => {
  const out = R.html(h(R.AuthGate, { onLogin: () => {} }));
  assert.match(out, /<svg class="brand-svg brand-lockup login-logo"[^>]*aria-label="Repository AI\. Knowledge\. Smarter\. Together\."/);
  assert.doesNotMatch(out, /Illustrative example|login-example/);               // the explanation stays minimal
  assert.match(out, /Trouble signing in\? Contact your administrator\./);
  assert.doesNotMatch(out, /role="alert"/);                                     // no error unless there is one
});

test('while signing in the button says so and cannot be pressed again', () => {
  const idle = R.html(h(R.AuthGate, { onLogin: () => {} }));
  assert.match(idle, /Sign in with Google/);
  assert.doesNotMatch(idle, /disabled=""/);
  const busy = R.html(h(R.AuthGate, { onLogin: () => {}, signingIn: true }));
  assert.match(busy, /Signing in…/);
  const button = busy.match(/<button[^>]*id="google-login-btn"[^>]*>/)[0];        // the sign-in button itself
  assert.match(button, /disabled=""/);
  assert.match(button, /aria-busy="true"/);
  assert.match(busy, /class="login-spinner"/);
});

test('a sign-in problem is shown on the card as an alert, in plain words', () => {
  const out = R.html(h(R.AuthGate, { onLogin: () => {}, error: 'Please sign in with your work account (@econz.net).' }));
  assert.match(out, /<p class="login-error" role="alert">Please sign in with your work account \(@econz\.net\)\.<\/p>/);
});

test('a deliverable built on ideas or the user\'s own file shows the proposal notice; an ordinary one does not', () => {
  const email = (response) => render({
    id: 30, user_query: 'draft an email', loading: false, deliverable_type: 'EMAIL',
    deliverable: { type: 'EMAIL', format: 'json', content: { subject: 'S', greeting: 'Hi', body: 'Body text', cta: 'Call?', sign_off: 'Bye' } },
    validation: { status: 'PASS', issues: [] }, response: { user_facing: { formatted_markdown: 'x' }, ...response },
  });
  const notice = 'This is a proposal concept built from existing capabilities, not a delivered Econz solution.';
  assert.match(email({ proposal_notice: notice }), /proposal concept built from existing capabilities/);
  assert.doesNotMatch(email({}), /proposal concept/);
});


// ── The little robot ──────────────────────────────────────────────────────────

const composer = (props = {}) => R.html(h(R.Composer, { value: '', onChange: () => {}, onSubmit: () => {}, ...props }));

test('the robot is perched on the chat bar and rests while nothing is happening', () => {
  const out = composer();
  assert.match(out, /composer-stage/);
  assert.match(out, /class="robot robot-idle/);
  assert.match(out, /aria-label="What is the assistant doing\?"/);
});

test('the robot beside the chat bar follows the real stage while an answer is prepared', () => {
  assert.match(composer({ generating: true, stage: 'checking', stageLabel: 'Checking the library covers this topic' }), /robot robot-check/);
  assert.match(composer({ generating: true, stage: 'understanding' }), /robot robot-read/);
  assert.match(composer({ generating: true, stage: 'drafting' }), /robot robot-write/);
});

test('the robot watches while the person types or a file is being read', () => {
  assert.match(composer({ value: 'give me use cases' }), /robot robot-read/);
  assert.match(composer({ attachments: [{ id: 1, name: 'a.pdf', status: 'reading' }] }), /robot robot-read/);
});

test('the progress line keeps its text status and the welcome screen its orb (the robot lives beside the chat bar only)', () => {
  const out = render({ id: 1, user_query: 'q', loading: true, response: null, stream: { text: '', stage: 'checking', label: 'Checking the library covers this topic' } });
  assert.match(out, /Checking the library covers this topic…/);
  assert.doesNotMatch(out, /class="robot /);
  assert.doesNotMatch(R.html(h(R.EmptyState, { onSelectPrompt: () => {} })), /class="robot /);
});

test('the robot is inside the chat box, at its left: small, fixed, and so never over the conversation', () => {
  const out = composer();
  assert.match(out, /<div class="composer-card"[^>]*><span class="composer-robot">/);   // the first thing in the box
  assert.match(out, /style="width:40px;height:50px"/);                                 // small (the mascot is a quarter taller than wide)
  assert.doesNotMatch(out, /Drag me|is-floating|is-dragging/);                          // no dragging
  const withAttach = composer({ onAttachFiles: () => {} });
  assert.ok(withAttach.indexOf('composer-robot') < withAttach.indexOf('id="attach-btn"') && withAttach.indexOf('id="attach-btn"') < withAttach.indexOf('id="pitch-input"'));   // robot, attach, text
});

test('the ingestion page renders closed as nothing and open as a page in the main area that loads its status', () => {
  assert.equal(R.html(h(R.AdminIngestionPanel, { open: false, onClose: () => {} })), '');
  const out = R.html(h(R.AdminIngestionPanel, { open: true, onClose: () => {} }));
  assert.match(out, /<section class="admin-page ingest-page" aria-label="Knowledge ingestion">/);
  assert.doesNotMatch(out, /role="dialog"|profile-backdrop/);                      // not an overlay any more
  assert.match(out, /Loading\.\.\./);
});

// ── Admin / User tag, and the administrator's tools in the profile ───────────────────────────────────────────────────────────

const menu = (props = {}) => R.html(h(R.UserMenu, { user: { displayName: 'Asha', email: 'asha@econz.net' }, ...props }));

test('the account menu points to the profile and requests; only an administrator gets the console', () => {
  const user = menu();
  for (const item of ['Profile', 'My requests', 'Light', 'Dark', 'System', 'Sign out']) assert.match(user, new RegExp(item));
  assert.doesNotMatch(user, /Admin console/);
  assert.match(menu({ isAdmin: true, adminWaiting: 3 }), /Admin console[\s\S]*class="menu-badge">3</);
  assert.match(menu({ isAdmin: false }), /role="menu"/);
});

test('the account page tags a standard account as a User and an administrator as Admin', () => {
  assert.match(profilePage(), /role-tag role-tag--user/);
  assert.match(profilePage({ isAdmin: true }), /role-tag role-tag--admin/);
});

test('my requests shows how each one was logged, whether it was added, the team note, and marks a new answer', () => {
  const mine = [
    { id: 1, request: 'Hospital waiting times', status: 'handled', note: 'Added under Healthcare.', source: 'automatic' },
    { id: 2, request: 'Warehouse routes', status: 'open', note: '', source: 'sent' },
  ];
  const out = profilePage({ tab: 'requests', myRequests: mine, seenRequests: [] });
  assert.match(out, /aria-label="Your requests"/);
  assert.match(out, /Logged automatically/);
  assert.match(out, /Sent by you/);
  assert.match(out, /pill--on">Added to library</);
  assert.match(out, /Added under Healthcare\./);
  assert.match(out, /pill--off">Waiting</);
  assert.match(out, /my-request-new">New</);
  assert.doesNotMatch(profilePage({ tab: 'requests', myRequests: mine, seenRequests: [1] }), /my-request-new/);
  assert.match(profilePage({ tab: 'requests', myRequests: [] }), /logged here automatically/);
  assert.match(profilePage({ tab: 'requests', onSubmitRequest: () => {} }), /Ask for a use case/);
});

test('the console has three tabs with what is waiting, and none when nothing is', () => {
  const busy = R.html(h(R.ConsoleTabs, { tab: 'requests', onTab: () => {}, openRequests: 3, openBugs: 2, ingestion: { candidate_ready: true } }));
  assert.match(busy, /Knowledge[\s\S]*Ready to publish/);
  assert.match(busy, /aria-label="3 waiting"/);
  assert.match(busy, /aria-label="2 open"/);
  assert.match(busy, /aria-selected="true" class="is-on"[^>]*>[\s\S]*?Requests/);
  assert.doesNotMatch(R.html(h(R.ConsoleTabs, { tab: 'bugs', onTab: () => {} })), /tab-count/);
});

test('the sidebar has ONE bug-report entry, the same for users and administrators, and no administrator tools', () => {
  const out = R.html(h(R.Sidebar, { ...sidebarProps, isOpen: true }));
  assert.equal((out.match(/side-pill-label">Report a bug</g) || []).length, 1);
  assert.doesNotMatch(out, /role="dialog"/);                                      // the form is a pop-up, closed until asked for
  assert.doesNotMatch(out, /Bug reports|Admin console|Administrator|Google Drive|Sign out/);
});

test('"Report a bug" opens as a pop-up with the description, screenshots, Cancel and Send', () => {
  const out = R.html(h(R.BugReport, { defaultOpen: true }));
  assert.match(out, /class="modal-backdrop"/);
  assert.match(out, /role="dialog" aria-modal="true" aria-labelledby="bug-title"/);
  assert.match(out, /What went wrong\?/);
  assert.match(out, /Add screenshot/);
  assert.match(out, />Cancel</);
  assert.match(out, />Send report</);
});

test('the three administrator tools are pages in the main area, closed as nothing', () => {
  for (const [Panel, label] of [[R.AdminIngestionPanel, 'Knowledge ingestion'], [R.AdminRequestsPanel, 'Use case requests'], [R.AdminBugsPanel, 'Bug reports']]) {
    assert.equal(R.html(h(Panel, { open: false, onClose: () => {} })), '');
    const out = R.html(h(Panel, { open: true, onClose: () => {} }));
    assert.match(out, new RegExp(`<section class="admin-page[^"]*" aria-label="${label}">`));
    assert.doesNotMatch(out, /role="dialog"|profile-backdrop|Back to chat/);
  }
});

test('the top bar shows the open page: its icon, title and subtitle instead of the conversation title', () => {
  const props = { activeSession: { id: 's', title: 'My chat' }, onToggleSidebar: () => {}, onRenameSession: () => {} };
  const out = R.html(h(R.TopBar, { ...props, page: { icon: 'inbox', title: 'Use Case Requests', subtitle: 'Review and manage incoming use case requests from your users.' } }));
  assert.match(out, /<h1 class="top-bar-page-title">Use Case Requests<\/h1>/);
  assert.match(out, /Review and manage incoming use case requests/);
  assert.doesNotMatch(out, /My chat/);
  assert.match(R.html(h(R.TopBar, props)), /My chat/);                              // without a page, the conversation title as before
});

test('the two list pages have tabs with counts, a search box, a filter and a friendly empty state', () => {
  const out = R.html(h(R.PageEmpty, { kind: 'shield', title: 'No open bug reports', text: 'New bug reports will appear here.' }));
  assert.match(out, /No open bug reports/);
  assert.match(out, /New bug reports will appear here\./);
  assert.match(out, /<svg class="page-empty-art"/);
  const bar = R.html(h(R.PageToolbar, {
    tabs: [{ key: 'open', label: 'Open', count: 3 }, { key: 'all', label: 'All', count: 7 }], tab: 'open', onTab: () => {},
    search: '', onSearch: () => {}, searchLabel: 'Search requests...', filters: [['all', 'All types'], ['ideas', 'Given ideas']], filter: 'all', onFilter: () => {}, onRefresh: () => {},
  }));
  assert.match(bar, /aria-selected="true"[^>]*>Open <span class="admin-tab-count">3<\/span>/);
  assert.match(bar, /placeholder="Search requests\.\.\."/);
  assert.match(bar, /<option value="ideas">Given ideas<\/option>/);
  assert.match(bar, /aria-label="Refresh"/);
});

test('the sidebar carries the full logo and the mark for when it is folded, both naming the app', () => {
  for (const isOpen of [true, false]) {
    const out = R.html(h(R.Sidebar, { ...sidebarProps, isOpen }));
    assert.match(out, /<svg class="brand-svg brand-logo brand-full"[^>]*role="img" aria-label="Repository AI"/);
    assert.match(out, /<svg class="brand-svg brand-mark brand-compact"[^>]*role="img" aria-label="Repository AI"/);
    assert.doesNotMatch(out, /Econz/);
  }
});

test('an answer is signed with the logo mark and the new name', () => {
  const out = render(chatTurn({}));
  assert.match(out, /class="brand-svg brand-mark assistant-avatar"[^>]*aria-hidden="true"/);
  assert.match(out, /<span class="assistant-name">Repository AI<\/span>/);
});

test('the profile button carries its own alert dot for the tools that moved into it', () => {
  const props = { ...sidebarProps, isOpen: true, user: { displayName: 'A', email: 'a@econz.net' }, onOpenProfile: () => {} };
  const withAlert = R.html(h(R.Sidebar, { ...props, profileAlertCount: 4 }));
  assert.match(withAlert, /Open profile \(4 waiting for you\)/);
  assert.match(withAlert, /profile-btn[\s\S]*alert-dot/);
  assert.doesNotMatch(R.html(h(R.Sidebar, props)), /alert-dot/);                                            // nothing waiting: no dot
  const bar = { activeSession: { id: 's', title: 'My chat' }, onToggleSidebar: () => {}, onRenameSession: () => {} };
  assert.match(R.html(h(R.TopBar, { ...bar, alert: true })), /alert-dot/);                                  // seen even while the sidebar is away
});

// ── The mascot: Concept B, the Insight Buddy ─────────────────────────────────────────────────────────────────────────────────

const mascot = (props = {}) => R.html(h(R.Robot, props));

test('the mascot is the Insight Buddy: a floating bar chart beside its visor and a tablet it holds, in every look', () => {
  for (const props of [{ mood: 'idle' }, { mood: 'read' }, { mood: 'write' }, { mood: 'idle', celebrate: true }]) {
    const out = mascot(props);
    assert.match(out, /class="robot-chart"/);
    assert.match(out, /class="robot-tablet"/);
    assert.equal((out.match(/class="robot-chart-bar"/g) || []).length, 4);
  }
});

test('the four looks differ: open eyes, arched eyes with thinking dots, a sound wave, and happy eyes with a tick', () => {
  const idle = mascot({ mood: 'idle' });
  assert.match(idle, /robot-face-idle/);
  assert.doesNotMatch(idle, /robot-think-dots|robot-wavebar|robot-success-tick/);
  const thinking = mascot({ mood: 'search' });
  assert.match(thinking, /robot-face-thinking/);
  assert.match(thinking, /robot-think-dots/);
  const generating = mascot({ mood: 'write' });
  assert.equal((generating.match(/class="robot-wavebar"/g) || []).length, 5);
  const success = mascot({ mood: 'idle', celebrate: true });
  assert.match(success, /robot-face-success/);
  assert.match(success, /robot-success-tick/);
});

test('the mascot is a button with a plain label and gradients that are unique per copy', () => {
  const out = mascot({ mood: 'check' });
  assert.match(out, /<button[^>]*class="robot robot-check robot-face-thinking"/);
  assert.match(out, /aria-label="What is the assistant doing\?"/);
  const two = R.html(h('div', null, h(R.Robot, {}), h(R.Robot, {})));
  const ids = two.match(/id="(robot[^"]*-shell)"/g);
  assert.equal(ids.length, 2);
  assert.notEqual(ids[0], ids[1]);
});