import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { buildContext, latestAnsweredTurn, friendlyTitle, friendlyLabel, keyFacts } from '../src/lib/contextData.js';

const md = [
  '### Dynamic Pricing',
  '- **Challenge:** Prices lag the market.',
  '- **Outcome:** Margins rose by 4%. Teams reprice daily.',
  '### Claims Triage',
  '- **Outcome:** Faster handling.',
].join('\n');

const turn = {
  related_files: [{ title: 'x', industry: 'google_workspace' }],
  response: {
    suggestions: [{ label: 'Build a one-pager', prompt: 'Create a one-pager', icon: 'file' }, { label: '', prompt: 'x' }],
    user_facing: { status_badge: 'Evidence-backed', formatted_markdown: md },
    provenance: { evidence_drawer: [
      { document_title: 'CLD-007_Cloud_Disaster_Recovery.pdf', industry: 'cloud' },
      { document_title: 'CLD-007_Cloud_Disaster_Recovery.pdf', industry: 'cloud' },
    ] },
  },
};

test('titles and labels are made readable', () => {
  assert.equal(friendlyTitle('CLD-007_Cloud_Disaster_Recovery_Modernization.pdf'), 'Cloud Disaster Recovery Modernization');
  assert.equal(friendlyLabel('google_workspace'), 'Google Workspace');
  assert.equal(friendlyLabel('AI & GenAI'), 'AI & GenAI');
});

test('key facts are the first sentence of each Outcome', () => {
  assert.deepEqual(keyFacts(md), [
    { label: 'Dynamic Pricing', text: 'Margins rose by 4%.' },
    { label: 'Claims Triage', text: 'Faster handling.' },
  ]);
});

test('context is built from backend data only', () => {
  const ctx = buildContext(turn);
  assert.deepEqual(ctx.industries, ['Cloud']);       // what the answer cites, not every file the search turned up
  assert.equal(ctx.actions.length, 1);
  assert.equal(ctx.confidence.sourceCount, 1);
  assert.deepEqual(ctx.sources, ['Cloud Disaster Recovery']);
  assert.equal(ctx.empty, false);
});

test('a refusal shows no industries, even when the search turned up files from several', () => {
  // seen live: a refused question showed IT/ITES, BFSI, Digital Native and Manufacturing, as if it were about them
  const refused = {
    related_files: [{ industry: 'it_ites' }, { industry: 'bfsi' }, { industry: 'manufacturing' }],
    response: { user_facing: { status_badge: 'Out of Scope', formatted_markdown: 'I do not have a use case for this.' }, provenance: { evidence_drawer: [] } },
  };
  assert.deepEqual(buildContext(refused).industries, []);
});

test('no data gives an empty context, never invented rows', () => {
  assert.equal(buildContext(null).empty, true);
  assert.equal(buildContext({ response: {} }).empty, true);
});

test('the panel follows the latest finished answer', () => {
  const turns = [{ id: 1, response: {} }, { id: 2, loading: true }, { id: 3, interrupted: 'error' }];
  assert.equal(latestAnsweredTurn(turns).id, 1);
  assert.equal(latestAnsweredTurn([]), null);
});

test('source files contain no emoji (icons are used instead)', () => {
  const emoji = /\p{Extended_Pictographic}/u;
  const allowed = /[•→✓—·]/;
  const walk = (dir) => readdirSync(dir).flatMap((n) => {
    const p = join(dir, n);
    return statSync(p).isDirectory() ? walk(p) : /\.(jsx?|css)$/.test(n) ? [p] : [];
  });
  const offenders = walk('src').filter((f) => [...readFileSync(f, 'utf8')].some((ch) => emoji.test(ch) && !allowed.test(ch)));
  assert.deepEqual(offenders, []);
});
