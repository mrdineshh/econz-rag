import test from 'node:test';
import assert from 'node:assert/strict';
import {
  PITCH_SECTIONS, initVersions, currentVersion, addVersion, selectVersion,
  startEditing, updateEditing, saveEditing, copyText, pitchToText, applyEdits, pitchesEqual,
  emptyCoreSections, isDirty, stripCitationMarkers, loadDraft, storeDraft, clearDraft,
} from '../src/lib/pitchVersions.js';

const PITCH = {
  opening: 'Line one.\n\nLine two after a blank line.',
  positioning: 'We add vision inspection.',
  discovery_questions: ['How do you inspect today?', 'Where do defects escape?'],
  value_proposition: 'Consistent inspection.',
  objection_handling: [],
  differentiation: '',
  close: 'Can we meet Tuesday?',
};

test('entering edit mode shows the complete current pitch, preserving line breaks', () => {
  const editing = startEditing(PITCH);
  assert.equal(editing.texts.opening, PITCH.opening);
  assert.equal(editing.texts.discovery_questions, 'How do you inspect today?\nWhere do defects escape?');
  assert.equal(Object.keys(editing.texts).length, PITCH_SECTIONS.length);
});

test('Save Changes updates the displayed draft and keeps the previous one in history', () => {
  const h0 = initVersions(PITCH);
  let editing = startEditing(currentVersion(h0).content);
  editing = updateEditing(editing, 'close', 'Could we book 20 minutes this week?');
  editing = updateEditing(editing, 'discovery_questions', 'New question A\n\n  New question B  \n');
  const { history: h1, changed } = saveEditing(h0, editing);

  assert.equal(changed, true);
  const shown = currentVersion(h1).content;
  assert.equal(shown.close, 'Could we book 20 minutes this week?');
  assert.deepEqual(shown.discovery_questions, ['New question A', 'New question B']);
  assert.equal(shown.opening, PITCH.opening);                       // untouched sections identical
  assert.equal(h1.versions.length, 2);
  assert.equal(h1.versions[0].content.close, 'Can we meet Tuesday?'); // original preserved
  assert.equal(h1.versions[1].kind, 'edited');
  assert.deepEqual(Object.keys(shown).sort(), Object.keys(PITCH).sort()); // same schema as before
});

test('Cancel discards only unsaved edits: history is untouched', () => {
  const h0 = initVersions(PITCH);
  let editing = startEditing(PITCH);
  editing = updateEditing(editing, 'opening', 'completely different');
  // Cancel == drop `editing`; nothing was committed
  assert.equal(currentVersion(h0).content.opening, PITCH.opening);
  assert.equal(h0.versions.length, 1);
});

test('saving without changes does not create a version or regenerate anything', () => {
  const h0 = initVersions(PITCH);
  const { history, changed } = saveEditing(h0, startEditing(PITCH));
  assert.equal(changed, false);
  assert.equal(history, h0);
});

test('Copy returns the displayed version, and the editor contents while editing', () => {
  const h0 = initVersions(PITCH);
  const { history: h1 } = saveEditing(h0, updateEditing(startEditing(PITCH), 'close', 'Edited close.'));
  assert.ok(copyText(h1, null).includes('Edited close.'));
  assert.ok(!copyText(h1, null).includes('Can we meet Tuesday?'));

  const editing = updateEditing(startEditing(currentVersion(h1).content), 'close', 'Unsaved wording.');
  assert.ok(copyText(h1, editing).includes('Unsaved wording.'));    // what is on screen in the editor
  assert.ok(!copyText(h1, null).includes('Unsaved wording.'));       // saved version unaffected
});

test('copy text skips empty optional sections and formats lists as bullets', () => {
  const text = pitchToText(PITCH);
  assert.ok(text.includes('--- OPENING HOOK ---\nLine one.\n\nLine two after a blank line.'));
  assert.ok(text.includes('• How do you inspect today?'));
  assert.ok(!text.includes('OBJECTION HANDLING'));
  assert.ok(!text.includes('DIFFERENTIATION'));
  assert.ok(!/2-MINUTE/i.test(text), 'no hard-coded duration in the exported text');
});

test('AI revisions and regenerations are appended; older versions stay selectable', () => {
  let h = initVersions(PITCH);
  h = addVersion(h, { ...PITCH, close: 'AI close' }, 'ai-revision', 'improve the close');
  h = addVersion(h, { ...PITCH, close: 'Fresh' }, 'regenerated');
  assert.deepEqual(h.versions.map((v) => v.kind), ['generated', 'ai-revision', 'regenerated']);
  assert.equal(currentVersion(h).content.close, 'Fresh');

  const back = selectVersion(h, 'v1');
  assert.equal(currentVersion(back).content.close, 'Can we meet Tuesday?');
  assert.equal(back.versions.length, 3);                             // viewing does not delete
  assert.equal(selectVersion(h, 'nope'), h);

  // a failed revision simply never calls addVersion -> displayed version is unchanged
  assert.equal(currentVersion(h).content.close, 'Fresh');
});

test('applyEdits/pitchesEqual only consider editable sections', () => {
  const next = applyEdits(PITCH, { close: 'x' });
  assert.equal(pitchesEqual(PITCH, next), false);
  assert.equal(pitchesEqual(PITCH, { ...PITCH }), true);
  assert.equal(next.opening, PITCH.opening);
});


test('Save is blocked while a core section is empty; optional sections may be empty', () => {
  let editing = startEditing(PITCH);
  assert.deepEqual(emptyCoreSections(editing), []);                // objection_handling / differentiation are optional
  editing = updateEditing(editing, 'close', '   ');
  editing = updateEditing(editing, 'discovery_questions', '');
  assert.deepEqual(emptyCoreSections(editing).map((s) => s.key), ['discovery_questions', 'close']);
});

test('isDirty reflects unsaved changes only', () => {
  const editing = startEditing(PITCH);
  assert.equal(isDirty(PITCH, editing), false);
  assert.equal(isDirty(PITCH, updateEditing(editing, 'close', 'changed')), true);
});

test('copy and export never contain internal evidence markers', () => {
  assert.equal(stripCitationMarkers('Fewer escapes [FIN-001] and more [bfsi_technical_overview_003] clarity.'),
    'Fewer escapes and more clarity.');
  const text = pitchToText({ ...PITCH, value_proposition: 'Consistent inspection [MFG-012].' });
  assert.ok(!/\[MFG-012\]/.test(text));
  assert.ok(text.includes('Consistent inspection.'));
});

test('an unsaved draft survives the card being unmounted and is cleared on save/cancel', () => {
  const editing = updateEditing(startEditing(PITCH), 'close', 'work in progress');
  storeDraft('s1:t1', editing);
  assert.equal(loadDraft('s1:t1').texts.close, 'work in progress');
  assert.equal(loadDraft('s1:t2'), null);                           // other turns unaffected
  clearDraft('s1:t1');
  assert.equal(loadDraft('s1:t1'), null);
});
