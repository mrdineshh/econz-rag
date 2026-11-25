import test from 'node:test';
import assert from 'node:assert/strict';
import { MAX_CHARS, MAX_WORDS, shortTitle } from '../src/lib/chatTitle.js';

// the same examples as tests/test_chat_title.py: the browser and the server must name a conversation alike
const EXAMPLES = [
  ['Can you give me some use cases for HRM?', 'Use cases for HRM'],
  ['make a presentation on remote patient monitoring', 'Presentation on remote patient monitoring'],
  ['go through this document and tell me which industry it aligns with', 'Which industry it aligns with'],
  ['What use cases does Econz have, by industry?', 'Use cases by industry'],
  ['hi', 'Hi'],
  ['hi team.', 'Hi team'],
  ['give me some use cases', 'Use cases'],
  ['is there any use case for HR recruitment', 'Use case for HR recruitment'],
  ['Draft an email to a plant manager about predictive maintenance', 'Email to a plant manager about predictive...'],
  ['tell me about fraud detection in banks', 'Fraud detection in banks'],
  ['what are the different types of mail templates', 'Different types of mail templates'],
  ['I would like to know new use cases for retail', 'New use cases for retail'],
  ['can i get a use case for the digital campus guide', 'Use case for the digital campus guide'],
  ['[QA] show me the retail use cases', 'Retail use cases'],
];

for (const [query, title] of EXAMPLES) {
  test(`"${query}" is named "${title}"`, () => assert.equal(shortTitle(query), title));
}

test('a name is short whatever the message and never empty', () => {
  const long = 'Please prepare a detailed comprehensive presentation covering every single capability that Econz offers to hospitals '.repeat(3);
  const title = shortTitle(long);
  assert.ok(title.replace(/\.+$/, '').split(' ').length <= MAX_WORDS && title.length <= MAX_CHARS + 3 && title.endsWith('...'));
  assert.equal(shortTitle(''), 'New Conversation');
  assert.equal(shortTitle(null), 'New Conversation');
  assert.notEqual(shortTitle('give me some', 'x'), '');
});

test('an article is not eaten from the middle of a word', () => {
  assert.ok(shortTitle('Draft an email for a CFO').startsWith('Email for a CFO'));
  assert.ok(shortTitle('tell me about fraud').startsWith('Fraud'));
});
