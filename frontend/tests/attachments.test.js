import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ACCEPT, MAX_FILES, MAX_FILE_BYTES, extensionOf, fileProblem, formatSize, isReading,
  readyAttachments, toRequestAttachments,
} from '../src/lib/attachments.js';

const file = (name, size = 1000) => ({ name, size });

test('every supported kind of file is accepted by the picker', () => {
  for (const ext of ['.pdf', '.docx', '.pptx', '.txt', '.eml', '.png', '.jpg']) {
    assert.ok(ACCEPT.split(',').includes(ext), ext);
    assert.equal(fileProblem(file(`x${ext}`)), '');
  }
});

test('extensions are matched whatever the case', () => {
  assert.equal(extensionOf('Deck.PPTX'), '.pptx');
  assert.equal(fileProblem(file('Photo.JPG')), '');
  assert.equal(extensionOf('noextension'), '');
});

test('an unsupported, empty or oversized file gets a readable reason', () => {
  assert.match(fileProblem(file('run.exe')), /not supported/);
  assert.match(fileProblem(file('a.txt', 0)), /empty/);
  assert.match(fileProblem(file('big.pdf', MAX_FILE_BYTES + 1)), /larger than 10\.0 MB/);
});

test('no more than the limit can be attached, counting files already attached and the current batch', () => {
  assert.equal(fileProblem(file('a.txt'), MAX_FILES - 1, 0), '');
  assert.match(fileProblem(file('a.txt'), MAX_FILES, 0), /up to 5 files/);
  assert.match(fileProblem(file('a.txt'), 3, 2), /up to 5 files/);
});

test('only finished files are sent, and only as name and text', () => {
  const list = [
    { id: '1', name: 'a.pptx', status: 'ready', text: 'Slide text', kind: 'pptx' },
    { id: '2', name: 'b.pdf', status: 'reading' },
    { id: '3', name: 'c.png', status: 'error', error: 'unreadable' },
    { id: '4', name: 'd.txt', status: 'ready', text: '' },
  ];
  assert.deepEqual(readyAttachments(list).map((a) => a.id), ['1']);
  assert.deepEqual(toRequestAttachments(list), [{ name: 'a.pptx', text: 'Slide text' }]);
  assert.equal(isReading(list), true);
  assert.equal(isReading(list.filter((a) => a.status !== 'reading')), false);
});

test('sizes are shown in a readable unit', () => {
  assert.equal(formatSize(500), '500 B');
  assert.equal(formatSize(2048), '2 KB');
  assert.equal(formatSize(5 * 1024 * 1024), '5.0 MB');
});
