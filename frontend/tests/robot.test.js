import test from 'node:test';
import assert from 'node:assert/strict';
import { MOODS, FACES, GREETING, bubbleFor, faceFor, moodForStage, robotSays, lookOffset } from '../src/lib/robot.js';

test('each real pipeline stage gets its own mood and anything else just thinks', () => {
  assert.equal(moodForStage('understanding'), 'read');
  assert.equal(moodForStage('retrieving'), 'search');
  assert.equal(moodForStage('searching'), 'search');
  assert.equal(moodForStage('checking'), 'check');
  assert.equal(moodForStage('generating'), 'write');
  assert.equal(moodForStage('drafting'), 'write');
  assert.equal(moodForStage('starting'), 'think');
  assert.equal(moodForStage(undefined), 'think');
  for (const stage of ['understanding', 'searching', 'checking', 'drafting', 'nonsense']) assert.ok(MOODS.includes(moodForStage(stage)));
});

test('the robot says what it is doing in plain words and names the real stage', () => {
  assert.match(robotSays('check'), /Checking what the library really covers/);
  assert.match(robotSays('read', 'Understanding your request'), /\(Understanding your request\)$/);
  assert.match(robotSays('no-such-mood'), /Working on it/);
});

test('the eyes follow the pointer, never leave the face, and rest when it is on the robot', () => {
  assert.deepEqual(lookOffset(100, 100, 100, 100), { x: 0, y: 0 });
  const right = lookOffset(100, 100, 400, 100);
  assert.ok(right.x > 1 && right.x <= 3.6 && right.y === 0);
  const far = lookOffset(0, 0, 5000, -5000);
  assert.ok(Math.hypot(far.x, far.y) <= 3.61);
});

test('the robot copy has no emoji (the app uses drawn icons only)', async () => {
  const fs = await import('node:fs');
  const text = fs.readFileSync(new URL('../src/lib/robot.js', import.meta.url), 'utf8');
  assert.doesNotMatch(text, /\p{Extended_Pictographic}/u);
});

test('beside the chat bar the robot shows the stage while generating, watches while typing, and otherwise rests', async () => {
  const { moodForComposer } = await import('../src/lib/robot.js');
  assert.equal(moodForComposer({ generating: true, stage: 'searching', typing: true }), 'search');      // the real stage wins
  assert.equal(moodForComposer({ typing: true }), 'read');
  assert.equal(moodForComposer({ reading: true }), 'read');
  assert.equal(moodForComposer({}), 'idle');
  assert.equal(moodForComposer(), 'idle');
  assert.equal(robotSays('idle'), GREETING);
});

test('the eyes use a visible range, follow from far away, and the head turns a little with them', async () => {
  const { headPose } = await import('../src/lib/robot.js');
  const far = lookOffset(500, 500, 1500, 500);
  assert.ok(far.x >= 3.5 && far.x <= 3.6, `eyes should reach their full range when the pointer is far (got ${far.x})`);   // was 1.6: barely visible
  const near = lookOffset(500, 500, 580, 500);
  assert.ok(near.x > 0.5 && near.x < far.x);                                                  // and they move in proportion
  const pose = headPose(far);
  assert.ok(pose.x > 0 && pose.x < far.x && pose.tilt > 0 && pose.tilt < 6);                  // turns toward the pointer, but only a little
  assert.deepEqual(headPose({ x: 0, y: 0 }), { x: 0, y: 0, tilt: 0 });
});

test('the mascot has four looks, and each mood maps to one', () => {
  assert.deepEqual(FACES, ['idle', 'thinking', 'generating', 'success']);
  assert.equal(faceFor('idle'), 'idle');
  for (const mood of ['read', 'search', 'check', 'think']) assert.equal(faceFor(mood), 'thinking');
  assert.equal(faceFor('write'), 'generating');
  assert.equal(faceFor('write', true), 'success');                  // a finished answer wins for the few seconds it celebrates
  for (const stage of ['understanding', 'searching', 'checking', 'drafting', 'unknown']) assert.ok(FACES.includes(faceFor(moodForStage(stage))));
});

test('the speech bubble greets, shows what it is doing, says it is creating the response, and says what it found', () => {
  assert.deepEqual(bubbleFor({ face: 'idle' }), { kind: 'idle', text: "Hi! I'm your Repository AI assistant. How can I help you today?" });
  const thinking = bubbleFor({ face: 'thinking', mood: 'check', label: 'Checking the library covers this topic' });
  assert.equal(thinking.kind, 'typing');
  assert.match(thinking.text, /Checking what the library really covers.*\(Checking the library covers this topic\)/);   // the real stage, not a made-up one
  assert.deepEqual(bubbleFor({ face: 'generating' }), { kind: 'wave', text: 'Creating your response...' });
  assert.deepEqual(bubbleFor({ face: 'success' }), { kind: 'success', text: "Here's what I found for you..." });
});