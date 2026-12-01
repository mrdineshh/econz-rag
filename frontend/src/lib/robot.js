/**
 * src/lib/robot.js
 * What the little robot does while an answer is prepared. The backend reports the real pipeline stage
 * (understanding / retrieving / searching / checking / generating / drafting); the robot's mood and its
 * one-line explanation follow that stage, so it never shows something the system is not doing.
 */

export const MOODS = ['idle', 'read', 'search', 'check', 'write', 'think', 'wave'];

import { BRAND } from './brand.js';

/** The mood for a pipeline stage; anything unknown just thinks. */
export function moodForStage(stage) {
  switch (String(stage || '').toLowerCase()) {
    case 'understanding': return 'read';
    case 'retrieving':
    case 'searching': return 'search';
    case 'checking': return 'check';
    case 'generating':
    case 'drafting': return 'write';
    default: return 'think';
  }
}

/**
 * The mood beside the chat bar: the stage's mood while an answer is prepared, otherwise it watches you type or read a file,
 * and rests when nothing is happening.
 */
export function moodForComposer({ generating = false, stage = '', typing = false, reading = false } = {}) {
  if (generating) return moodForStage(stage);
  return typing || reading ? 'read' : 'idle';
}

export const GREETING = `Hi! I'm your ${BRAND.name} assistant. How can I help you today?`;

const SAYS = {
  idle: GREETING,
  read: 'Reading your message to understand what you need.',
  search: 'Looking through the library.',
  check: 'Checking what the library really covers, so nothing is made up.',
  write: 'Writing your answer and checking it against the library.',
  think: 'Working on it.',
};

/** The sentence shown when the robot is clicked: what it is doing now, in plain words. */
export function robotSays(mood, label = '') {
  const line = SAYS[mood] || SAYS.think;
  const stage = String(label || '').trim();
  return stage ? `${line} (${stage})` : line;
}

/**
 * Eye offset (in SVG units, at most `reach`) that makes the pupils follow a pointer at (px, py) around a centre (cx, cy).
 * The pointer counts as "far" at `falloff` pixels, so the eyes use their whole range anywhere near the robot, not only on it.
 */
export function lookOffset(cx, cy, px, py, reach = 3.6, falloff = 320) {
  const dx = px - cx;
  const dy = py - cy;
  const dist = Math.hypot(dx, dy);
  if (!dist) return { x: 0, y: 0 };
  const k = Math.min(1, dist / falloff) * reach;
  return { x: +(dx / dist * k).toFixed(2), y: +(dy / dist * k).toFixed(2) };
}

/** The head turns a little toward what the eyes look at: a shift and a tilt, small enough to stay inside the drawing. */
export function headPose(look) {
  return { x: +(look.x * 0.45).toFixed(2), y: +(look.y * 0.3).toFixed(2), tilt: +(look.x * 1.1).toFixed(2) };
}

/** The four looks of the mascot sheet: idle (ready to help), thinking (processing the request), generating (creating a response), success (task completed). */
export const FACES = ['idle', 'thinking', 'generating', 'success'];

/** Which look goes with a mood. `celebrating` is the few seconds after an answer arrives. */
export function faceFor(mood, celebrating = false) {
  if (celebrating) return 'success';
  if (mood === 'write') return 'generating';
  if (['read', 'search', 'check', 'think'].includes(mood)) return 'thinking';
  return 'idle';
}

/**
 * What the speech bubble says and how it looks:
 *   idle        a greeting                       thinking   what it is doing, with typing dots
 *   generating  "Creating your response..."      success    "Here's what I found for you..." with a tick
 * The words for thinking come from the real pipeline stage, so the bubble never says something the system is not doing.
 */
export function bubbleFor({ face = 'idle', mood = 'idle', label = '', greeting = '' } = {}) {
  if (face === 'success') return { kind: 'success', text: "Here's what I found for you..." };
  if (face === 'generating') return { kind: 'wave', text: 'Creating your response...' };
  if (face === 'thinking') return { kind: 'typing', text: robotSays(mood, label) };
  return { kind: 'idle', text: greeting || GREETING };
}