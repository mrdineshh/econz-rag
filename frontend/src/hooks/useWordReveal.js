/**
 * src/hooks/useWordReveal.js
 * Progressive, ~one-word-at-a-time reveal of text that may still be growing.
 *
 *  - `useWordReveal(text, …)`   — reveal a (streaming) string; used for chat / RAG answers.
 *  - `useWordBudgetReveal(n, …)` — reveal `n` words across several pieces of text that share
 *    one counter; used for structured content such as pitch sections.
 *
 * This is purely presentational. The text itself is whatever the backend delivered (streamed
 * model fragments, or an already-validated answer); the reveal never alters it, and it starts
 * as soon as the first usable word exists — it does not wait for generation to finish.
 * Users who prefer reduced motion see the text immediately.
 */

import { useEffect, useRef, useState } from 'react';
import { advanceReveal, countWords, wordsPerTick } from '../lib/reveal.js';

const TICK_MS = 70;   // with one word per tick: about 14 words a second, a comfortable reading pace

function prefersReducedMotion() {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

/**
 * @param {string} text         target text; may grow between renders
 * @param {object} opts
 * @param {boolean} opts.animate  false -> show everything immediately (history, reduced motion)
 * @param {boolean} opts.final    true once `text` is complete (the last word may then be shown)
 * @param {() => void} opts.onDone  fired once when the whole final text has been revealed
 * @returns {{ shown: string, done: boolean }}
 */
export function useWordReveal(text, { animate = true, final = true, onDone } = {}) {
  const enabled = animate && !prefersReducedMotion();
  const [len, setLen] = useState(enabled ? 0 : text.length);

  const latest = useRef({ text, final });
  const onDoneRef = useRef(onDone);
  useEffect(() => {
    latest.current = { text, final };
    onDoneRef.current = onDone;
  });
  const notified = useRef(false);

  const shownLen = enabled ? Math.min(len, text.length) : text.length;
  const done = !enabled || (final && shownLen >= text.length);

  useEffect(() => {
    if (!enabled || done) return undefined;
    const id = setInterval(() => {
      setLen((prev) => {
        const { text: t, final: isFinal } = latest.current;
        if (prev >= t.length) return prev; // nothing new yet: no state change, no re-render
        const backlog = countWords(t.slice(prev));
        return advanceReveal(t, prev, wordsPerTick(backlog), isFinal);
      });
    }, TICK_MS);
    return () => clearInterval(id);
  }, [enabled, done]);

  useEffect(() => {
    if (enabled && done && !notified.current) {
      notified.current = true;
      if (onDoneRef.current) onDoneRef.current();
    }
  }, [enabled, done]);

  return { shown: text.slice(0, shownLen), done };
}

/**
 * Shared word counter for revealing several text segments in sequence.
 * Restarts from 0 whenever `resetKey` changes (e.g. a new pitch version arrives).
 *
 * @returns {{ visibleWords: number, done: boolean }}
 */
export function useWordBudgetReveal(totalWords, { animate = true, resetKey = '', onDone } = {}) {
  const enabled = animate && !prefersReducedMotion();
  const [state, setState] = useState({ key: resetKey, count: enabled ? 0 : totalWords });

  // Restart when the content being revealed changes.
  const count = state.key === resetKey ? state.count : 0;
  const done = !enabled || count >= totalWords;

  const onDoneRef = useRef(onDone);
  useEffect(() => {
    onDoneRef.current = onDone;
  });
  const notifiedKey = useRef(null);

  useEffect(() => {
    if (!enabled || done) return undefined;
    const id = setInterval(() => {
      setState((prev) => {
        const base = prev.key === resetKey ? prev.count : 0;
        if (base >= totalWords) return prev;
        const backlog = totalWords - base;
        return { key: resetKey, count: Math.min(totalWords, base + wordsPerTick(backlog)) };
      });
    }, TICK_MS);
    return () => clearInterval(id);
  }, [enabled, done, resetKey, totalWords]);

  useEffect(() => {
    if (enabled && done && notifiedKey.current !== resetKey) {
      notifiedKey.current = resetKey;
      if (onDoneRef.current) onDoneRef.current();
    }
  }, [enabled, done, resetKey]);

  return { visibleWords: enabled ? count : totalWords, done };
}
