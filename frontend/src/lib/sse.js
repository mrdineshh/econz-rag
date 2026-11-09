/**
 * src/lib/sse.js
 * Minimal Server-Sent-Events client for POST streams (EventSource cannot POST or send
 * an Authorization header). Pure logic — no React, no DOM — so it can be unit-tested.
 *
 * Backend protocol (api/server.py): event names
 *   meta | status | delta | result | error | cancelled
 * `result`, `error` and `cancelled` are terminal. A stream that ends WITHOUT one of them was
 * cut off, and is reported as an interruption — never as a success.
 */

export class StreamError extends Error {
  constructor(message, { issues = [], status } = {}) {
    super(message);
    this.name = 'StreamError';
    this.issues = issues;
    this.status = status;
  }
}

export class StreamInterruptedError extends Error {
  constructor(message = 'The connection was lost before the response finished.') {
    super(message);
    this.name = 'StreamInterruptedError';
  }
}

export class StreamCancelledError extends Error {
  constructor(message = 'Generation was cancelled.') {
    super(message);
    this.name = 'StreamCancelledError';
  }
}

/**
 * Incremental SSE parser. Feed it text chunks (any size, split anywhere); it calls
 * onEvent({ event, data }) once per complete event. `data` is the raw string (multi-line
 * data fields are joined with "\n").
 */
export function createSSEParser(onEvent) {
  let buffer = '';
  let eventName = 'message';
  let dataLines = [];

  const dispatch = () => {
    if (dataLines.length > 0) {
      onEvent({ event: eventName, data: dataLines.join('\n') });
    }
    eventName = 'message';
    dataLines = [];
  };

  const handleLine = (line) => {
    if (line === '') return dispatch();
    if (line.startsWith(':')) return; // comment / keep-alive
    const idx = line.indexOf(':');
    const field = idx === -1 ? line : line.slice(0, idx);
    let value = idx === -1 ? '' : line.slice(idx + 1);
    if (value.startsWith(' ')) value = value.slice(1);
    if (field === 'event') eventName = value;
    else if (field === 'data') dataLines.push(value);
  };

  return {
    push(text) {
      buffer += text;
      let nl;
      // Lines end with \n, \r\n or \r; a trailing \r may be half of \r\n, so keep it buffered.
      while ((nl = buffer.search(/\r\n|\n|\r(?!$)/)) !== -1) {
        const line = buffer.slice(0, nl);
        buffer = buffer.slice(buffer[nl] === '\r' && buffer[nl + 1] === '\n' ? nl + 2 : nl + 1);
        handleLine(line);
      }
    },
    // End of input. Per the SSE spec an event that was not terminated by a blank line is
    // incomplete and is DISCARDED — a truncated frame must never be delivered as if whole.
    flush() {
      buffer = '';
      eventName = 'message';
      dataLines = [];
    },
  };
}

/**
 * Read a fetch() Response whose body is an SSE stream.
 *
 * @param {Response} response
 * @param {(evt: {event: string, data: any}) => void} onEvent  called for every non-terminal event
 * @returns {Promise<object>} the `result` payload
 * @throws StreamError (server reported an error), StreamCancelledError (server cancelled),
 *         StreamInterruptedError (connection ended early, or silent for `idleTimeoutMs` — the
 *         server sends a keep-alive comment every 15 s, so silence means a dead connection).
 *         Aborts surface as the fetch AbortError.
 */
export async function consumeSSE(response, onEvent = () => {}, { idleTimeoutMs = 60_000 } = {}) {
  if (!response.body || typeof response.body.getReader !== 'function') {
    throw new StreamInterruptedError('Streaming is not supported by this browser.');
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let terminal = null;

  const parser = createSSEParser(({ event, data }) => {
    let payload = data;
    try {
      payload = JSON.parse(data);
    } catch {
      /* leave raw */
    }
    if (event === 'result' || event === 'error' || event === 'cancelled') {
      if (!terminal) terminal = { event, payload };
      return;
    }
    if (!terminal) onEvent({ event, data: payload });
  });

  // reader.read() has no timeout of its own: a stalled connection would hang the UI forever.
  const readWithTimeout = () => new Promise((resolve, reject) => {
    const timer = setTimeout(
      () => reject(new StreamInterruptedError('The server stopped responding.')),
      idleTimeoutMs,
    );
    reader.read().then(
      (r) => { clearTimeout(timer); resolve(r); },
      (e) => { clearTimeout(timer); reject(e); },
    );
  });

  try {
    for (;;) {
      const { done, value } = await readWithTimeout();
      if (done) break;
      parser.push(decoder.decode(value, { stream: true }));
      if (terminal) break;
    }
    if (!terminal) {
      parser.push(decoder.decode());
      parser.flush();
    }
  } finally {
    try { await reader.cancel(); } catch { /* already closed */ }
  }

  if (!terminal) throw new StreamInterruptedError();
  if (terminal.event === 'error') {
    throw new StreamError(terminal.payload?.message || 'Generation failed.', {
      issues: terminal.payload?.issues || [],
      status: terminal.payload?.status,
    });
  }
  if (terminal.event === 'cancelled') throw new StreamCancelledError();
  return terminal.payload;
}
