/**
 * src/lib/errors.js
 * Turning API failures into something a person can read, and telling "the server answered with
 * an error" apart from "the server could not be reached".
 */

/** The server answered, but with an error status. */
export class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.name = 'HttpError';
    this.status = status;
  }
}

/**
 * FastAPI's `detail` is a string for HTTPException but a list of {loc, msg} objects for 422
 * validation errors (which would otherwise print as "[object Object]").
 */
export function describeError(detail, fallback = 'Something went wrong.') {
  if (!detail) return fallback;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    const parts = detail
      .map((d) => (typeof d === 'string' ? d : d?.msg))
      .filter(Boolean);
    return parts.length ? parts.join('; ') : fallback;
  }
  if (typeof detail === 'object' && detail.message) return String(detail.message);
  return fallback;
}

/** fetch() rejects with a TypeError when the network/server is unreachable (no response at all). */
export function isNetworkError(err) {
  return err instanceof TypeError || err?.name === 'TypeError';
}

/**
 * What to show for a failed request.
 * @returns {{ kind: 'offline' | 'server', message: string, issues: string[] }}
 */
export function classifyFailure(err) {
  if (isNetworkError(err)) {
    return {
      kind: 'offline',
      message: 'Unable to reach the server. Please check your connection and that the backend is running.',
      issues: [],
    };
  }
  return {
    kind: 'server',
    message: err?.message || 'Something went wrong. Please try again.',
    issues: Array.isArray(err?.issues) ? err.issues : [],
  };
}
