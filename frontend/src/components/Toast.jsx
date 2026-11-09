/**
 * src/components/Toast.jsx
 * The live region is always mounted (screen readers only announce changes inside a region that
 * already exists), and the visible toast appears inside it.
 */
export function Toast({ message }) {
  return (
    <div role="status" aria-live="polite" aria-atomic="true">
      {message ? <div className="toast">{message}</div> : null}
    </div>
  );
}
