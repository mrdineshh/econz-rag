/**
 * src/components/ErrorBoundary.jsx
 * If a screen crashes while drawing, say so and offer a reload instead of a blank page, and send the crash to system health.
 */

import { Component } from 'react';
import { report } from '../lib/telemetry.js';

export class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { failed: false };
  }

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch(error, info) {
    report('web_crash', error?.message || 'The page crashed', `${error?.stack || ''}\n${info?.componentStack || ''}`);
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div className="loading-screen" role="alert">
        <h1 className="login-title">Something went wrong</h1>
        <p className="muted">The page hit a problem. It has been reported to the administrator.</p>
        <button type="button" className="btn-pill btn-pill--primary" onClick={() => window.location.reload()}>Reload the page</button>
      </div>
    );
  }
}

export default ErrorBoundary;
