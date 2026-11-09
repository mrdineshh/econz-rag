/**
 * src/components/AuthGate.jsx
 * Login screen for Econz Intelligence, split in two: a short, minimal explanation of what the system does
 * and how it helps on the left, and the sign-in box on the right. Everything said on the left is something
 * the app really does.
 */
import { Icon } from './Icon.jsx';

const GoogleIcon = () => (
  <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
    <path fill="#4285F4" d="M17.64 9.2c0-.637-.057-1.251-.164-1.84H9v3.481h4.844c-.209 1.125-.843 2.078-1.796 2.717v2.258h2.908c1.702-1.567 2.684-3.874 2.684-6.616z" />
    <path fill="#34A853" d="M9 18c2.43 0 4.467-.806 5.956-2.184l-2.908-2.258c-.806.54-1.837.86-3.048.86-2.344 0-4.328-1.584-5.036-3.711H.957v2.332A8.997 8.997 0 0 0 9 18z" />
    <path fill="#FBBC05" d="M3.964 10.707c-.18-.54-.282-1.117-.282-1.707 0-.59.102-1.167.282-1.707V4.961H.957A8.996 8.996 0 0 0 0 9c0 1.452.348 2.827.957 4.039l3.007-2.332z" />
    <path fill="#EA4335" d="M9 3.58c1.321 0 2.508.454 3.44 1.345l2.582-2.58C13.463.891 11.426 0 9 0A8.997 8.997 0 0 0 .957 4.961L3.964 7.293C4.672 5.166 6.656 3.58 9 3.58z" />
  </svg>
);

const BENEFITS = [
  { icon: 'search', title: 'Find the right use case', text: 'Ask by industry or by problem.' },
  { icon: 'file', title: "Start from a customer's file", text: 'Attach a brief, deck or screenshot.' },
  { icon: 'deck', title: 'Create sales material', text: 'Pitches, emails, decks and documents.' },
  { icon: 'shield', title: 'See the source', text: 'Every point is tied to the Econz library.' },
];

export function AuthGate({ onLogin, signingIn = false, error = '' }) {
  return (
    <div className="login-container">
      <aside className="login-about" aria-label="About Econz Intelligence">
        <span className="login-logo"><img src="/econz-logo.png" alt="Econz" width="132" height="46" /></span>

        <span className="login-about-label">What it does</span>
        <h2 className="login-about-title">
          Answers grounded in the Econz case library, turned into material you can send.
        </h2>

        <span className="login-about-label login-about-label--gap">How it helps</span>
        <ul className="login-benefits">
          {BENEFITS.map((b) => (
            <li key={b.title} className="login-benefit">
              <span className="login-benefit-icon"><Icon name={b.icon} /></span>
              <span>
                <strong>{b.title}</strong>
                <span className="login-benefit-text">{b.text}</span>
              </span>
            </li>
          ))}
        </ul>
      </aside>

      <main className="login-side">
        <div className="login-card">
          <div className="login-brand-icon"><Icon name="sparkle" /> </div>
          <div className="login-header">
            <h1 className="login-title">Econz Intelligence</h1>
            <div className="login-subtitle">Enterprise AI Solution &amp; Knowledge Workspace</div>
          </div>

          <p className="login-description">
            Sign in with your Google account to access grounded pitches,
            sales emails, presentation decks, and enterprise case study evidence.
          </p>

          <button
            className="btn-google-login"
            onClick={onLogin}
            disabled={signingIn}
            aria-busy={signingIn}
            id="google-login-btn"
          >
            {signingIn ? <span className="login-spinner" aria-hidden="true" /> : <GoogleIcon />}
            <span>{signingIn ? 'Signing in…' : 'Sign in with Google'}</span>
          </button>

          {error && <p className="login-error" role="alert">{error}</p>}

          <div className="login-footer-note">
            <span><Icon name="lock" /> Enterprise SSO Secured</span>
            <span>·</span>
            <span>Enterprise Knowledge Base &amp; Case Studies</span>
          </div>
          <p className="login-help">Trouble signing in? Contact your administrator.</p>
        </div>
      </main>
    </div>
  );
}

export default AuthGate;
