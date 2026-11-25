/**
 * src/components/AuthGate.jsx
 * Login screen for Econz Intelligence, split in two: a short, minimal explanation of what the system does
 * and how it helps on the left, and the sign-in box on the right. Everything said on the left is something
 * the app really does.
 */
import { Icon } from './Icon.jsx';
import { GoogleLogo } from './BrandLogos.jsx';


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
            {signingIn ? <span className="login-spinner" aria-hidden="true" /> : <GoogleLogo />}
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
