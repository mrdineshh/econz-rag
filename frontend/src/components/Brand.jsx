/**
 * src/components/Brand.jsx
 * Every appearance of the Repository AI logo. Three shapes of the same artwork:
 *   BrandMark    the R with its sparkle (collapsed sidebar, answers, welcome, loading, sign-in card)
 *   BrandLogo    mark, rule and wordmark (sidebar)
 *   BrandLockup  the full logo with its line (sign-in page)
 * The only sparkle in the app is the one drawn here, as part of the logo. Colours come from the --brand-* tokens in index.css,
 * so the black letter turns light on the dark theme. Give `label` where the logo is the only thing naming the app; without it the logo is
 * decoration and screen readers skip it.
 */

import { BRAND } from '../lib/brand.js';
import { LOGO_PATHS as P } from '../lib/brandPaths.js';

function Svg({ viewBox, className, label, children }) {
  return (
    <svg
      className={className} viewBox={viewBox} focusable="false"
      role={label ? 'img' : undefined} aria-label={label || undefined} aria-hidden={label ? undefined : 'true'}
    >
      {children}
    </svg>
  );
}

function Mark() {
  return (
    <>
      <path className="brand-ink" d={P.markInk} />
      <path className="brand-accent" d={P.markSpark} />
    </>
  );
}

function Wordmark() {
  return (
    <>
      <path className="brand-ink" fillRule="evenodd" d={P.wordInk} />
      <path className="brand-accent" fillRule="evenodd" d={P.wordAccent} />
    </>
  );
}

export function BrandMark({ className = '', label = '' }) {
  return <Svg viewBox="382 323 302 270" className={`brand-svg brand-mark ${className}`.trim()} label={label}><Mark /></Svg>;
}

export function BrandLogo({ className = '', label = BRAND.name }) {
  return (
    <Svg viewBox="382 323 1237 270" className={`brand-svg brand-logo ${className}`.trim()} label={label}>
      <Mark />
      <path className="brand-rule" d={P.divider} />
      {/* without the line under it, the wordmark moves down to sit level with the mark */}
      <g transform="translate(0 22)"><Wordmark /></g>
    </Svg>
  );
}

export function BrandLockup({ className = '', label = `${BRAND.name}. ${BRAND.tagline}` }) {
  return (
    <Svg viewBox="382 323 1237 270" className={`brand-svg brand-lockup ${className}`.trim()} label={label}>
      <Mark />
      <path className="brand-rule" d={P.divider} />
      <Wordmark />
      <path className="brand-tagline" fillRule="evenodd" d={P.tagline} />
    </Svg>
  );
}

/** The whole-page wait: the mark, breathing, over a thin moving line. */
export function BrandLoader({ text = `Loading ${BRAND.name}…` }) {
  return (
    <div className="loading-screen" role="status">
      <BrandMark className="loading-mark" />
      <span className="loading-bar" aria-hidden="true" />
      <div className="loading-text">{text}</div>
    </div>
  );
}
