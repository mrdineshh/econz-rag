/**
 * src/components/Robot.jsx
 * The mascot: "Concept B, the Insight Buddy", the smart analyst for business and data use cases. A round white head with a dark visor and
 * coral headphones joined by a headband, a little holographic bar chart floating beside its visor, and a tablet with a few lines of text held in front.
 * It has four looks: idle (ready to help), thinking (processing the request), generating (its eyes become a sound wave) and success (a few
 * seconds after an answer arrives). The look follows the REAL pipeline stage, never a made-up one. Its eyes and head follow the pointer, a click
 * opens a chat-style speech bubble, and motion stops for people who ask for reduced motion. Inline SVG: no image file, no library.
 */

import { useEffect, useId, useRef, useState } from 'react';
import { Icon } from './Icon.jsx';
import { bubbleFor, faceFor, headPose, lookOffset } from '../lib/robot.js';

// The mascot's own palette, in one place (it is a drawn character, so its blues and cyans are not part of the page's token scale).
const P = {
  white: '#ffffff', shellShade: '#e4e0e0', edge: '#cfc6c4', mint: '#fcebe6',
  visorTop: '#34343c', visorBottom: '#111115',
  cyanLight: '#ffc2b2', cyanDeep: '#e9654b', tabletEdge: '#ef9380', screen: '#fff0ec', chartBar: '#f4a794',
  glow: '#ff9d85', eyeHighlight: '#fff1ec', teal: '#e9654b',
};
const CELEBRATE_MS = 4200;
const CHART_BARS = [[71, 8], [77.5, 12], [84, 17], [90.5, 11]];       // x and height of the bars of the floating chart (they stand on y = 58)

function Eyes({ face, look, gid }) {
  if (face === 'generating') {
    return (
      <g className="robot-wave-eyes">
        {[[34, 12], [40, 20], [46, 28], [52, 20], [58, 12]].map(([x, h], i) => (
          <rect key={x} className="robot-wavebar" style={{ animationDelay: `${i * 0.12}s` }} x={x} y={53 - h / 2} width="4.4" height={h} rx="2.2" fill={`url(#${gid}-eye)`} />
        ))}
      </g>
    );
  }
  if (face === 'success') {
    return (
      <g fill="none" stroke={P.glow} strokeWidth="3.6" strokeLinecap="round">
        <path d="M34 56q5-10 10 0" /><path d="M53 56q5-10 10 0" />
      </g>
    );
  }
  if (face === 'thinking') {
    return (
      <g fill="none" stroke={P.glow} strokeWidth="3.6" strokeLinecap="round" transform={`translate(${look.x * 0.6} ${look.y * 0.6})`}>
        <path className="robot-think-eye" d="M34 56q5-8 10 0" /><path className="robot-think-eye" d="M53 56q5-8 10 0" />
      </g>
    );
  }
  return (
    <g transform={`translate(${look.x * 0.6} ${look.y * 0.6})`}>
      <g className="robot-eyes">
        <ellipse className="robot-eye" cx="40" cy="52" rx="6.2" ry="7.2" fill={`url(#${gid}-eye)`} />
        <ellipse className="robot-eye" cx="57" cy="52" rx="6.2" ry="7.2" fill={`url(#${gid}-eye)`} />
        <circle cx="42" cy="49" r="1.9" fill={P.white} fillOpacity="0.95" /><circle cx="59" cy="49" r="1.9" fill={P.white} fillOpacity="0.95" />
      </g>
    </g>
  );
}

function Mouth({ face }) {
  const common = { fill: 'none', stroke: P.glow, strokeLinecap: 'round' };
  if (face === 'generating') return <path {...common} strokeWidth="2.4" d="M42 66h14" />;
  if (face === 'success') return <path {...common} strokeWidth="3" d="M40 63q9 10 18 0" />;
  if (face === 'thinking') return <path className="robot-think-mouth" {...common} strokeWidth="2.6" d="M42 66q3.5-3 7 0t7 0" />;
  return <path {...common} strokeWidth="3" d="M42 63q7 7 14 0" />;
}

export function Robot({ label = '', size = 40, mood: forcedMood, greeting = '', busy, above = false, celebrate = false }) {
  const mood = forcedMood || 'idle';
  const gid = `robot${useId().replace(/[^a-zA-Z0-9]/g, '')}`;          // gradient ids must be unique on the page
  const ref = useRef(null);
  const [look, setLook] = useState({ x: 0, y: 0 });
  const [waving, setWaving] = useState(false);
  const [bubble, setBubble] = useState(false);
  const [celebrating, setCelebrating] = useState(Boolean(celebrate));        // `celebrate` starts it in the success look (used to render that look on its own)
  const wasBusy = useRef(Boolean(busy));

  // When the work it was showing is finished (the answer has arrived): a few seconds of success, and it says so.
  useEffect(() => {
    if (wasBusy.current && busy === false) { setCelebrating(true); setBubble(true); setWaving(true); }
    wasBusy.current = Boolean(busy);
  }, [busy]);

  useEffect(() => {
    if (!celebrating) return undefined;
    const timer = setTimeout(() => { setCelebrating(false); setBubble(false); }, CELEBRATE_MS);
    return () => clearTimeout(timer);
  }, [celebrating]);

  useEffect(() => {
    if (!bubble || celebrating) return undefined;
    const timer = setTimeout(() => setBubble(false), 6000);
    return () => clearTimeout(timer);
  }, [bubble, celebrating]);

  useEffect(() => {
    if (!waving) return undefined;
    const timer = setTimeout(() => setWaving(false), 1300);
    return () => clearTimeout(timer);
  }, [waving]);

  // The eyes and head follow the pointer anywhere on the page (not only while it is over the robot).
  useEffect(() => {
    if (typeof window === 'undefined' || window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return undefined;
    let frame = 0;
    let last = null;
    const onMove = (e) => {
      last = e;
      if (frame) return;
      frame = requestAnimationFrame(() => {
        frame = 0;
        const box = ref.current?.getBoundingClientRect();
        if (!box || !last) return;
        setLook(lookOffset(box.left + box.width / 2, box.top + box.height * 0.3, last.clientX, last.clientY));
      });
    };
    window.addEventListener('pointermove', onMove, { passive: true });
    return () => { window.removeEventListener('pointermove', onMove); if (frame) cancelAnimationFrame(frame); };
  }, []);

  const face = faceFor(mood, celebrating);
  const pose = headPose(look);
  const says = bubbleFor({ face, mood, label, greeting });

  return (
    <span className="robot-wrap">
      <button
        ref={ref}
        type="button"
        className={`robot robot-${mood} robot-face-${face}${waving ? ' is-waving' : ''}`}
        style={{ width: size, height: Math.round(size * 1.25) }}
        onClick={() => { setWaving(true); setBubble((b) => !b); }}
        aria-label="What is the assistant doing?"
        aria-expanded={bubble}
      >
        <svg viewBox="0 0 120 150" width="100%" height="100%" aria-hidden="true" focusable="false">
          <defs>
            <linearGradient id={`${gid}-shell`} x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor={P.white} /><stop offset="1" stopColor={P.shellShade} /></linearGradient>
            <linearGradient id={`${gid}-visor`} x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor={P.visorTop} /><stop offset="1" stopColor={P.visorBottom} /></linearGradient>
            <linearGradient id={`${gid}-cyan`} x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor={P.cyanLight} /><stop offset="1" stopColor={P.cyanDeep} /></linearGradient>
            <radialGradient id={`${gid}-eye`} cx="0.4" cy="0.35" r="0.85"><stop offset="0" stopColor={P.eyeHighlight} /><stop offset="0.55" stopColor={P.glow} /><stop offset="1" stopColor={P.teal} /></radialGradient>
            <radialGradient id={`${gid}-glow`} cx="0.5" cy="0.5" r="0.5"><stop offset="0" stopColor={P.glow} stopOpacity="0.55" /><stop offset="1" stopColor={P.glow} stopOpacity="0" /></radialGradient>
          </defs>

          <ellipse className="robot-glow" cx="60" cy="142" rx="36" ry="6" fill={`url(#${gid}-glow)`} />

          {/* feet and body */}
          <rect x="45" y="126" width="13" height="12" rx="6" fill={`url(#${gid}-shell)`} stroke={P.edge} strokeWidth="1.3" />
          <rect x="62" y="126" width="13" height="12" rx="6" fill={`url(#${gid}-shell)`} stroke={P.edge} strokeWidth="1.3" />
          <rect x="35" y="86" width="50" height="46" rx="23" fill={`url(#${gid}-shell)`} stroke={P.edge} strokeWidth="1.5" />
          <rect x="46" y="92" width="20" height="14" rx="7" fill={P.mint} />

          {/* the tablet it holds, with the arms and hands that hold it */}
          <g className="robot-tablet">
            <g transform="rotate(-10 78 114)">
              <rect x="56" y="100" width="44" height="30" rx="5" fill={`url(#${gid}-cyan)`} fillOpacity="0.92" stroke={P.tabletEdge} strokeWidth="1.4" />
              <rect x="59.5" y="103.5" width="37" height="23" rx="3" fill={P.screen} fillOpacity="0.5" />
              <path className="robot-chest" d="M66 109.5h24M66 115h24M66 120.5h15" fill="none" stroke={P.white} strokeWidth="2.6" strokeLinecap="round" />
            </g>
          </g>
          <path d="M38 98Q33 117 53 122" fill="none" stroke={P.edge} strokeWidth="11" strokeLinecap="round" />
          <path d="M38 98Q33 117 53 122" fill="none" stroke={P.white} strokeWidth="8" strokeLinecap="round" />
          <circle cx="57" cy="122" r="6.8" fill={`url(#${gid}-shell)`} stroke={P.edge} strokeWidth="1.4" />
          <path d="M82 98Q90 116 98 118" fill="none" stroke={P.edge} strokeWidth="11" strokeLinecap="round" />
          <path d="M82 98Q90 116 98 118" fill="none" stroke={P.white} strokeWidth="8" strokeLinecap="round" />
          <circle cx="99" cy="118" r="6.8" fill={`url(#${gid}-shell)`} stroke={P.edge} strokeWidth="1.4" />

          {/* head */}
          <g transform={`translate(${pose.x} ${pose.y}) rotate(${pose.tilt} 60 84)`}>
            <g className="robot-head-group">
              <path d="M22 40Q60-8 98 40" fill="none" stroke={P.chartBar} strokeWidth="3.2" strokeLinecap="round" />
              <rect className="robot-ear" x="9" y="38" width="16" height="32" rx="8" fill={`url(#${gid}-cyan)`} stroke={P.tabletEdge} strokeWidth="1.2" />
              <rect className="robot-ear" x="95" y="38" width="16" height="32" rx="8" fill={`url(#${gid}-cyan)`} stroke={P.tabletEdge} strokeWidth="1.2" />
              <rect x="19" y="18" width="82" height="68" rx="31" fill={`url(#${gid}-shell)`} stroke={P.edge} strokeWidth="1.5" />
              <rect x="27" y="28" width="66" height="46" rx="21" fill={`url(#${gid}-visor)`} />
              <path d="M36 36q11-7 24-7" fill="none" stroke={P.white} strokeOpacity="0.22" strokeWidth="2" strokeLinecap="round" />
              <Eyes face={face} look={look} gid={gid} />
              <Mouth face={face} />

              {/* the floating bar chart beside the visor */}
              <g className="robot-chart">
                <rect x="68" y="33" width="30" height="30" rx="5" fill={P.glow} fillOpacity="0.18" stroke={P.glow} strokeOpacity="0.95" strokeWidth="1.4" />
                <path d="M72 38.5h11" stroke={P.glow} strokeOpacity="0.9" strokeWidth="1.6" strokeLinecap="round" />
                {CHART_BARS.map(([x, h], i) => (
                  <rect key={x} className="robot-chart-bar" style={{ animationDelay: `${i * 0.22}s` }} x={x} y={58 - h} width="5" height={h} rx="1.4" fill={P.cyanLight} />
                ))}
              </g>

              {face === 'thinking' && (
                <g className="robot-think-dots" fill={P.glow}><circle cx="104" cy="24" r="2.6" /><circle cx="110" cy="16" r="2.1" /><circle cx="115" cy="10" r="1.7" /></g>
              )}
              {face === 'success' && (
                <g className="robot-success-tick">
                  <circle cx="108" cy="17" r="9" fill={`url(#${gid}-cyan)`} />
                  <path d="m103.5 17.2 3.2 3.2 5.8-6" fill="none" stroke={P.white} strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
                </g>
              )}
            </g>
          </g>
        </svg>
      </button>
      {bubble && (
        <span className={`robot-bubble robot-bubble--${says.kind}${above ? ' robot-bubble--above' : ''}`} role="status">
          {says.kind === 'success' && <Icon name="check" size={14} />}
          <span>{says.text}</span>
          {says.kind === 'typing' && <span className="robot-bubble-dots" aria-hidden="true"><i /><i /><i /></span>}
        </span>
      )}
    </span>
  );
}

export default Robot;
