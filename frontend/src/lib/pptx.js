/**
 * src/lib/pptx.js
 * Intelligent PPTX and EML export helpers for Repository AI.
 * Produces polished, professional, visually coherent presentations
 * following the Workforce Intelligence consulting design language.
 */

import { parseSummarySections, extractCitationIds, CITATION_REGEX } from './helpers.js';
import { BRAND } from './brand.js';

// ── Text Sanitization Helpers ──────────────────────────────────────────────────

export function cleanSlideText(text) {
  if (!text) return '';
  return text
    .replace(/\[[\w\-]+\]/g, '') // remove [FIN-001], [DOC-01], etc.
    .replace(/\*\*([^*]+)\*\*/g, '$1') // remove markdown bold
    .replace(/\*([^*]+)\*/g, '$1') // remove markdown italic
    .replace(/^[\s\-\*\•]*(?:\d+[\.\)]\s+)?/g, '') // remove leading bullet markers only
    .trim();
}

export function splitToBullets(text, maxCount = 4) {
  if (!text) return [];
  const lines = text.split(/\r?\n/).map(l => cleanSlideText(l)).filter(Boolean);
  if (lines.length >= 2) {
    return lines.slice(0, maxCount);
  }
  // Split by sentences if only one paragraph
  const sentences = text
    .replace(/\[[\w\-]+\]/g, '')
    .split(/(?<=[.!?])\s+/)
    .map(s => cleanSlideText(s))
    .filter(s => s.length > 10);
  return (sentences.length > 0 ? sentences : [cleanSlideText(text)]).slice(0, maxCount);
}

// ── Use Case Data Constructor ─────────────────────────────────────────────────

export function constructUseCasePresentation(summaryData = {}, relatedFiles = [], audience = 'Executive', userQuery = '') {
  const titleRaw = cleanSlideText(summaryData.title || 'Enterprise Intelligence Solution');
  const bodyRaw = summaryData.body || '';
  const sections = parseSummarySections(bodyRaw) || [];
  const combinedContext = `${titleRaw} ${bodyRaw} ${userQuery}`.toLowerCase();

  // 1. Context & Industry Detection
  let category = 'WORKFORCE & OPERATIONS INTELLIGENCE';
  const firstFile = relatedFiles[0];
  if (firstFile) {
    if (firstFile.industry) {
      category = `${firstFile.industry.toUpperCase()} INTELLIGENCE`;
    } else if (firstFile.doc_type) {
      category = `${firstFile.doc_type.replace(/_/g, ' ').toUpperCase()} INTELLIGENCE`;
    }
  }
  if (combinedContext.includes('pharma') || combinedContext.includes('drug') || combinedContext.includes('clinical') || combinedContext.includes('fda')) {
    category = 'PHARMACEUTICAL REGULATORY & CLINICAL INTELLIGENCE';
  } else if (combinedContext.includes('manufacturing') || combinedContext.includes('factory') || combinedContext.includes('plant')) {
    category = 'MANUFACTURING OPERATIONS & SUPPLY INTELLIGENCE';
  } else if (combinedContext.includes('fraud') || combinedContext.includes('fintech') || combinedContext.includes('aml') || combinedContext.includes('banking') || combinedContext.includes('transaction')) {
    category = 'FINTECH RISK & FRAUD INTELLIGENCE';
  } else if (combinedContext.includes('health') || combinedContext.includes('patient') || combinedContext.includes('hospital')) {
    category = 'HEALTHCARE OPERATIONS & CLINICAL INTELLIGENCE';
  } else if (combinedContext.includes('construction') || combinedContext.includes('contractor') || combinedContext.includes('jobsite')) {
    category = 'CONSTRUCTION & FIELD OPERATIONS INTELLIGENCE';
  } else if (combinedContext.includes('field') || combinedContext.includes('gps') || combinedContext.includes('timecard') || combinedContext.includes('workforce') || combinedContext.includes('attendance')) {
    category = 'WORKFORCE PLANNING & RESOURCE MANAGEMENT';
  }

  // 2. Audience / Persona Adaptation
  let effectiveAudience = audience;
  if (combinedContext.includes('cio') || combinedContext.includes('technical') || combinedContext.includes('architect') || combinedContext.includes('developer')) {
    effectiveAudience = 'Technical / CIO';
  } else if (combinedContext.includes('sales') || combinedContext.includes('prospect') || combinedContext.includes('buyer')) {
    effectiveAudience = 'Sales Prospect';
  }

  // 3. Derive Memorable Title & Subtitle
  let title = titleRaw;
  if (title.length > 50) {
    const parts = title.split(/[:—–-]/);
    title = parts[0].trim();
  }
  if (!title || title.toLowerCase().includes('econz rag') || title.toLowerCase().includes('solution overview')) {
    title = category.split(' ')[0] + ' Intelligence';
  }

  let subtitle = 'Disparate operational signals turned into strategic decision support and automated action.';
  if (sections.length > 0 && sections[0].text) {
    const firstSentence = sections[0].text.split(/(?<=[.!?])\s+/)[0];
    if (firstSentence && firstSentence.length > 20 && firstSentence.length < 130) {
      subtitle = cleanSlideText(firstSentence);
    }
  }

  // 4. Current State (Today's Friction & Challenges)
  let currentStateBullets = [];
  const probSec = sections.find(s => /problem|challenge|current state|pain/i.test(s.label));
  if (probSec) {
    currentStateBullets = splitToBullets(probSec.text, 4);
  }
  if (currentStateBullets.length < 2) {
    currentStateBullets = [
      'Disparate operational silos create blind spots across active workflows.',
      'Manual reconciliation delays anomaly detection and escalates overhead costs.',
      'Fragmented data prevents leadership from making proactive, real-time interventions.',
    ];
  }

  // 5. Deeper Insights Unlocked (Capabilities & Differentiation)
  let deeperInsightsBullets = [];
  const solSec = sections.find(s => /solution|capability|why it's different|features|innovation/i.test(s.label));
  if (solSec) {
    deeperInsightsBullets = splitToBullets(solSec.text, 4);
  }
  if (deeperInsightsBullets.length < 2) {
    deeperInsightsBullets = [
      'Unified context layer correlates real-time telemetry with historical benchmarks.',
      'Autonomous reasoning detects anomalies before they impact delivery timelines.',
      'Actionable recommendations delivered directly to decision-makers with full auditability.',
    ];
  }

  // 6. Agent Workflow (4 Steps)
  const agentWorkflow = [
    {
      step: '01',
      title: 'Ingest & Unify',
      description: 'Aggregate live telemetry, timecards, and system logs into a unified semantic layer.',
    },
    {
      step: '02',
      title: 'Analyze Patterns',
      description: 'Run continuous pattern recognition to identify bottlenecks, variance, and emerging anomalies.',
    },
    {
      step: '03',
      title: 'Reason & Correlate',
      description: 'Correlate operational indicators against enterprise policies and historical benchmark data.',
    },
    {
      step: '04',
      title: 'Recommend & Act',
      description: 'Generate high-confidence recommendations, automated alerts, and executive decision summaries.',
    },
  ];

  // 7. Impact Box
  let impactDescription = 'Delivers quantifiable efficiency gains, reduces operational risk, and accelerates time-to-decision across enterprise teams.';
  const proofSec = sections.find(s => /proof|impact|result|roi|metric/i.test(s.label));
  if (proofSec) {
    const cleanProof = cleanSlideText(proofSec.text);
    if (cleanProof.length > 15) {
      impactDescription = cleanProof;
    }
  }

  // 8. Econz Capabilities list
  const capabilities = (relatedFiles && relatedFiles.length > 0)
    ? relatedFiles.map(f => f.capability || f.doc_type?.replace(/_/g, ' ') || 'Enterprise Knowledge Engine').slice(0, 4)
    : [
      'Real-Time Telemetry & Context Layer',
      'Autonomous Anomaly Detection Engine',
      'Enterprise Policy & Compliance Reasoner',
      'Actionable Decision Support & Automation',
    ];

  // 9. Footnote
  const evidenceFootnote = 'Evidence: Grounded in Econz enterprise capabilities and internal case studies.';

  return {
    category,
    title,
    subtitle,
    currentStateHeading: 'TODAY: OPERATIONAL SILOS & DELAYS',
    currentStateBullets,
    deeperInsightsHeading: 'DEEPER INSIGHTS UNLOCKED',
    deeperInsightsBullets,
    agentWorkflow,
    impactTitle: 'POTENTIAL IMPACT',
    impactDescription,
    capabilities,
    evidenceFootnote,
    audience: effectiveAudience,
  };
}

// ── Slide Array Builder ───────────────────────────────────────────────────────

export function buildSlideArray(summaryData, relatedFiles = [], targetCount = null, audience = 'Executive', userQuery = '') {
  const useCaseData = constructUseCasePresentation(summaryData, relatedFiles, audience, userQuery);

  // Determine whether to generate a single high-impact consulting slide or a multi-slide deck
  // If targetCount is explicitly > 1 or userQuery explicitly asks for a multi-slide deck:
  const queryLower = (userQuery || '').toLowerCase();
  const isMultiSlideRequested = (targetCount !== null && targetCount > 1) ||
    queryLower.includes('5-slide') ||
    queryLower.includes('deck outline') ||
    queryLower.includes('full presentation') ||
    queryLower.includes('multi slide') ||
    queryLower.includes('detailed deck');

  if (!isMultiSlideRequested) {
    // Default: exactly 1 high-polish single-use-case consulting slide
    return {
      slides: [
        {
          type: 'single_use_case',
          data: useCaseData,
        },
      ],
      totalGenerated: 1,
      totalRequested: 1,
    };
  }

  // Multi-Slide Consulting Deck (5 cohesive, rich slides)
  const slides = [
    // Slide 1 — Executive Opportunity
    {
      type: 'opportunity',
      title: 'Executive Opportunity & Solution Overview',
      data: useCaseData,
    },
    // Slide 2 — Today vs Deeper Insights
    {
      type: 'today_vs_insights',
      title: 'Current State Friction vs. Unlocked Intelligence',
      data: useCaseData,
    },
    // Slide 3 — How the Agent Works
    {
      type: 'workflow',
      title: 'How the Agent Works — Workflow Architecture',
      data: useCaseData,
    },
    // Slide 4 — Solution & Supporting Capabilities
    {
      type: 'solution_impact',
      title: 'Proposed Solution Architecture & Potential Impact',
      data: useCaseData,
    },
    // Slide 5 — Why Econz & Evidence
    {
      type: 'why_econz_evidence',
      title: 'Why Econz — Supporting Capabilities & Evidence',
      data: useCaseData,
    },
  ];

  return {
    slides,
    totalGenerated: slides.length,
    totalRequested: targetCount || slides.length,
  };
}

// ── PPTX Export (PptxGenJS) ───────────────────────────────────────────────────

export async function exportPPTX(slides, titleForFilename) {
  const PptxGenJS = (await import('pptxgenjs')).default;
  const prs = new PptxGenJS();
  prs.layout = 'LAYOUT_16x9'; // 10.0 x 5.625 inches
  prs.author = BRAND.name;
  prs.subject = titleForFilename || `${BRAND.name} Presentation`;

  const COLOR = {
    bgSlide: 'FAFAF8',
    cardBg: 'FFFFFF',
    borderLight: 'E2E8F0',
    headerNavy: '0F172A',
    accentOrange: 'EA580C',
    accentBlue: '2563EB',
    textDark: '1E293B',
    textMuted: '475569',
    textLight: '64748B',
    impactBg: 'FFF7ED',
    impactBorder: 'FED7AA',
    footerText: '94A3B8',
  };

  slides.forEach((slide, idx) => {
    const sld = prs.addSlide();
    sld.background = { color: COLOR.bgSlide };

    if (slide.type === 'single_use_case') {
      const d = slide.data;

      // Category Badge
      sld.addText(`USE CASE 01 · ${d.category}`, {
        x: 0.6, y: 0.35, w: 8.8, h: 0.22,
        fontSize: 10, bold: true, color: COLOR.accentOrange, fontFace: 'Arial',
      });
      // Title
      sld.addText(d.title, {
        x: 0.6, y: 0.58, w: 8.8, h: 0.42,
        fontSize: 22, bold: true, color: COLOR.headerNavy, fontFace: 'Arial',
      });
      // Subtitle
      sld.addText(d.subtitle, {
        x: 0.6, y: 1.02, w: 8.8, h: 0.28,
        fontSize: 11, color: COLOR.textMuted, fontFace: 'Arial',
      });

      // Left Column Card (Today: Current State)
      sld.addShape(prs.ShapeType.roundRect, {
        x: 0.6, y: 1.38, w: 4.25, h: 1.72,
        fill: { color: COLOR.cardBg },
        line: { color: COLOR.borderLight, width: 1 },
        rectRadius: 0.05,
      });
      sld.addText(d.currentStateHeading, {
        x: 0.75, y: 1.48, w: 3.95, h: 0.22,
        fontSize: 9.5, bold: true, color: COLOR.textLight, fontFace: 'Arial',
      });
      const todayBullets = d.currentStateBullets.map(b => ({
        text: b,
        options: { bullet: true, fontSize: 9, color: COLOR.textDark, fontFace: 'Arial', lineSpacingMultiple: 1.2 },
      }));
      sld.addText(todayBullets, { x: 0.75, y: 1.72, w: 3.95, h: 1.28 });

      // Right Column Card (Deeper Insights Unlocked)
      sld.addShape(prs.ShapeType.roundRect, {
        x: 5.15, y: 1.38, w: 4.25, h: 1.72,
        fill: { color: COLOR.cardBg },
        line: { color: COLOR.borderLight, width: 1 },
        rectRadius: 0.05,
      });
      sld.addText(d.deeperInsightsHeading, {
        x: 5.30, y: 1.48, w: 3.95, h: 0.22,
        fontSize: 9.5, bold: true, color: COLOR.headerNavy, fontFace: 'Arial',
      });
      const insightBullets = d.deeperInsightsBullets.map(b => ({
        text: b,
        options: { bullet: true, fontSize: 9, color: COLOR.textDark, fontFace: 'Arial', lineSpacingMultiple: 1.2 },
      }));
      sld.addText(insightBullets, { x: 5.30, y: 1.72, w: 3.95, h: 1.28 });

      // Workflow Row
      sld.addText('HOW THE AGENT WORKS', {
        x: 0.6, y: 3.22, w: 8.8, h: 0.20,
        fontSize: 9.5, bold: true, color: COLOR.textLight, fontFace: 'Arial',
      });

      const cardW = 2.08;
      const gap = 0.16;
      d.agentWorkflow.forEach((wf, i) => {
        const cx = 0.6 + i * (cardW + gap);
        sld.addShape(prs.ShapeType.roundRect, {
          x: cx, y: 3.44, w: cardW, h: 1.12,
          fill: { color: COLOR.cardBg },
          line: { color: COLOR.borderLight, width: 1 },
          rectRadius: 0.04,
        });
        sld.addText(`${wf.step}  ${wf.title}`, {
          x: cx + 0.08, y: 3.50, w: cardW - 0.16, h: 0.22,
          fontSize: 9, bold: true, color: COLOR.accentOrange, fontFace: 'Arial',
        });
        sld.addText(wf.description, {
          x: cx + 0.08, y: 3.74, w: cardW - 0.16, h: 0.74,
          fontSize: 8, color: COLOR.textMuted, fontFace: 'Arial', lineSpacingMultiple: 1.15,
        });
      });

      // Potential Impact Box
      sld.addShape(prs.ShapeType.roundRect, {
        x: 0.6, y: 4.68, w: 8.8, h: 0.52,
        fill: { color: COLOR.impactBg },
        line: { color: COLOR.impactBorder, width: 1 },
        rectRadius: 0.04,
      });
      sld.addText([
        { text: `${d.impactTitle}: `, options: { bold: true, color: COLOR.accentOrange, fontSize: 9 } },
        { text: d.impactDescription, options: { bold: false, color: COLOR.textDark, fontSize: 8.5 } },
      ], { x: 0.75, y: 4.74, w: 8.5, h: 0.40, fontFace: 'Arial', lineSpacingMultiple: 1.15 });

      // Footnote
      sld.addText(d.evidenceFootnote, {
        x: 0.6, y: 5.28, w: 8.8, h: 0.22,
        fontSize: 7.5, italic: true, color: COLOR.footerText, fontFace: 'Arial',
      });

    } else if (slide.type === 'opportunity') {
      const d = slide.data;
      sld.addText(`EXECUTIVE OPPORTUNITY · ${d.category}`, {
        x: 0.6, y: 0.45, w: 8.8, h: 0.25, fontSize: 11, bold: true, color: COLOR.accentOrange, fontFace: 'Arial',
      });
      sld.addText(d.title, {
        x: 0.6, y: 0.75, w: 8.8, h: 0.60, fontSize: 26, bold: true, color: COLOR.headerNavy, fontFace: 'Arial',
      });
      sld.addText(d.subtitle, {
        x: 0.6, y: 1.40, w: 8.8, h: 0.35, fontSize: 12, color: COLOR.textMuted, fontFace: 'Arial',
      });

      // Challenge Card
      sld.addShape(prs.ShapeType.roundRect, {
        x: 0.6, y: 1.90, w: 4.25, h: 2.80, fill: { color: COLOR.cardBg }, line: { color: COLOR.borderLight, width: 1 },
      });
      sld.addText('CORE BUSINESS CHALLENGE', {
        x: 0.8, y: 2.05, w: 3.85, h: 0.25, fontSize: 11, bold: true, color: COLOR.textLight, fontFace: 'Arial',
      });
      const probBullets = d.currentStateBullets.map(b => ({ text: b, options: { bullet: true, fontSize: 10, color: COLOR.textDark, lineSpacingMultiple: 1.25 } }));
      sld.addText(probBullets, { x: 0.8, y: 2.35, w: 3.85, h: 2.20 });

      // Opportunity Card
      sld.addShape(prs.ShapeType.roundRect, {
        x: 5.15, y: 1.90, w: 4.25, h: 2.80, fill: { color: COLOR.cardBg }, line: { color: COLOR.borderLight, width: 1 },
      });
      sld.addText('TRANSFORMATIONAL OPPORTUNITY', {
        x: 5.35, y: 2.05, w: 3.85, h: 0.25, fontSize: 11, bold: true, color: COLOR.accentBlue, fontFace: 'Arial',
      });
      const oppBullets = d.deeperInsightsBullets.map(b => ({ text: b, options: { bullet: true, fontSize: 10, color: COLOR.textDark, lineSpacingMultiple: 1.25 } }));
      sld.addText(oppBullets, { x: 5.35, y: 2.35, w: 3.85, h: 2.20 });

      // Footnote
      sld.addText(`${d.evidenceFootnote}  ·  Slide ${idx + 1} of ${slides.length}`, {
        x: 0.6, y: 5.20, w: 8.8, h: 0.25, fontSize: 8, italic: true, color: COLOR.footerText,
      });

    } else if (slide.type === 'today_vs_insights') {
      const d = slide.data;
      sld.addText('CURRENT STATE VS. UNLOCKED INTELLIGENCE', {
        x: 0.6, y: 0.45, w: 8.8, h: 0.25, fontSize: 11, bold: true, color: COLOR.accentOrange, fontFace: 'Arial',
      });
      sld.addText('Operational Friction vs. AI-Enabled Decision Support', {
        x: 0.6, y: 0.75, w: 8.8, h: 0.50, fontSize: 22, bold: true, color: COLOR.headerNavy, fontFace: 'Arial',
      });

      // Left Column (Today)
      sld.addShape(prs.ShapeType.roundRect, {
        x: 0.6, y: 1.45, w: 4.25, h: 3.40, fill: { color: COLOR.cardBg }, line: { color: COLOR.borderLight, width: 1 },
      });
      sld.addText('TODAY: CURRENT STATE FRICTION', {
        x: 0.8, y: 1.65, w: 3.85, h: 0.25, fontSize: 11, bold: true, color: COLOR.textLight, fontFace: 'Arial',
      });
      const todayBullets = d.currentStateBullets.map(b => ({ text: b, options: { bullet: true, fontSize: 10, color: COLOR.textDark, lineSpacingMultiple: 1.3 } }));
      sld.addText(todayBullets, { x: 0.8, y: 2.00, w: 3.85, h: 2.70 });

      // Right Column (Deeper Insights)
      sld.addShape(prs.ShapeType.roundRect, {
        x: 5.15, y: 1.45, w: 4.25, h: 3.40, fill: { color: COLOR.cardBg }, line: { color: COLOR.borderLight, width: 1 },
      });
      sld.addText('DEEPER INSIGHTS UNLOCKED', {
        x: 5.35, y: 1.65, w: 3.85, h: 0.25, fontSize: 11, bold: true, color: COLOR.headerNavy, fontFace: 'Arial',
      });
      const insightBullets = d.deeperInsightsBullets.map(b => ({ text: b, options: { bullet: true, fontSize: 10, color: COLOR.textDark, lineSpacingMultiple: 1.3 } }));
      sld.addText(insightBullets, { x: 5.35, y: 2.00, w: 3.85, h: 2.70 });

      sld.addText(`${d.evidenceFootnote}  ·  Slide ${idx + 1} of ${slides.length}`, {
        x: 0.6, y: 5.20, w: 8.8, h: 0.25, fontSize: 8, italic: true, color: COLOR.footerText,
      });

    } else if (slide.type === 'workflow') {
      const d = slide.data;
      sld.addText('WORKFLOW ARCHITECTURE', {
        x: 0.6, y: 0.45, w: 8.8, h: 0.25, fontSize: 11, bold: true, color: COLOR.accentOrange, fontFace: 'Arial',
      });
      sld.addText('How the Agent Works — End-to-End Orchestration', {
        x: 0.6, y: 0.75, w: 8.8, h: 0.50, fontSize: 22, bold: true, color: COLOR.headerNavy, fontFace: 'Arial',
      });

      const cardW = 2.08;
      const gap = 0.16;
      d.agentWorkflow.forEach((wf, i) => {
        const cx = 0.6 + i * (cardW + gap);
        sld.addShape(prs.ShapeType.roundRect, {
          x: cx, y: 1.50, w: cardW, h: 3.20, fill: { color: COLOR.cardBg }, line: { color: COLOR.borderLight, width: 1 },
        });
        sld.addText(wf.step, {
          x: cx + 0.15, y: 1.70, w: cardW - 0.30, h: 0.35, fontSize: 18, bold: true, color: COLOR.accentOrange, fontFace: 'Arial',
        });
        sld.addText(wf.title, {
          x: cx + 0.15, y: 2.10, w: cardW - 0.30, h: 0.40, fontSize: 12, bold: true, color: COLOR.headerNavy, fontFace: 'Arial',
        });
        sld.addText(wf.description, {
          x: cx + 0.15, y: 2.55, w: cardW - 0.30, h: 1.95, fontSize: 9.5, color: COLOR.textMuted, fontFace: 'Arial', lineSpacingMultiple: 1.25,
        });
      });

      sld.addText(`${d.evidenceFootnote}  ·  Slide ${idx + 1} of ${slides.length}`, {
        x: 0.6, y: 5.20, w: 8.8, h: 0.25, fontSize: 8, italic: true, color: COLOR.footerText,
      });

    } else if (slide.type === 'solution_impact') {
      const d = slide.data;
      sld.addText('SOLUTION & BUSINESS OUTCOME', {
        x: 0.6, y: 0.45, w: 8.8, h: 0.25, fontSize: 11, bold: true, color: COLOR.accentOrange, fontFace: 'Arial',
      });
      sld.addText('Proposed Solution & Directional Business Impact', {
        x: 0.6, y: 0.75, w: 8.8, h: 0.50, fontSize: 22, bold: true, color: COLOR.headerNavy, fontFace: 'Arial',
      });

      // Solution Card
      sld.addShape(prs.ShapeType.roundRect, {
        x: 0.6, y: 1.45, w: 8.8, h: 2.00, fill: { color: COLOR.cardBg }, line: { color: COLOR.borderLight, width: 1 },
      });
      sld.addText('PROPOSED SOLUTION ARCHITECTURE', {
        x: 0.8, y: 1.60, w: 8.4, h: 0.25, fontSize: 11, bold: true, color: COLOR.headerNavy, fontFace: 'Arial',
      });
      sld.addText(d.subtitle, {
        x: 0.8, y: 1.90, w: 8.4, h: 0.30, fontSize: 10.5, italic: true, color: COLOR.textMuted, fontFace: 'Arial',
      });
      const solBullets = d.deeperInsightsBullets.slice(0, 2).map(b => ({ text: b, options: { bullet: true, fontSize: 10, color: COLOR.textDark } }));
      sld.addText(solBullets, { x: 0.8, y: 2.25, w: 8.4, h: 1.05 });

      // Impact Card
      sld.addShape(prs.ShapeType.roundRect, {
        x: 0.6, y: 3.65, w: 8.8, h: 1.25, fill: { color: COLOR.impactBg }, line: { color: COLOR.impactBorder, width: 1 },
      });
      sld.addText('POTENTIAL BUSINESS IMPACT', {
        x: 0.8, y: 3.80, w: 8.4, h: 0.25, fontSize: 11, bold: true, color: COLOR.accentOrange, fontFace: 'Arial',
      });
      sld.addText(d.impactDescription, {
        x: 0.8, y: 4.10, w: 8.4, h: 0.65, fontSize: 10, color: COLOR.textDark, fontFace: 'Arial', lineSpacingMultiple: 1.2,
      });

      sld.addText(`${d.evidenceFootnote}  ·  Slide ${idx + 1} of ${slides.length}`, {
        x: 0.6, y: 5.20, w: 8.8, h: 0.25, fontSize: 8, italic: true, color: COLOR.footerText,
      });

    } else if (slide.type === 'why_econz_evidence') {
      const d = slide.data;
      sld.addText('WHY ECONZ & EVIDENCE', {
        x: 0.6, y: 0.45, w: 8.8, h: 0.25, fontSize: 11, bold: true, color: COLOR.accentOrange, fontFace: 'Arial',
      });
      sld.addText('Enterprise Grounding & Supporting Capabilities', {
        x: 0.6, y: 0.75, w: 8.8, h: 0.50, fontSize: 22, bold: true, color: COLOR.headerNavy, fontFace: 'Arial',
      });

      // Capabilities Grid Card
      sld.addShape(prs.ShapeType.roundRect, {
        x: 0.6, y: 1.45, w: 8.8, h: 2.10, fill: { color: COLOR.cardBg }, line: { color: COLOR.borderLight, width: 1 },
      });
      sld.addText('SUPPORTING ECONZ CAPABILITIES', {
        x: 0.8, y: 1.65, w: 8.4, h: 0.25, fontSize: 11, bold: true, color: COLOR.headerNavy, fontFace: 'Arial',
      });
      const capBullets = d.capabilities.map(c => ({ text: c, options: { bullet: true, fontSize: 10, color: COLOR.textDark, lineSpacingMultiple: 1.3 } }));
      sld.addText(capBullets, { x: 0.8, y: 1.95, w: 8.4, h: 1.45 });

      // Evidence Card
      sld.addShape(prs.ShapeType.roundRect, {
        x: 0.6, y: 3.75, w: 8.8, h: 1.15, fill: { color: COLOR.cardBg }, line: { color: COLOR.borderLight, width: 1 },
      });
      sld.addText('GROUNDING & EVIDENCE BASE', {
        x: 0.8, y: 3.90, w: 8.4, h: 0.25, fontSize: 11, bold: true, color: COLOR.textLight, fontFace: 'Arial',
      });
      sld.addText(d.evidenceFootnote, {
        x: 0.8, y: 4.20, w: 8.4, h: 0.55, fontSize: 9.5, italic: true, color: COLOR.textMuted, fontFace: 'Arial',
      });

      sld.addText(`Slide ${idx + 1} of ${slides.length}`, {
        x: 0.6, y: 5.20, w: 8.8, h: 0.25, fontSize: 8, italic: true, color: COLOR.footerText,
      });

    } else {
      // Content Agent Presentation Slide Deck Layout
      const typeLabel = (slide.slide_type || 'EXECUTIVE BRIEFING').replace(/_/g, ' ').toUpperCase();
      sld.addText(`SLIDE ${idx + 1} · ${typeLabel}`, {
        x: 0.6, y: 0.40, w: 8.8, h: 0.25,
        fontSize: 10, bold: true, color: COLOR.accentOrange, fontFace: 'Arial',
      });
      sld.addText(slide.title || 'Slide Title', {
        x: 0.6, y: 0.70, w: 8.8, h: 0.50,
        fontSize: 22, bold: true, color: COLOR.headerNavy, fontFace: 'Arial',
      });

      // Card Container for Bullets
      sld.addShape(prs.ShapeType.roundRect, {
        x: 0.6, y: 1.35, w: 8.8, h: 3.65,
        fill: { color: COLOR.cardBg },
        line: { color: COLOR.borderLight, width: 1 },
        rectRadius: 0.05,
      });

      const bulletObjs = (slide.bullets || []).map((b) => ({
        text: cleanSlideText(b),
        options: { bullet: true, fontSize: 11, color: COLOR.textDark, fontFace: 'Arial', lineSpacingMultiple: 1.35 },
      }));
      sld.addText(bulletObjs, { x: 0.85, y: 1.55, w: 8.3, h: 3.25 });

      sld.addText(`Slide ${idx + 1} of ${slides.length}  ·  ${BRAND.name}`, {
        x: 0.6, y: 5.20, w: 8.8, h: 0.25, fontSize: 8, italic: true, color: COLOR.footerText,
      });
    }
  });

  const safeName = (titleForFilename || 'Repository_AI_Presentation')
    .replace(/[^a-zA-Z0-9_\-\s]/g, '')
    .replace(/\s+/g, '_')
    .slice(0, 60);
  await prs.writeFile({ fileName: `${safeName}.pptx` });
}

// ── EML Export ────────────────────────────────────────────────────────────────

export function exportEML(subject, bodyText) {
  const cleanSubject = (subject || 'Pitch').replace(/[\r\n]/g, ' ');
  const eml = [
    'From: me',
    'To: ',
    `Subject: ${cleanSubject}`,
    'MIME-Version: 1.0',
    'Content-Type: text/plain; charset=UTF-8',
    '',
    bodyText || '',
  ].join('\r\n');

  const blob = new Blob([eml], { type: 'message/rfc822' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${cleanSubject.slice(0, 60).replace(/[^a-zA-Z0-9_\-\s]/g, '')}.eml`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

// ── Gmail OAuth Send ──────────────────────────────────────────────────────────

export function sendViaGmail(subject, bodyText, clientId, { onSuccess, onError } = {}) {
  if (!clientId) {
    console.warn('No GOOGLE_CLIENT_ID configured.');
    return;
  }

  const message = [
    'To: ',
    `Subject: ${subject}`,
    'Content-Type: text/plain; charset=UTF-8',
    'MIME-Version: 1.0',
    '',
    bodyText,
  ].join('\n');

  const encodedMessage = btoa(unescape(encodeURIComponent(message)))
    .replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');

  const tokenClient = window.google.accounts.oauth2.initTokenClient({
    client_id: clientId,
    scope: 'https://www.googleapis.com/auth/gmail.send',
    callback: async (tokenResponse) => {
      if (tokenResponse.error) {
        if (onError) onError(tokenResponse.error);
        return;
      }
      try {
        const resp = await fetch('https://gmail.googleapis.com/gmail/v1/users/me/messages/send', {
          method: 'POST',
          headers: { Authorization: `Bearer ${tokenResponse.access_token}`, 'Content-Type': 'application/json' },
          body: JSON.stringify({ raw: encodedMessage }),
        });
        if (resp.ok) { if (onSuccess) onSuccess(); }
        else { const err = await resp.json(); if (onError) onError(err); }
      } catch (e) { if (onError) onError(e); }
    },
  });
  tokenClient.requestAccessToken();
}


