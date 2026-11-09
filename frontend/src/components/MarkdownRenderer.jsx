/**
 * frontend/src/components/MarkdownRenderer.jsx
 * Zero-dependency enterprise Markdown renderer for Econz Intelligence.
 * Parses headers, bold, italics, bullet lists, numbered steps (01, 02), code blocks, blockquotes, and paragraphs.
 */

import React from 'react';
import { stripCitationTags } from '../lib/helpers.js';
import { safeHref } from '../lib/safeHref.js';

function renderInline(text) {
  if (!text) return null;

  const parts = [];
  let remaining = text;
  let key = 0;

  // Pattern matches: links [text](url), inline code `code`, **bold**, *italic*, __bold__, _italic_
  const tokenRegex = /(\[[^\]]+\]\([^)]+\)|`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|__[^_]+__|_[^_]+_)/g;
  let lastIndex = 0;
  let match;

  while ((match = tokenRegex.exec(remaining)) !== null) {
    if (match.index > lastIndex) {
      parts.push(remaining.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith('[') && token.includes('](')) {
      const linkMatch = token.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
      if (linkMatch) {
        // Link targets are untrusted (model / KB text): unsafe schemes render as plain text.
        const href = safeHref(linkMatch[2]);
        if (href) {
          parts.push(
            <a key={key++} href={href} target="_blank" rel="noopener noreferrer" className="md-link">
              {linkMatch[1]}
            </a>
          );
        } else {
          parts.push(linkMatch[1]);
        }
      } else {
        parts.push(token);
      }
    } else if (token.startsWith('`') && token.endsWith('`')) {
      parts.push(<code key={key++} className="md-code-inline">{token.slice(1, -1)}</code>);
    } else if ((token.startsWith('**') && token.endsWith('**')) || (token.startsWith('__') && token.endsWith('__'))) {
      parts.push(<strong key={key++} className="md-strong">{token.slice(2, -2)}</strong>);
    } else if ((token.startsWith('*') && token.endsWith('*')) || (token.startsWith('_') && token.endsWith('_'))) {
      parts.push(<em key={key++} className="md-em">{token.slice(1, -1)}</em>);
    } else {
      parts.push(token);
    }
    lastIndex = match.index + token.length;
  }

  if (lastIndex < remaining.length) {
    parts.push(remaining.slice(lastIndex));
  }

  return parts.length > 0 ? parts : text;
}

const TABLE_SEPARATOR = /^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$/;

function splitTableRow(line) {
  return line.replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());
}

function cellAlign(sep) {
  const s = sep.trim();
  if (s.startsWith(':') && s.endsWith(':')) return 'center';
  if (s.endsWith(':')) return 'right';
  return 'left';
}

/**
 * Each "### heading" and the content under it becomes one elevated section card (a use case, a topic).
 * A card ends at the next heading or rule, or at a paragraph that follows its list (a closing
 * question or note), so those read as part of the message and not as part of the card.
 */
function groupSections(elements) {
  const out = [];
  const is = (el, tag) => el && el.type === tag;
  let i = 0;
  let k = 0;
  while (i < elements.length) {
    const el = elements[i];
    if (!is(el, 'h3')) {
      out.push(el);
      i += 1;
      continue;
    }
    const body = [el];
    let sawList = false;
    i += 1;
    while (i < elements.length) {
      const next = elements[i];
      if (is(next, 'h3') || is(next, 'h2') || is(next, 'h1') || is(next, 'hr')) break;
      if (sawList && is(next, 'p')) break;
      if (is(next, 'ul') || is(next, 'ol')) sawList = true;
      body.push(next);
      i += 1;
    }
    out.push(<section key={`sec-${k++}`} className="md-section">{body}</section>);
  }
  return out;
}

export function MarkdownRenderer({ children }) {
  if (!children || typeof children !== 'string') {
    return null;
  }

  // Clean any internal provenance/status tags
  const cleanContent = stripCitationTags(children);

  const lines = cleanContent.split('\n');
  const elements = [];
  let currentList = null;
  let listType = null; // 'ul' | 'ol'
  let inCodeBlock = false;
  let codeBlockContent = [];
  let key = 0;

  const flushList = () => {
    if (currentList && currentList.length > 0) {
      if (listType === 'ol') {
        elements.push(<ol key={key++} className="md-ol">{currentList}</ol>);
      } else {
        elements.push(<ul key={key++} className="md-ul">{currentList}</ul>);
      }
      currentList = null;
      listType = null;
    }
  };

  for (let i = 0; i < lines.length; i++) {
    const rawLine = lines[i];
    const line = rawLine.trim();

    // Code blocks
    if (line.startsWith('```')) {
      flushList();
      if (inCodeBlock) {
        elements.push(
          <pre key={key++} className="md-pre">
            <code>{codeBlockContent.join('\n')}</code>
          </pre>
        );
        codeBlockContent = [];
        inCodeBlock = false;
      } else {
        inCodeBlock = true;
      }
      continue;
    }

    if (inCodeBlock) {
      codeBlockContent.push(rawLine);
      continue;
    }

    if (!line) {
      flushList();
      continue;
    }

    // GFM pipe table: header row + separator row (|---|:---:|) + body rows
    if (line.startsWith('|') && i + 1 < lines.length && TABLE_SEPARATOR.test(lines[i + 1].trim())) {
      flushList();
      const header = splitTableRow(line);
      const aligns = splitTableRow(lines[i + 1].trim()).map(cellAlign);
      const body = [];
      let j = i + 2;
      while (j < lines.length && lines[j].trim().startsWith('|')) {
        body.push(splitTableRow(lines[j].trim()));
        j += 1;
      }
      elements.push(
        <div key={key++} className="md-table-wrap">
          <table className="md-table">
            <thead>
              <tr>
                {header.map((cell, c) => (
                  <th key={c} style={{ textAlign: aligns[c] || 'left' }}>{renderInline(cell)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {body.map((row, r) => (
                <tr key={r}>
                  {header.map((_, c) => (
                    <td key={c} style={{ textAlign: aligns[c] || 'left' }}>{renderInline(row[c] || '')}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      i = j - 1;
      continue;
    }

    // Horizontal Rule
    if (/^(---+|\*\*\*+|___+)$/.test(line)) {
      flushList();
      elements.push(<hr key={key++} className="md-hr" />);
      continue;
    }

    // Headings
    if (line.startsWith('#### ')) {
      flushList();
      elements.push(<h4 key={key++} className="md-h4">{renderInline(line.slice(5))}</h4>);
      continue;
    }
    if (line.startsWith('### ')) {
      flushList();
      elements.push(<h3 key={key++} className="md-h3">{renderInline(line.slice(4))}</h3>);
      continue;
    }
    if (line.startsWith('## ')) {
      flushList();
      elements.push(<h2 key={key++} className="md-h2">{renderInline(line.slice(3))}</h2>);
      continue;
    }
    if (line.startsWith('# ')) {
      flushList();
      elements.push(<h1 key={key++} className="md-h1">{renderInline(line.slice(2))}</h1>);
      continue;
    }

    // Blockquotes
    if (line.startsWith('> ')) {
      flushList();
      elements.push(<blockquote key={key++} className="md-blockquote">{renderInline(line.slice(2))}</blockquote>);
      continue;
    }

    // Step indicators like: "01 Monitor" or "02 Identify" or "Step 1: ..."
    const stepMatch = line.match(/^(?:0([1-9])|Step\s+([1-9]))[:\s–—]+(.*)$/i);
    if (stepMatch && stepMatch[3]) {
      flushList();
      const stepNum = stepMatch[1] ? `0${stepMatch[1]}` : `0${stepMatch[2]}`;
      const stepText = stepMatch[3];
      elements.push(
        <div key={key++} className="md-step-row">
          <div className="md-step-num">{stepNum}</div>
          <div className="md-step-content">{renderInline(stepText)}</div>
        </div>
      );
      continue;
    }

    // Unordered list item (- item, * item, • item)
    const ulMatch = line.match(/^[-*•]\s+(.*)$/);
    if (ulMatch) {
      if (listType !== 'ul') {
        flushList();
        listType = 'ul';
        currentList = [];
      }
      currentList.push(<li key={key++} className="md-li">{renderInline(ulMatch[1])}</li>);
      continue;
    }

    // Ordered list item (1. item)
    const olMatch = line.match(/^(\d+)\.\s+(.*)$/);
    if (olMatch) {
      if (listType !== 'ol') {
        flushList();
        listType = 'ol';
        currentList = [];
      }
      currentList.push(<li key={key++} className="md-li">{renderInline(olMatch[2])}</li>);
      continue;
    }

    // Normal paragraph line
    flushList();
    elements.push(<p key={key++} className="md-p">{renderInline(line)}</p>);
  }

  flushList();

  if (inCodeBlock && codeBlockContent.length > 0) {
    elements.push(
      <pre key={key++} className="md-pre">
        <code>{codeBlockContent.join('\n')}</code>
      </pre>
    );
  }

  return <div className="markdown-content">{groupSections(elements)}</div>;
}

export default MarkdownRenderer;
