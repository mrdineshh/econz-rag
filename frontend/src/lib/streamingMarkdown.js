/**
 * src/lib/streamingMarkdown.js
 * Make a *partial* Markdown string safe to hand to the Markdown renderer while text is still
 * being revealed, so users never see half-typed syntax (`**Hel`, `[label](ht`, a table row cut
 * in half). Applied only while generation/reveal is in progress; the final text is rendered
 * untouched.
 *
 * Only the end of the text is ever adjusted (a dangling marker is closed or hidden); every
 * complete line before it passes through byte-for-byte.
 */

const FENCE = /^\s*```/gm;
const TABLE_ROW = /^\s*\|/;
const TABLE_SEPARATOR = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;

function countOccurrences(str, needle) {
  let n = 0;
  for (let i = str.indexOf(needle); i !== -1; i = str.indexOf(needle, i + needle.length)) n += 1;
  return n;
}

function closeInlineMarkers(line) {
  let out = line;

  // Dangling link: "[label](https://exa" or "[label" -> hide until it is complete.
  out = out.replace(/\[[^\]]*\]\([^)]*$/, '').replace(/\[[^\]]*$/, '');

  // Inline code.
  if (countOccurrences(out, '`') % 2 === 1) {
    out = out.endsWith('`') ? out.slice(0, -1) : `${out}\``;
  }

  // Bold.
  if (countOccurrences(out, '**') % 2 === 1) {
    out = out.endsWith('**') ? out.slice(0, -2) : `${out}**`;
  }

  // Italic with a single asterisk (ignore list bullets and the bold markers handled above).
  const withoutBold = out.replace(/\*\*/g, '').replace(/^\s*\*\s/, '');
  if (countOccurrences(withoutBold, '*') % 2 === 1) {
    out = out.endsWith('*') ? out.slice(0, -1) : `${out}*`;
  }
  return out;
}

export function stabilizePartialMarkdown(text) {
  if (!text) return '';

  // Inside an unclosed code fence the renderer already shows the partial block; leave it.
  if ((text.match(FENCE) || []).length % 2 === 1) return text;

  const lines = text.split('\n');
  let tail = lines.pop(); // the unterminated last line ('' when text ends with a newline)

  // Trailing pipe-table block: complete lines that start with "|", plus the tail if it does too.
  let start = lines.length;
  while (start > 0 && TABLE_ROW.test(lines[start - 1])) start -= 1;
  const tailIsRow = TABLE_ROW.test(tail);

  if (start < lines.length || tailIsRow) {
    const tailComplete = tailIsRow && /\|\s*$/.test(tail);
    const completeRows = [...lines.slice(start), ...(tailComplete ? [tail] : [])];
    const hasHeaderAndSeparator = completeRows.length >= 2 && TABLE_SEPARATOR.test(completeRows[1]);
    if (!hasHeaderAndSeparator) {
      // Hold the whole table back until header + separator exist; otherwise the header would
      // flash as a line of pipes and then jump into a table.
      const kept = lines.slice(0, start);
      return kept.length ? `${kept.join('\n')}\n` : '';
    }
    if (tailIsRow && !tailComplete) tail = ''; // half-typed row: show it once it is whole
    return lines.length ? `${lines.join('\n')}\n${tail}` : tail;
  }

  const prefix = lines.length ? `${lines.join('\n')}\n` : '';
  if (/^\s*#{1,6}\s*$/.test(tail)) return prefix;      // a heading mark with no words yet
  return prefix + closeInlineMarkers(tail);
}


/**
 * Answers saved before markers were removed from the text still carry "(inferred)" and
 * "(not confirmed by the documents)". Never show them: what a reader needs to know is said once, in words,
 * by the notice or closing line the server adds.
 */
export function stripLegacyMarkers(text) {
  if (!text) return text;
  return String(text)
    // answers saved earlier may still carry the list of document names that used to be added under them
    .replace(/\n*^### Also in the knowledge base[ \t]*\n(?:[ \t]*[-*].*(?:\n|$))*/m, '')
    .replace(/[ 	]*\*?\(inferred\)\*?/gi, '')
    .replace(/\*?\(not confirmed by the documents\)\*?[ 	]*/gi, '');
}
