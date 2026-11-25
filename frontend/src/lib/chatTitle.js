/**
 * src/lib/chatTitle.js
 * The one-line name a conversation gets in the sidebar: a few words about the message, not the whole of it. The server applies the same
 * rule (src/storage/chat_title.py) when the first turn is saved, so the name does not change when the list is reloaded.
 * Keep the two in step: frontend/tests/chatTitle.test.js and tests/test_chat_title.py share their examples.
 */

export const MAX_WORDS = 7;
export const MAX_CHARS = 42;

const art = '(?:(?:a|an|the|some|all|any|few)\\b\\s*)?';
const LEADS = [
  /^(?:hi|hello|hey|hii|good (?:morning|afternoon|evening))\b[\s,!.:-]*/i,
  /^(?:please|kindly|ok(?:ay)?|so|and|also)\b[\s,:-]*/i,
  /^(?:can|could|would|will)\s+(?:you|i|we)\s+(?:please\s+)?(?:(?:get|have|see|know)\s+(?:(?:a|an|the|some|any)\b\s*)?)?/i,
  /^(?:i|we)\s+(?:would like|want|need|wish|am looking|are looking|'d like)\s+(?:to\s+|for\s+)?(?:know\s+|see\s+|get\s+|have\s+)?/i,
  /^(?:i'd like|i’d like)\s+(?:to\s+)?(?:know\s+|see\s+|get\s+|have\s+)?/i,
  /^(?:go through|look at|read|review|summari[sz]e|analy[sz]e)\s+(?:this|the|my|these)\s+(?:document|file|pdf|doc|deck|brief|attachment|material|text)\s+(?:and\s+)?(?:tell me\s+|let me know\s+|say\s+|explain\s+)?/i,
  new RegExp(`^(?:give|show|tell|provide|share|send|get|find|list|explain|describe)\\s+(?:me|us)\\s+${art}`, 'i'),
  /^(?:draft|create|make|prepare|write|build|generate|produce)\s+(?:me|us)?\s*(?:(?:a|an|the|some)\b\s*)?/i,
  /^(?:what|which|who|how|why|when|where)\s+(?:are|is|do|does|did|can|could|would|should|to)\s+(?:(?:the|a|an|your|our|you)\b\s*)?/i,
  /^(?:tell me|let me know|may i know|i want to know|do you know)\s+(?:about\s+|what\s+|which\s+|how\s+)?(?:(?:the|a|an)\b\s*)?/i,
  /^(?:is there|are there|do you have|have you got)\s+(?:(?:any|a|an|the)\b\s*)?/i,
  /^(?:about|regarding|on)\s+(?:(?:the|a|an)\b\s*)?/i,
];
const TAIL = /[\s?.!,;:]+$/;
const GREETING_ONLY = /^(?:hi|hello|hey|hii)\b[\s,!.]*(?:\w+\s*){0,2}[\s?.!]*$/i;
const WHAT_HAVE = /^what\s+(.+?)\s+(?:does|do)\s+(?:econz|you|your team|the team)\s+have\b[,\s]*(.*)$/i;

const upFirst = (s) => s.charAt(0).toUpperCase() + s.slice(1);

/** A few words about the message: at most MAX_WORDS words and MAX_CHARS characters, first letter capital. */
export function shortTitle(query, fallback = 'New Conversation') {
  let text = String(query ?? '').split(/\s+/).filter(Boolean).join(' ');
  text = text.replace(/^\[\s*(?:qa|test)\s*\]\s*/i, '');
  if (!text) return fallback;
  if (GREETING_ONLY.test(text)) return upFirst(text.replace(TAIL, ''));
  const what = WHAT_HAVE.exec(text);
  if (what) text = [what[1], what[2]].filter(Boolean).join(' ');
  let stripped = text;
  for (let pass = 0; pass < 3; pass += 1) {
    const before = stripped;
    for (const lead of LEADS) stripped = stripped.replace(lead, '').trimStart();
    if (stripped === before) break;
  }
  stripped = stripped.replace(TAIL, '');
  if (stripped.length < 3) stripped = text.replace(TAIL, '');             // the whole message was lead-in: use the message itself
  const words = stripped.split(' ');
  let cut = words.length > MAX_WORDS;
  let title = words.slice(0, MAX_WORDS).join(' ');
  if (title.length > MAX_CHARS) {
    const head = title.slice(0, MAX_CHARS);
    title = head.includes(' ') ? head.slice(0, head.lastIndexOf(' ')) : head;
    cut = true;
  }
  title = upFirst(title.replace(TAIL, ''));
  return cut ? `${title}...` : (title || fallback);
}
