/**
 * src/lib/bugReport.js
 * Rules and helpers for the bug report form. The server re-checks everything; these give an immediate,
 * readable answer before anything is uploaded.
 */

export const MAX_IMAGES = 3;
export const MAX_IMAGE_BYTES = 4 * 1024 * 1024;
export const MIN_DESCRIPTION = 5;
export const MAX_DESCRIPTION = 4000;

const IMAGE_TYPES = ['image/png', 'image/jpeg', 'image/gif', 'image/webp'];
const IMAGE_EXTENSIONS = ['.png', '.jpg', '.jpeg', '.gif', '.webp'];

/** Value for <input type="file" accept="...">. */
export const IMAGE_ACCEPT = [...IMAGE_TYPES, ...IMAGE_EXTENSIONS].join(',');

function extensionOf(name = '') {
  const dot = name.lastIndexOf('.');
  return dot >= 0 ? name.slice(dot).toLowerCase() : '';
}

/** A readable reason a file cannot be attached as a screenshot, or '' when it can. */
export function imageProblem(file, alreadyAttached = 0, batchIndex = 0) {
  if (alreadyAttached + batchIndex >= MAX_IMAGES) return `You can attach up to ${MAX_IMAGES} images.`;
  const okType = IMAGE_TYPES.includes(file.type) || (!file.type && IMAGE_EXTENSIONS.includes(extensionOf(file.name)));
  if (!okType) return `${file.name || 'That file'} is not a PNG, JPEG, GIF or WebP image.`;
  if (!file.size) return `${file.name || 'The image'} is empty.`;
  if (file.size > MAX_IMAGE_BYTES) return `${file.name || 'The image'} is larger than ${MAX_IMAGE_BYTES / (1024 * 1024)} MB.`;
  return '';
}

/** Whether the report can be sent, and the reason it cannot. */
export function reportProblem(description, imagesReading = false) {
  const text = (description || '').trim();
  if (imagesReading) return 'Wait for the images to finish loading.';
  if (text.length < MIN_DESCRIPTION) return 'Describe what went wrong (a few words is enough).';
  if (text.length > MAX_DESCRIPTION) return `Keep the description under ${MAX_DESCRIPTION} characters.`;
  return '';
}

/**
 * What the administrator is told about the situation, without the user typing it: the conversation, the
 * last question and how it was answered, and the browser. Only short plain strings.
 */
export function bugContext({ sessionId, turn, userAgent, page } = {}) {
  const ctx = {};
  if (sessionId) ctx.session_id = String(sessionId);
  if (turn?.user_query) ctx.last_query = String(turn.user_query).slice(0, 300);
  const badge = turn?.response?.user_facing?.status_badge || turn?.response?.status_badge;
  if (badge) ctx.badge = String(badge);
  if (userAgent) ctx.user_agent = String(userAgent).slice(0, 300);
  if (page) ctx.page = String(page).slice(0, 300);
  return ctx;
}

/** The images as the request wants them: name and base64 only. */
export function toRequestImages(images = []) {
  return images.filter((i) => i.data_b64).map(({ name, data_b64 }) => ({ name, data_b64 }));
}

/** "2026-11-03T09:15:02+00:00" or "2026-11-03 09:15:02" -> a short local date and time; '' when unreadable. */
export function formatWhen(value) {
  if (!value) return '';
  const date = new Date(String(value).includes('T') ? value : `${String(value).replace(' ', 'T')}Z`);
  return Number.isNaN(date.getTime())
    ? ''
    : date.toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
}
