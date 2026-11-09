/**
 * src/lib/attachments.js
 * Rules for files attached in the chat box. The server re-checks all of them; these only give an
 * immediate, readable answer before anything is uploaded.
 */

export const MAX_FILES = 5;
export const MAX_FILE_BYTES = 10 * 1024 * 1024;

const EXTENSIONS = [
  '.pdf', '.docx', '.pptx', '.txt', '.md', '.csv', '.tsv', '.json', '.html', '.htm', '.eml',
  '.png', '.jpg', '.jpeg', '.webp', '.gif', '.heic', '.heif',
];

/** Value for <input type="file" accept="...">. */
export const ACCEPT = EXTENSIONS.join(',');

export const DEFAULT_ATTACHMENT_QUERY = 'Create a use case from the attached material.';

export function extensionOf(name = '') {
  const dot = name.lastIndexOf('.');
  return dot >= 0 ? name.slice(dot).toLowerCase() : '';
}

export function formatSize(bytes = 0) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/** An error message for a file that cannot be attached, or '' when it can. */
export function fileProblem(file, alreadyAttached = 0, batchIndex = 0) {
  if (alreadyAttached + batchIndex >= MAX_FILES) return `You can attach up to ${MAX_FILES} files per message.`;
  if (!EXTENSIONS.includes(extensionOf(file.name))) {
    return `${file.name}: this file type is not supported. Try PDF, Word, PowerPoint, text, email or an image.`;
  }
  if (!file.size) return `${file.name} is empty.`;
  if (file.size > MAX_FILE_BYTES) return `${file.name} is larger than ${formatSize(MAX_FILE_BYTES)}.`;
  return '';
}

/** The attachments the server can use: finished reading, with text. */
export function readyAttachments(attachments = []) {
  return attachments.filter((a) => a.status === 'ready' && a.text);
}

export function isReading(attachments = []) {
  return attachments.some((a) => a.status === 'reading');
}

/** What is sent with the message: only the name and the text. */
export function toRequestAttachments(attachments = []) {
  return readyAttachments(attachments).map(({ name, text }) => ({ name, text }));
}

/** Base64 (no data-URL prefix) of a File, read in the browser. */
export function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = String(reader.result || '');
      resolve(result.slice(result.indexOf(',') + 1));
    };
    reader.onerror = () => reject(new Error(`Could not read ${file.name}.`));
    reader.readAsDataURL(file);
  });
}
