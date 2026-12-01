/**
 * src/components/BugReport.jsx
 * "Report a bug" at the foot of the sidebar opens a pop-up: say what went wrong and add up to three screenshots (pick a file,
 * paste from the clipboard, or capture the screen). Closing it keeps what was typed; Cancel clears it. The administrator sees the
 * report, with the screenshots and what the user was doing, in the bug list.
 */

import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Icon } from './Icon.jsx';
import { submitBugReport } from '../lib/api.js';
import { fileToBase64 } from '../lib/attachments.js';
import {
  IMAGE_ACCEPT, MAX_DESCRIPTION, MAX_IMAGES, MAX_IMAGE_BYTES, imageProblem, reportProblem, toRequestImages,
} from '../lib/bugReport.js';

let nextId = 1;

/** One frame of the screen the user picks, as an image file (PNG, or JPEG when the PNG is too large). */
async function captureScreen() {
  const stream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false });
  try {
    const video = document.createElement('video');
    video.muted = true;
    video.srcObject = stream;
    await video.play();
    await new Promise((resolve) => setTimeout(resolve, 350));        // let the first real frame arrive
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    const toBlob = (type, quality) => new Promise((resolve) => canvas.toBlob(resolve, type, quality));
    let blob = await toBlob('image/png');
    let name = 'screen.png';
    if (blob && blob.size > MAX_IMAGE_BYTES) { blob = await toBlob('image/jpeg', 0.85); name = 'screen.jpg'; }
    if (!blob) throw new Error('The screen could not be captured.');
    return new File([blob], name, { type: blob.type });
  } finally {
    stream.getTracks().forEach((t) => t.stop());
  }
}

export function BugReport({ context = {}, showToast, defaultOpen = false }) {
  const [open, setOpen] = useState(defaultOpen);
  const [capturing, setCapturing] = useState(false);     // the pop-up steps aside so it is not in the screenshot
  const [text, setText] = useState('');
  const [images, setImages] = useState([]);       // { id, name, size, preview, data_b64? }
  const [sending, setSending] = useState(false);
  const [error, setError] = useState('');
  const [sent, setSent] = useState(false);
  const fileRef = useRef(null);
  const imagesRef = useRef([]);

  useEffect(() => { imagesRef.current = images; }, [images]);
  useEffect(() => () => imagesRef.current.forEach((i) => URL.revokeObjectURL(i.preview)), []);

  const addFiles = (files) => {
    const accepted = [];
    Array.from(files || []).forEach((file) => {
      const problem = imageProblem(file, imagesRef.current.length, accepted.length);
      if (problem) { setError(problem); return; }
      accepted.push({ file, entry: { id: nextId++, name: file.name || 'pasted-image.png', size: file.size, preview: URL.createObjectURL(file) } });
    });
    if (!accepted.length) return;
    setError('');
    setImages((prev) => [...prev, ...accepted.map((a) => a.entry)]);
    accepted.forEach(async ({ file, entry }) => {
      try {
        const data = await fileToBase64(file);
        setImages((prev) => prev.map((i) => (i.id === entry.id ? { ...i, data_b64: data } : i)));
      } catch {
        setImages((prev) => prev.filter((i) => i.id !== entry.id));
        URL.revokeObjectURL(entry.preview);
        setError(`${entry.name} could not be read.`);
      }
    });
  };

  const removeImage = (id) => {
    setImages((prev) => {
      const gone = prev.find((i) => i.id === id);
      if (gone) URL.revokeObjectURL(gone.preview);
      return prev.filter((i) => i.id !== id);
    });
  };

  const handlePaste = (e) => {
    const files = Array.from(e.clipboardData?.files || []).filter((f) => f.type.startsWith('image/'));
    if (files.length) { e.preventDefault(); addFiles(files); }
  };

  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => { if (e.key === 'Escape') setOpen(false); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open]);

  const handleCapture = async () => {
    setError('');
    setCapturing(true);
    try {
      addFiles([await captureScreen()]);
    } catch (err) {
      // the user closing the picker is not an error worth showing
      if (err?.name !== 'NotAllowedError' && err?.name !== 'AbortError') setError(err?.message || 'The screen could not be captured.');
    } finally {
      setCapturing(false);
    }
  };

  const reading = images.some((i) => !i.data_b64);
  const problem = reportProblem(text, reading);

  const reset = () => {
    images.forEach((i) => URL.revokeObjectURL(i.preview));
    setText(''); setImages([]); setError(''); setOpen(false);
  };

  const handleSend = async () => {
    const why = reportProblem(text, reading);
    if (why) { setError(why); return; }
    setSending(true);
    setError('');
    try {
      await submitBugReport({ description: text.trim(), context, images: toRequestImages(images) });
      reset();
      setSent(true);
      showToast?.('Thanks, your bug report was sent.');
      setTimeout(() => setSent(false), 6000);
    } catch (err) {
      setError(err.message || 'The bug report could not be sent. Please try again.');
    } finally {
      setSending(false);
    }
  };

  const dialog = (
    <div className="modal-backdrop" style={capturing ? { visibility: 'hidden' } : undefined}
      onMouseDown={(e) => { if (e.target === e.currentTarget) setOpen(false); }}>
      <div className="modal" role="dialog" aria-modal="true" aria-labelledby="bug-title">
        <div className="modal-head">
          <div>
            <h2 className="modal-title" id="bug-title">Report a bug</h2>
            <p className="modal-sub">Tell us what went wrong. A screenshot helps.</p>
          </div>
          <button type="button" className="icon-btn" onClick={() => setOpen(false)} aria-label="Close" title="Close"><Icon name="close" /></button>
        </div>
        <form className="bug-form" onSubmit={(e) => { e.preventDefault(); handleSend(); }}>
          <label className="bug-field-label" htmlFor="bug-text">What went wrong?</label>
          <textarea
            id="bug-text"
            className="bug-text"
            rows={4}
            maxLength={MAX_DESCRIPTION}
            placeholder="What did you do, what did you expect, and what happened instead?"
            value={text}
            onChange={(e) => setText(e.target.value)}
            onPaste={handlePaste}
            autoFocus
          />

          {images.length > 0 && (
            <ul className="bug-images" aria-label="Screenshots">
              {images.map((img) => (
                <li key={img.id} className="bug-image">
                  <img src={img.preview} alt={img.name} />
                  {!img.data_b64 && <span className="bug-image-loading">Loading…</span>}
                  <button type="button" className="bug-image-remove" onClick={() => removeImage(img.id)} aria-label={`Remove ${img.name}`}>×</button>
                </li>
              ))}
            </ul>
          )}

          <div className="bug-attach-row">
            <input
              ref={fileRef} type="file" accept={IMAGE_ACCEPT} multiple hidden
              onChange={(e) => { addFiles(e.target.files); e.target.value = ''; }}
              aria-hidden="true" tabIndex={-1}
            />
            <button type="button" className="btn-pill" onClick={() => fileRef.current?.click()} disabled={images.length >= MAX_IMAGES}>
              <Icon name="image" /> Add screenshot
            </button>
            {typeof navigator !== 'undefined' && navigator.mediaDevices?.getDisplayMedia && (
              <button type="button" className="btn-pill" onClick={handleCapture} disabled={images.length >= MAX_IMAGES}>
                <Icon name="screen" /> Capture screen
              </button>
            )}
          </div>
          <p className="bug-hint">Up to {MAX_IMAGES} images. You can also paste a screenshot into the box.</p>

          {error && <p className="bug-error" role="alert">{error}</p>}

          <div className="bug-actions">
            <button type="button" className="btn-pill" onClick={reset} disabled={sending}>Cancel</button>
            <button type="submit" className="btn-pill btn-pill--primary" disabled={sending || Boolean(problem)} title={problem || undefined}>
              {sending ? 'Sending…' : 'Send report'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );

  return (
    <div className="bug-report">
      <button type="button" className="side-pill" onClick={() => { setOpen(true); setSent(false); }} aria-haspopup="dialog" title="Report a bug">
        <span className="side-pill-icon"><Icon name="bug" /></span>
        <span className="side-pill-label">Report a bug</span>
      </button>
      {sent && <p className="bug-sent" role="status"><Icon name="check" /> Sent. Thank you.</p>}
      {open && (typeof document === 'undefined' ? dialog : createPortal(dialog, document.body))}
    </div>
  );
}

export default BugReport;
