/**
 * src/components/SendMaterial.jsx
 * Under an answer to a question about attached material that the library has nothing close to: an OPT-IN way to send the file's text to
 * the team as a proposed new case. Nothing is kept unless the person confirms here. The text is kept 15 days, then deleted.
 */

import { useState } from 'react';
import { Icon } from './Icon.jsx';
import { submitMaterial } from '../lib/api.js';

export function SendMaterial({ attachments, question }) {
  const [step, setStep] = useState('idle');          // idle | confirm | sending | sent
  const [error, setError] = useState('');
  const files = (attachments || []).filter((a) => a?.text);
  if (files.length === 0) return null;

  const send = async () => {
    setStep('sending');
    setError('');
    try {
      await submitMaterial(files, question || '');
      setStep('sent');
    } catch (err) {
      setError(err.message || 'Your material could not be sent. Please try again.');
      setStep('confirm');
    }
  };

  if (step === 'sent') {
    return <p className="send-material-note" role="status"><Icon name="check" /> Sent. The team can read it for 15 days, then it is deleted.</p>;
  }

  return (
    <div className="send-material">
      {step === 'idle' && (
        <button type="button" className="btn-pill" onClick={() => setStep('confirm')}>
          <Icon name="inbox" /> Send this to the team as a proposed new case
        </button>
      )}
      {(step === 'confirm' || step === 'sending') && (
        <div className="send-material-confirm" role="group" aria-label="Send your material to the team">
          <p className="send-material-note">
            The administrators will be able to read {files.length === 1 ? 'your file' : `your ${files.length} files`} ({files.map((f) => f.name).join(', ')}).
            It is kept for 15 days, then deleted, whether or not the use case is added. Only send material you are allowed to share.
          </p>
          {error && <p className="bug-error" role="alert">{error}</p>}
          <div className="send-material-actions">
            <button type="button" className="btn-pill btn-pill--primary" onClick={send} disabled={step === 'sending'}>
              {step === 'sending' ? 'Sending…' : 'Send'}
            </button>
            <button type="button" className="btn-pill" onClick={() => setStep('idle')} disabled={step === 'sending'}>Cancel</button>
          </div>
        </div>
      )}
    </div>
  );
}

export default SendMaterial;
