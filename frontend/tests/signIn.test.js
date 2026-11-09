import test from 'node:test';
import assert from 'node:assert/strict';
import { DomainNotAllowedError, emailAllowed, likelySignedIn, rememberSession, signInMessage } from '../src/lib/signIn.js';

const memoryStorage = () => {
  const data = new Map();
  return { getItem: (k) => (data.has(k) ? data.get(k) : null), setItem: (k, v) => data.set(k, String(v)), removeItem: (k) => data.delete(k) };
};

test('with no allowed domains everyone is welcome; with some, only those domains', () => {
  assert.equal(emailAllowed('anyone@gmail.com', []), true);
  assert.equal(emailAllowed('a@econz.net', ['econz.net']), true);
  assert.equal(emailAllowed('A@Econz.NET', ['econz.net']), true);                       // case does not matter
  assert.equal(emailAllowed('a@demo.econz.net', ['econz.net', 'demo.econz.net']), true);
  assert.equal(emailAllowed('a@gmail.com', ['econz.net']), false);
  assert.equal(emailAllowed('a@econz.net.evil.com', ['econz.net']), false);             // not a prefix match
  assert.equal(emailAllowed('a@evil-econz.net', ['econz.net']), false);                 // nor a suffix match
  assert.equal(emailAllowed('', ['econz.net']), false);
  assert.equal(emailAllowed(null, ['econz.net']), false);
});

test('closing the Google window is not an error, so nothing is shown', () => {
  assert.equal(signInMessage({ code: 'auth/popup-closed-by-user' }), '');
  assert.equal(signInMessage({ code: 'auth/cancelled-popup-request' }), '');
});

test('each failure gets a plain sentence that says what to do', () => {
  assert.match(signInMessage({ code: 'auth/popup-blocked' }), /Allow pop-ups/);
  assert.match(signInMessage({ code: 'auth/network-request-failed' }), /connection/);
  assert.match(signInMessage({ code: 'auth/unauthorized-domain' }), /administrator/);
  assert.match(signInMessage({ code: 'auth/too-many-requests' }), /wait a moment/);
  assert.match(signInMessage(new Error('Sign-in is unavailable: authentication is not configured.')), /temporarily unavailable/);
  assert.match(signInMessage(new Error('something odd')), /try again/);
  assert.match(signInMessage(undefined), /try again/);
});

test('a refused account is told which domain to use', () => {
  assert.equal(signInMessage(new DomainNotAllowedError(['econz.net'])), 'Please sign in with your Econz account (@econz.net).');
  assert.equal(
    signInMessage(new DomainNotAllowedError(['econz.net', 'demo.econz.net'])),
    'Please sign in with your Econz account (@econz.net or @demo.econz.net).',
  );
  assert.equal(signInMessage(new DomainNotAllowedError([])), 'Please sign in with your Econz account.');
});

test('the app remembers that someone signed in, and forgets it on sign-out', () => {
  const store = memoryStorage();
  assert.equal(likelySignedIn(store), false);                  // a new visitor
  rememberSession(true, store);
  assert.equal(likelySignedIn(store), true);                   // a returning visitor
  rememberSession(false, store);
  assert.equal(likelySignedIn(store), false);                  // signed out again
});

test('a blocked or missing browser store never breaks the page and means a new visitor', () => {
  const blocked = { getItem() { throw new Error('blocked'); }, setItem() { throw new Error('blocked'); }, removeItem() { throw new Error('blocked'); } };
  assert.equal(likelySignedIn(blocked), false);
  assert.doesNotThrow(() => rememberSession(true, blocked));
  assert.doesNotThrow(() => rememberSession(false, blocked));
});
