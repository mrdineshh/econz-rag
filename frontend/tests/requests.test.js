import test from 'node:test';
import assert from 'node:assert/strict';
import { demandNote, requestMailto, waitingToast, whoIsWaiting } from '../src/lib/requests.js';

test('who is waiting is named as well as the data allows', () => {
  assert.equal(whoIsWaiting({ user_name: 'Asha', user_email: 'asha@econz.net' }), 'Asha (asha@econz.net)');
  assert.equal(whoIsWaiting({ user_email: 'asha@econz.net' }), 'asha@econz.net');
  assert.equal(whoIsWaiting({ user_name: 'Asha' }), 'Asha');
  assert.equal(whoIsWaiting({}), 'A user');
  assert.equal(whoIsWaiting(), 'A user');
});

test('the admin gets a ready-to-send email to the person who asked', () => {
  const link = requestMailto({ user_name: 'Asha Rao', user_email: 'asha@econz.net', request: 'Create a use case for ER waits' });
  assert.ok(link.startsWith('mailto:asha@econz.net?subject='));
  const body = decodeURIComponent(link.split('&body=')[1]);
  assert.match(body, /^Hi Asha,/);                                              // first name only
  assert.match(body, /"Create a use case for ER waits"/);                       // what they asked for
  assert.equal(requestMailto({ request: 'x' }), '');                            // no address: no link
});

test('an email address with unusual characters cannot break out of the link', () => {
  const link = requestMailto({ user_name: 'A&B', user_email: 'a@econz.net', request: 'say "hi" & <b>bye</b>\nnew line' });
  assert.doesNotMatch(link, /[\s<>"]/);
  assert.match(decodeURIComponent(link), /say "hi" & <b>bye<\/b>\nnew line/);
});

test('the admin is told when requests are waiting, and only when there is news', () => {
  assert.equal(waitingToast(0), '');
  assert.equal(waitingToast(1), '1 use case request is waiting for you');           // first look
  assert.equal(waitingToast(3), '3 use case requests are waiting for you');
  assert.equal(waitingToast(4, 3), 'A new use case request is waiting for you');    // one more since last time
  assert.equal(waitingToast(6, 3), '3 new use case requests are waiting for you');
  assert.equal(waitingToast(3, 3), '');                                             // nothing new
  assert.equal(waitingToast(2, 3), '');                                             // some were handled
});

test('how much a gap is wanted is shown', () => {
  assert.equal(demandNote({ asked_count: 1, also_asked_by: 0 }), '');
  assert.equal(demandNote({ asked_count: 3, also_asked_by: 0 }), 'Asked 3 times');
  assert.equal(demandNote({ asked_count: 1, also_asked_by: 1 }), 'Also asked by 1 other person');
  assert.equal(demandNote({ asked_count: 2, also_asked_by: 4 }), 'Asked 2 times, also asked by 4 other people');
});
