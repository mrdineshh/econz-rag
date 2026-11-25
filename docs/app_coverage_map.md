# Everything in the app, and where it sits in the new layout

Layout: left sidebar (conversations), centre (thread, composer with the mascot), right Context panel (collapsible), profile panel (top right), and full pages for the three administrator tools. Status as of 2026-11-24; nothing below is deployed yet.

## What a person uses

| Feature | Where it lives now | Status |
|---|---|---|
| Ask, stream an answer, see the stage | Thread, mascot in the chat box, progress line | Done |
| Conversation names | Sidebar: a rule names it at once, the small model renames it a few seconds later; grouped by date; search; rename; delete | Done (model naming runs only on the server; checked once against the live model) |
| Attach a file, start from a customer's file | Composer attach button, chips on the turn | Unchanged, styled |
| Answer cards: summary, synthesis, company context | Thread, shared card kit | Done |
| Deliverables: email, pitch, deck, one-slide, document | Thread, shared card kit; Revise panel under each | Done (pitch, document, one-slide cards styled through CSS, not rendered in my check) |
| Save to Google Drive | Profile > Google Drive; "Open in Drive" on cards | Done |
| Evidence and next steps | Context panel | Done |
| New use cases added to the library | Toast on sign-in, then Context panel "New in the library" | Done |
| What became of my request | Toast on sign-in when the team handled one; Profile > "Your requests" with the team's note and a New tag; count on the avatar | NEW, built this pass |
| Send material to the team as a proposed case | Composer attachment flow | Unchanged |
| Report a bug | Context panel for users; Profile > Bug reports for administrators | Done |
| Sign in | Sign-in page | Done |

## What an administrator uses (accounts: the two in ADMIN_EMAILS)

| Feature | Where | Status |
|---|---|---|
| Use case requests inbox | Profile > Administrator > page | Done. Old rows ("create sales pitch for 3rd topic", "What use cases does Econz have, by industry?") are for you to mark handled or leave |
| Knowledge ingestion | Profile > Administrator > page | Done. First real ingestion from the page has not been run: press Ingest after the deploy |
| Bug reports | Profile > Administrator > page | Done |

## Behind the screen (no screen of its own)

| Item | What it is | Status | Where it would show |
|---|---|---|---|
| No-use-case-creation guard | Refuses to invent library cases | In place. Known: judged by share of derived lines, so real library lists are sometimes refused. Fix designed, not approved | Answer badge |
| Own file counts as library support | A customer's attached file can satisfy the "supported by the library" check | Not fixed; changes what answers are allowed, needs your word | Answer badge |
| Query understanding is keyword-first, no accuracy number | Reading real messages from the logs is needed to measure it | Not done; needs your OK to read real messages | None |
| Answer length cap | No output limit on the main answer call; 8,192 / 16,384 proposed | Not built; changes long answers, needs your word | None |
| Model fallback, rate limits, retention purge of attached material | | In place | None |
| Library education content | Content, not code | Added through Knowledge ingestion once written | Knowledge ingestion page |
| Legacy PDF points (1,214) and PDF migration | Never deleted; the PDF-to-Markdown review screen exists | Migration not done, needs an approved step | Knowledge ingestion page |

## Infrastructure (not in the app)

| Item | Status |
|---|---|
| Alerts and uptime checks | Not set up. Needs your approval (creates monitoring in the project) |
| HTTP to HTTPS redirect on the load balancer | Not done. Needs your approval (changes the load balancer) |
| One server instance (min 1, max 1) | Your cost decision; a single instance means a restart is a short outage |
| Release gate | Last full run blocked at 89 of 94; one failure accepted until 2026-12-02; skipped for the last deploy on your order |
| Commits | Nothing since 5e3476f is committed |
