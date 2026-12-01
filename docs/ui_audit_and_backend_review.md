# How the app works, the UI audit, and the backend review

Written 27 Nov 2026. The redesign described here is built and tested locally and is **not deployed**.

## 1. How each process works

**Sign-in.** Google sign-in through Firebase. The server reads the verified email on every request; administrators are the emails in
`ADMIN_EMAILS`. The profile role is a label and gives no rights.

**Asking a question.**
1. The question (and any attached files, read for that conversation only) goes to `/api/generate/stream`.
2. A model works out the intent and the industry.
3. Search runs twice: meaning search in Qdrant, keyword search in PostgreSQL. The two lists are merged.
4. Google's ranking service reorders the results. It is not trained on your library, so new documents need nothing from it.
5. The answer is written from those passages, checked against them, and streamed back with up to four follow-up questions.

**Adding knowledge.**
1. The administrator adds files. PDF, Word, PowerPoint and text are converted to Markdown; each file lands in
   `gs://econz-rag-assets/sources/<industry>/`.
2. The update reads every file in the bucket, splits it into chunks, and saves them to PostgreSQL.
3. Only new or changed chunks are embedded, into a **copy** of the Qdrant index, which is stored in the bucket.
4. Publishing swaps the running app to that copy and drops everything cached about the old library. With "Add to the assistant
   automatically" on, this happens by itself. A scan, or a conversion containing numbers the original does not have, waits for a person.
5. "Undo last publish" returns to the previous index.

**Requests.** A question the library cannot answer is logged automatically. A person can also send attached material, rate an answer,
or type a request in their profile. The administrator adds a note and marks it "added to library"; the person sees the status.

**Emails, decks, documents, pitches.** Generated from the same passages, limited per person per day, optionally saved to Google Drive.

**Bug reports.** Sent with screenshots from the bottom of the sidebar; the administrator resolves them in the console.

## 2. UI audit: every component

Rebuilt to the reference images: a soft grey canvas, white floating panels with large corners, ink-black and coral actions, pill tabs,
capsule starting points, one font (Onest), light and dark. One stylesheet (`frontend/src/index.css`), colours only in tokens.

"Seen" = checked on screen in a real browser with test data. "Code" = styled, not screenshotted.

### Frame

| Component | Design now | Checked |
|---|---|---|
| App canvas | Soft grey, 14px gaps between panels | Seen |
| Sidebar panel | White floating card; folds to a slim rail; slides over the page on narrow screens | Seen |
| Logo | Repository AI logo (`components/Brand.jsx`): full when the sidebar is open, the mark alone when folded | Seen |
| Fold arrow | Small round button | Seen |
| "New Conversation" button | Coral pill, lifts on hover | Seen |
| Search chats button | Black round button; opens the search box | Seen |
| Search box | Grey pill with icon | Seen |
| "Recent chats" heading | Row with a turning chevron | Seen |
| Day group label (Today, Yesterday) | Small grey label with divider | Seen |
| Conversation row | Pill with chat icon; coral tint when open | Seen |
| Rename and delete buttons | Appear on hover | Seen |
| Rename field, save and cancel | Inline pill field | Seen |
| Empty list and no-match text | Centred grey text | Code |
| "Report a bug" button | Outlined pill at the foot | Seen |
| "Sent" note | Green line under the button | Seen |
| Account button | Avatar pill with status dots | Seen |
| Account menu | Opens upward: name, Profile, My requests, Admin console, theme switch, Sign out, count badges | Seen |
| Main panel | Light grey card | Seen |
| Top bar: conversation title | Pill on hover, pencil; click to rename | Seen |
| Top bar: page name | Back arrow, round icon, title, subtitle | Seen |
| Open-sidebar arrow (narrow screens) | Round button with alert dot | Seen |
| Dimmed backdrop (narrow screens) | Fades in | Seen |
| Toast | Black pill, top centre | Seen |
| Scrollbars | Slim, theme-coloured | Seen |

### Chat

| Component | Design now | Checked |
|---|---|---|
| Welcome mark, headline, subtitle | Logo mark, large bold headline; no badge | Seen |
| Four starting-point buttons | Capsules with a round icon, lift on hover | Seen |
| Loading and failed history messages, Retry | Centred text | Code |
| Question (user turn) | Avatar and text, no bubble | Seen |
| Attached file chips on a question | Grey pills | Code |
| Assistant label and status badge | Coral spaced label, grey badge with green dot | Seen |
| Answer text: headings, lists, bold, links | Open on the page, coral bullets, no boxes | Seen |
| Answer tables, quotes, code, numbered steps | Rounded white surfaces | Code |
| Typing cursor | Coral pulsing dot | Seen |
| Progress pill and placeholder lines | Pill with moving dots, shimmering card | Seen |
| Like, dislike, copy | One rounded group | Seen |
| Revise with AI, Regenerate | Separate pills, Regenerate on the right | Seen |
| "What did you expect?" box, Send, Skip | White card | Seen |
| Send-material button and confirm | Outlined pills | Code |
| Error note and Retry; stopped note | Red or amber tinted card | Seen (error) |
| Notices (template, proposal) | Amber strip | Code |
| Company context card | White card | Code |
| Turn divider | Hairline | Seen |

### Message box

| Component | Design now | Checked |
|---|---|---|
| Message box | Floating pill, coral ring when typing; grows with new lines | Seen |
| Mascot and its speech bubble | Coral and charcoal, no sparkles; bubble hidden while files are attached | Seen |
| Attach button | Round, tilts on hover | Seen |
| Text field | Borderless | Seen |
| Send and stop buttons | Coral round; grey when empty | Seen |
| Attached file chips, remove button, reading and error states | Pills | Code |
| Drag-and-drop highlight | Coral tint | Code |

### Suggested questions (right side)

| Component | Design now | Checked |
|---|---|---|
| Edge tab | Folded by default; pulse while working, count badge when new | Seen |
| Panel and hide arrow | White floating card; overlays below 1280px | Seen |
| Question cards (up to 4) | Round arrow turns coral on hover; click fills the box and folds the panel | Seen |
| Waiting placeholders | Shimmering blocks | Code |

### Created material

| Component | Design now | Checked |
|---|---|---|
| One-pager / document card | Round icon, title, chips, "View full content" | Seen |
| Its buttons: Connect Drive, Open in Drive, Retry, Copy, .md, Download .docx | Pills; download is black | Seen (download works) |
| Deck card: Drive button, Download .pptx | Pills; download is black | Seen (download works) |
| Email card: Copy, Download .eml, call-to-action block | Same frame | Seen |
| Email edit fields, claims-to-review box | Filled fields, amber box | Code |
| Pitch card: Edit, Copy, Regenerate, .txt | Sections split by hairlines | Seen |
| Pitch editing: fields, Save, Cancel | Filled fields | Seen |
| Change box: field, Revise with AI, Regenerate | White card | Seen |
| Version chips, Stop, progress and error lines | Small pills | Code |

### Pop-ups

| Component | Design now | Checked |
|---|---|---|
| Report a bug | Centred pop-up; Escape or a click outside keeps the text, Cancel clears it | Seen |
| Its field, Add screenshot, Capture screen, Cancel, Send, close | Pills | Seen |
| Screenshot thumbnails and remove button | Rounded tiles | Code |
| Account menu | See Frame | Seen |

### Profile

| Component | Design now | Checked |
|---|---|---|
| Account / My requests tabs | Segmented pill | Seen |
| Name card, role tag, conversation count | Large number | Seen |
| Role field, Save, saved note | Filled field | Seen |
| Light / Dark / System switch | Segmented pill | Seen |
| Google Drive card, Connect / Disconnect | White card | Seen (not connected) |
| Sign out | Outlined pill | Seen |
| Request rows, status chips, "New" tag, team note | Soft rows that lift on hover | Seen |
| "Ask for a use case" form | Side card | Seen |
| "New in the library" list | Soft rows | Code |

### Admin console

| Component | Design now | Checked |
|---|---|---|
| Knowledge / Requests / Bug reports tabs with counts | Segmented pill | Seen |
| List tabs, search, filter, refresh | Pills | Seen |
| Empty state and its drawing | White card | Seen |
| Request card: Email, note field, Mark as added / Reopen | White card | Seen |
| Sent-material details and Copy text | Folded block | Code |
| Bug card: details, screenshots, note, Resolve / Reopen | White card | Seen |
| Knowledge status strip and 1-2-3 steps | One card | Seen |
| Ready-to-publish card, Details, Publish | Coral outline | Seen |
| Failed-update alert | Red strip | Code |
| Automatic switch, industry list, new-industry field, replace box | Switch and filled fields | Seen |
| Drop area | Dashed, turns coral | Seen |
| File rows, type badge, status chip, remove, Retry, Clear all | Soft rows | Seen |
| Add, Preview first, Update library, Undo last publish | Pills and links | Seen |
| Live library facts, recent updates, technical report | Side cards | Seen |

### Sign-in and loading

| Component | Design now | Checked |
|---|---|---|
| Full logo with its line, headline, four benefit cards | Cards that lift; one column below 1000px | Seen |
| Sign-in card, Google button, error line, help text | Black pill button | Seen (no error) |
| Loading spinner | Coral ring | Code |

### Not used by the app
`DeckCards.jsx`, `OneSlideCard.jsx`, `SummaryCard.jsx` and `SynthesisCard.jsx` are imported nowhere. They were not restyled and can be
deleted.

### Still to do
- Deleting a conversation has no confirmation.
- The rows marked "Code" have not been looked at on screen.
- Answer actions appear while the last words are still typing out.

## 3. Backend and database review

Scores are my judgement from what I read and queried. "After" assumes the fix in the same row is done.

| Rank | Area | Now | After | What is wrong | Fix |
|---|---|---|---|---|---|
| 1 | Data safety | 2/10 | 9/10 | Cloud SQL **backups and point-in-time recovery are off**; one zone; the live code is not committed | Turn both on; commit; consider high availability |
| 2 | Access | 5/10 | 8/10 | The service account the app runs as has the project **Editor** role; the database has a public IP | Remove Editor, keep only the roles used; use private access |
| 3 | Vector store | 4/10 | 8/10 | Qdrant runs inside the container, which caps the app at one instance; each publish ships the whole index | Move vectors to pgvector in Cloud SQL, or a managed Qdrant |
| 4 | Monitoring | 3/10 | 7/10 | No alerting in the repository (I did not check Cloud Monitoring) | Alerts on errors, failed updates, slow answers |
| 5 | Search quality | 6/10 | 8/10 | Two content stores: 1,214 older PDF-based entries beside 361 new ones; later parts of a split section lose their heading | Re-ingest the old PDFs through the pipeline; add title and heading to every chunk; measure before and after |
| 6 | Update pipeline | 6/10 | 8.5/10 | Runs inside the web service with throttled CPU; re-reads the whole library each time; no way to delete a document | A Cloud Run job; incremental processing; a delete action |
| 7 | Database design | 5/10 | 8/10 | Tables are created on first use in several places; only one migration; smallest shared-core machine | Manage all tables with migrations; size the machine from real load |
| 8 | Release process | 6/10 | 8.5/10 | One test fails in production settings; the last deploy skipped the release gate | Fix the test; run the gate every release |
| 9 | Code upkeep | 5/10 | 7.5/10 | `api/server.py` is over 2,200 lines; template lookup from the database has a broken import | Split the routes by area; fix the import |

Overall today about **4.7/10**; with all of the above about **8/10**.

**Order that does not disturb how people use the app**
1. Backups and point-in-time recovery (a setting; no app change).
2. Commit the code.
3. Fix the failing test, run the release gate.
4. Narrow the service account (try on a no-traffic revision first).
5. Alerts, then the update pipeline as a job.
6. Re-ingest the old PDFs and improve chunking, comparing answers on your usual questions first.
7. Move the vectors last: it is the biggest change.
