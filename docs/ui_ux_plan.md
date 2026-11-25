# UI / UX audit and plan

Status key: DONE (built, tested, and checked in a render) - PARTIAL - NOT DONE - REVERTED (was built, then lost from disk) - NEEDS YOU (a decision).
"Checked" means measured or looked at in headless Chrome with the real stylesheet. Nothing here has been checked on another person's computer.

## 1. Everything asked in this conversation

### The last brief (zoom, bot, panel, scrollbar, names, premium look)
| # | Ask | Status | Evidence / what is missing |
|---|---|---|---|
| 1 | One blue theme for every user | DONE (deployed) | light-only declared, solid canvas, no blur, fonts bundled, page never cached. Live CSS verified. Not seen on other screens. |
| 2 | Layout holds when zoomed in and out; 100% is the reference; smaller layout | DONE | 8 widths measured, nothing overflows, chat box and thread stay inside the column. Sizes reduced. |
| 3 | "Zoom effects" (smooth transitions as panels open and close with zoom) | PARTIAL | panels switch at 1280 and 1000 px; the context panel and profile slide in, the sidebar fades out; closing the context panel is still instant. |
| 4 | Bot smaller, fixed to the text box, not movable | DONE | 38 px, inside the box at the left, no drag code. |
| 5 | Bot looks like the Insight Buddy | REVERTED | built earlier, lost when another session restored older files. The small robot on disk is the first design. |
| 6 | Right panel collapses with an arrow and reopens | DONE | arrow in the header, tab on the page edge. |
| 7 | Scrollbar outside the box | DONE | one global slim, inset scrollbar with no arrows; checked on the conversation and the profile panel. |
| 8 | Recent chats show a one-line name, not the whole question | DONE | new and old chats renamed by one rule (Python + JS, tested); sidebar grouped Today / Yesterday / Previous 7 / 30 days. Rule is deterministic, not an AI summary. |
| 9 | Restructure every container, chip, box and page for a premium look | PARTIAL | done: shared card kit (all answer and deliverable cards), grouped sidebar, assistant header, flat answer sections, Insight Buddy in the box, profile, sign-in. Welcome hero was already in the new style. Pitch, document and one-slide cards get the kit through CSS but were not rendered in my check. Structure is the same three columns, the same cards. This is why it "looks the same". |
| 10 | Take reference from similar products | DONE | docs/ui_research.md: what was read, what it said, what we took. Limits stated there. |
| 11 | Shades of the same colours to enhance the look | DONE | teal 50-700 and navy 50-900 used for tiles, chips, hovers and borders; every colour in a rule is now a token (a test fails on any raw colour). |
| 12 | Smooth hover and transitions | PARTIAL | hover and focus transitions on buttons, chips, cards, rows, search; panels, profile and toasts animate IN. Closing is instant (panels unmount at once); an exit animation needs a delayed unmount, not built. |

### Earlier in the conversation, still open
| Ask | Status |
|---|---|
| Notify a user in the app when the admin handles their request | DONE (toast on sign-in, Profile > Your requests with the note and a New tag, count on the avatar). Choices I made: the note is shown as the admin wrote it; there is no "Not planned" status in the app, only waiting and handled |
| Old rows in the admin inbox | NEEDS YOU (mark handled, or tell me to remove) |
| Close the hole where the customer's own file counts as library support | NOT DONE |
| Understanding is keyword-first; no accuracy number | NOT DONE (needs your OK to read real messages from the logs) |
| No education/campus content in the library | NEEDS YOU (send the files) |
| Alerts / uptime checks, answer length cap, HTTP to HTTPS redirect, one server instance | NOT DONE |
| First knowledge ingestion has never finished from the panel | NEEDS YOU (press Ingest after a deploy) |
| Nothing since commit 5e3476f is committed, and another session is overwriting files in this folder | NEEDS YOU (a commit protects the work) |

## 2. Every screen and component, and what the audit found

| Area | Components | Finding | Fix |
|---|---|---|---|
| Sign-in | AuthGate | own design, not part of the new system | restyle to the same tokens |
| Sidebar | Sidebar, HistoryItem | flat list, no grouping, no dates | group by Today / Yesterday / This week / Earlier |
| Top bar | TopBar, Avatar | fine; no breadcrumb for pages | keep, align icon buttons |
| Welcome | EmptyState | cards only, no hierarchy | hero with accent, suggestion chips |
| Conversation | Turn, MarkdownRenderer, ResponseActions | answer is a card inside a card; user and assistant not distinguished | assistant row with avatar and name, one surface, tidier actions |
| Answer cards | SummaryCard, SynthesisCard, CompanyContextCard, DeckCards | each has its own look | one card kit |
| Deliverables | EmailCard, PitchCard, PresentationCard, OneSlideCard, DocumentCard, RevisableDeliverable | 5 large files, own styles | same card kit, same buttons |
| Composer | Composer, Robot | robot is the first design | restore the Insight Buddy, four faces |
| Context panel | ContextPanel, BugReport | cards fine | spacing, empty state |
| Profile | ProfilePanel | list of boxes | tidy sections |
| Admin pages | AdminIngestionPanel, AdminRequestsPanel, AdminBugsPanel, AdminPageParts | new, follow the reference | scrollbars, spacing |
| Legacy | AdminReviewsPanel | deleted (nothing imported it) | done |
| Small things | Toast, SendMaterial, attachments chips | inconsistent | chip and toast style |
| Stylesheet | index.css, 1,625 lines | 149 hard-coded colours outside the tokens | move colours to tokens as each area is restyled |

## 3. Order of work
1. Chat names (done), sidebar grouping.
2. The mascot: restore the Insight Buddy.
3. The conversation: assistant row, one surface, actions.
4. The card kit applied to answers and deliverables.
5. Welcome, sign-in, profile, toast.
6. Scrollbar audit of every scrolling area; animated panel changes.
7. Re-audit at 8 widths, screenshot every screen, tests, deploy.

See docs/app_coverage_map.md for every feature and open item mapped to where it sits in the new layout.
