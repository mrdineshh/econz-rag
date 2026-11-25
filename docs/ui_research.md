# UI research: what similar products do, and what we took

Looked at (public pages only, read 2026-11-24): the IntuitionLabs comparison of ChatGPT, Claude, Gemini, Poe and LeChat; the DEV Community guide "AI Chat UI Best Practices"; Fuselab's "Enterprise conversational AI: the interface layer"; vendor pages for Highspot, Seismic and Glean on sales-enablement assistants.
Limits: the IntuitionLabs page was only partly read (the rest came from a summary), the vendor pages are marketing, and none of the sources gives motion, hover or colour specifics. Those choices are ours and follow the brand blue and teal.

| What the products do | Where it came from | What we did |
|---|---|---|
| Collapsible sidebar of conversations, rename, recent first | ChatGPT, Claude | Sidebar with rename and delete; collapses; fades on small screens |
| Sidebar grouped by date, with a title and a time | DEV guide ("grouped by project or date") | Today, Yesterday, Previous 7 days, Previous 30 days |
| Search across sessions ("essential as users accumulate conversations") | DEV guide | Search box in the sidebar, shown once there are 6 or more conversations |
| Short topic title instead of the first message | ChatGPT, Claude, LibreChat, OpenHands (a small model names the chat from the first message) | A rule names it at once; the small model replaces it a few seconds later; a name you typed is never replaced |
| Evidence on the same screen as the answer ("placing the source beside the answer makes checking cheap") | Fuselab, Glean | Context panel beside the answer, with a collapse arrow |
| AI text visually distinct from cited text, and not told apart by colour alone | DEV guide | Assistant header (icon and name), left rule on answer sections, badge for the grounding state |
| Explicit "no source found" and "needs review" states, not one apology | Fuselab | Status badge on every answer (already there); not re-checked that every refusal names what is missing |
| Prominent Stop while streaming | DEV guide | Stop button in the composer (already there); focus behaviour when an answer ends not checked |
| `aria-live` on the streaming answer, visible focus, Escape closes panels | DEV guide | Progress and toast are live regions; teal focus ring on every control; Escape closes the profile |
| Approval before an action runs, showing exactly what will change | Fuselab | Knowledge ingestion: check, then apply, then make live; nothing goes live on its own |
| Thumbs up/down with reasons inline, not in a modal | DEV guide | Existing feedback row with a "why" field |
| Saved chats stay linked to the material behind them | Fuselab | Attachments show as chips on the turn |

Not adopted, on purpose: dark mode (the brief is one blue for everyone), per-model switcher (one assistant), voice mode.
