/**
 * src/App.jsx
 * Root component for Repository AI.
 *  - Left sidebar: conversations (an arrow folds it into a slim rail), "Report a bug", and the account button with its menu
 *  - Main area: the chat, the profile page, or the admin console
 *  - Right: follow-up questions, folded into an edge tab until opened
 */

import { useState, useRef, useEffect, useCallback } from 'react';
import { FirebaseAuth } from './lib/firebaseAuth.js';
import {
  fetchSessions,
  fetchSessionHistory,
  deleteSession,
  renameSession,
  generatePitchStream,
  extractAttachment,
  fetchMe,
  fetchAdminSummary,
  fetchIngestionSummary,
  fetchDriveStatus,
  connectGoogleDrive,
  disconnectDrive,
  uploadDeliverableToDrive,
  fetchNotices,
  fetchMyRequests,
  markNoticesSeen,
  fetchProfile,
  saveProfile,
  submitMaterial,
} from './lib/api.js';
import { clearNotifications, deleteNotifications, fetchNotifications, markNotificationsRead } from './lib/teamApi.js';
import { askDesktopPermission, desktopPermission, idsOf, linkTarget, newArrivals, showDesktop } from './lib/notifications.js';
import { NotificationBell } from './components/NotificationBell.jsx';
import { NotificationsPage } from './components/NotificationsPage.jsx';
import { AdminUsersPanel } from './components/AdminUsersPanel.jsx';
import { AdminHealthPanel } from './components/AdminHealthPanel.jsx';
import { StreamCancelledError } from './lib/sse.js';
import { classifyFailure } from './lib/errors.js';
import { OFFLINE_NOTICE, ADMIN_PAGES } from './lib/uiText.js';
import { shortTitle } from './lib/chatTitle.js';
import { handledIds, handledToast, loadSeen, saveSeen, unseenHandled } from './lib/myRequests.js';
import { SIDEBAR_INLINE_MIN, isOverlay, panelChange } from './lib/layout.js';
import { applyTheme, loadTheme } from './lib/theme.js';
import { useToast } from './hooks/useToast.js';
import { AuthGate } from './components/AuthGate.jsx';
import { Sidebar } from './components/Sidebar.jsx';
import { BrandLoader } from './components/Brand.jsx';
import { TopBar } from './components/TopBar.jsx';
import { Composer } from './components/Composer.jsx';
import { EmptyState } from './components/EmptyState.jsx';
import { Turn } from './components/Turn.jsx';
import { Toast } from './components/Toast.jsx';
import { ProfilePage } from './components/ProfilePage.jsx';
import { UserMenu } from './components/UserMenu.jsx';
import { ConsoleTabs } from './components/ConsoleTabs.jsx';
import { SuggestionDrawer, questionsOf } from './components/SuggestionDrawer.jsx';
import { AdminBugsPanel } from './components/AdminBugsPanel.jsx';
import { AdminRequestsPanel } from './components/AdminRequestsPanel.jsx';
import { AdminIngestionPanel } from './components/AdminIngestionPanel.jsx';
import { finishedToast } from './lib/ingestion.js';
import { noticeToast, waitingToast } from './lib/requests.js';
import { likelySignedIn, rememberSession, signInMessage } from './lib/signIn.js';
import { bugContext as buildBugContext } from './lib/bugReport.js';
import { latestAnsweredTurn } from './lib/contextData.js';
import {
  DEFAULT_ATTACHMENT_QUERY, fileProblem, toRequestAttachments,
} from './lib/attachments.js';

// Offline / Error fallback turn shown when API is unreachable
const OFFLINE_RESPONSE = {
  user_facing: {
    status_badge: 'Offline / Disconnected',
    formatted_markdown: `### ${OFFLINE_NOTICE.title}\n${OFFLINE_NOTICE.body}`,
  },
  one_slide_summary: {
    title: OFFLINE_NOTICE.title,
    body: OFFLINE_NOTICE.body,
  },
  email_draft: null,
  overall_status: 'unverified',
  flagged_claims: [],
};

const EMPTY_FILES = [];
const PROFILE_PAGE = { icon: 'user', title: 'Profile', subtitle: 'Your account, preferences and requests.' };
const NOTIFICATIONS_PAGE = { icon: 'bell', title: 'Notifications', subtitle: 'Everything you have been told.' };
const NOTIFICATION_POLL_MS = 30000;
// (SIDEBAR_INLINE_MIN, the width below which the sidebar floats over the page, is in lib/layout.js)

// Collision-free ids (Date.now() repeats within a millisecond, e.g. a double click).
function makeId(prefix) {
  const unique = typeof crypto !== 'undefined' && crypto.randomUUID
    ? crypto.randomUUID()
    : `${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
  return `${prefix}_${unique}`;
}

export default function App() {
  const [user, setUser] = useState(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [signingIn, setSigningIn] = useState(false);
  const [signInError, setSignInError] = useState('');
  // Decided once: does this browser probably have a saved session? (see lib/signIn.js)
  const [returningVisitor] = useState(() => likelySignedIn());
  const [sidebarOpen, setSidebarOpen] = useState(() => typeof window === 'undefined' || window.innerWidth >= SIDEBAR_INLINE_MIN);
  const [viewportW, setViewportW] = useState(() => (typeof window === 'undefined' ? 1440 : window.innerWidth));
  const [profileOpen, setProfileOpen] = useState(false);          // the small account menu
  const [view, setView] = useState('chat');                       // chat | profile | console | notifications
  const [notifications, setNotifications] = useState({ items: [], unread: 0 });
  const [desktop, setDesktop] = useState(() => desktopPermission());
  const knownNotificationsRef = useRef(null);                     // ids already seen by this page, so a pop-up shows once
  const openNotificationRef = useRef(() => {});
  const [openHealth, setOpenHealth] = useState(0);
  const [profileTab, setProfileTab] = useState('account');
  const [consoleTab, setConsoleTab] = useState('ingestion');
  const [theme, setTheme] = useState(() => loadTheme());
  const [jobRole, setJobRole] = useState('');
  const [driveStatus, setDriveStatus] = useState({ connected: false, google_account_email: null });

  const [sessions, setSessions] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState(null);
  const [input, setInput] = useState('');
  // Files attached to the message being written: { id, name, status: 'reading'|'ready'|'error', text, ... }
  const [attachments, setAttachments] = useState([]);
  const attachmentsRef = useRef([]);
  const [isAdmin, setIsAdmin] = useState(false);       // set from the server (/api/me), never from the browser
  const [openBugs, setOpenBugs] = useState(0);
  const [openRequests, setOpenRequests] = useState(0);   // use cases people are waiting for (administrator only)
  const lastRequestsRef = useRef(null);                  // the count at the last check, to tell what is new
  const [ingestion, setIngestion] = useState({ running: false, unseen: 0, candidate_ready: false, latest: null });  // knowledge ingestion (administrator only)
  const lastIngestionRef = useRef(null);                 // the summary at the last check, to tell when a run has finished
  const [submitting, setSubmitting] = useState(false);
  const threadRef = useRef(null);
  const threadInnerRef = useRef(null);
  const stickToBottomRef = useRef(true);   // follow new content only while the user is at the bottom
  const submitLockRef = useRef(false);     // synchronous guard: state updates lag behind rapid clicks
  const abortRef = useRef(null);           // AbortController of the in-flight generation
  const streamingSessionRef = useRef(null); // session the in-flight generation belongs to
  const sessionsRef = useRef([]);          // latest sessions, for callbacks that must not go stale
  const { toast, showToast } = useToast();

  // ── Auth ────────────────────────────────────────────────────────────────────
  useEffect(() => {
    const unsubscribe = FirebaseAuth.onAuthStateChanged((currentUser) => {
      setUser(currentUser);
      rememberSession(Boolean(currentUser));     // so the next visit knows whether to expect the app
      setAuthLoading(false);
    });
    return unsubscribe;
  }, []);

  const handleGoogleLogin = async () => {
    if (signingIn) return;                       // a second click while the Google window is open
    setSigningIn(true);
    setSignInError('');
    try {
      await FirebaseAuth.signInWithGoogle();
      showToast('Signed in successfully');
    } catch (err) {
      console.error('Google sign-in error:', err);
      setSignInError(signInMessage(err, FirebaseAuth.allowedDomains()));   // '' when the person just closed the window
    } finally {
      setSigningIn(false);
    }
  };

  const handleLogout = async () => {
    try {
      if (abortRef.current) abortRef.current.abort();   // a stream must not keep writing after sign-out
      await FirebaseAuth.signOut();
      // Clear all session state so the next user starts fresh
      setSessions([]);
      setActiveSessionId(null);
      setDriveStatus({ connected: false, google_account_email: null });
      showToast('Signed out');
    } catch (err) {
      console.error('Sign-out error:', err);
    }
  };

  // ── Zoom and window size: when a side panel would start to float over the page it is closed, and opened again when it fits ──
  useEffect(() => {
    let last = window.innerWidth;
    const onResize = () => {
      const width = window.innerWidth;
      const change = panelChange(last, width);
      if (change.sidebar !== null) setSidebarOpen(change.sidebar);
      setViewportW(width);
      last = width;
    };
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);

  // ── Role: the server says whether this sign-in is the administrator ──────────
  useEffect(() => {
    if (!user) {
      setIsAdmin(false);
      setOpenBugs(0);
      setOpenRequests(0);
      setView('chat');
      return undefined;
    }
    let alive = true;
    fetchMe()
      .then((me) => { if (alive) setIsAdmin(Boolean(me?.is_admin)); })
      .catch(async (err) => {
        if (!alive) return;
        setIsAdmin(false);                                    // not being able to tell means: a normal user
        if (err?.status === 403) {                            // refused: this account may not use the app (for example, deleted)
          await FirebaseAuth.signOut();
          setSignInError(err.message);
        }
      });
    return () => { alive = false; };
  }, [user]);

  // ── Everyone is told when use cases are added to the library ─────────────────
  // On sign-in, and again when the window is focused: use cases added since this person last looked are announced once in a toast
  // (their names and industries); the last 15 days stay listed under "New in the library" in the Context panel.
  // What became of the use cases this person asked for. A handled one is announced once in a toast and marked "New" in the profile
  // until they have opened it; the list itself stays under "Your requests".
  const [myRequests, setMyRequests] = useState([]);
  const [seenHandled, setSeenHandled] = useState(() => loadSeen());
  useEffect(() => {
    if (!user) { setMyRequests([]); return undefined; }
    let alive = true;
    let toasted = false;
    const check = async () => {
      try {
        const { requests } = await fetchMyRequests();
        if (!alive) return;
        setMyRequests(requests || []);
        const line = toasted ? '' : handledToast(unseenHandled(requests, loadSeen()));
        if (line) { toasted = true; showToast(line, 10000); }
      } catch { /* a missed check is fine: the next focus catches up */ }
    };
    check();
    window.addEventListener('focus', check);
    return () => { alive = false; window.removeEventListener('focus', check); };
  }, [user, showToast]);
  useEffect(() => {                                    // looking at "My requests" shows the New tags once, then clears them
    if (view !== 'profile' || profileTab !== 'requests' || !myRequests.length) return;
    const ids = handledIds(myRequests);
    const timer = setTimeout(() => { saveSeen([...loadSeen(), ...ids]); setSeenHandled(loadSeen()); }, 2500);
    return () => clearTimeout(timer);
  }, [view, profileTab, myRequests]);
  const unseenRequests = unseenHandled(myRequests, seenHandled).length;

  // The theme: applied now and, on "System", whenever the device changes its own.
  useEffect(() => {
    applyTheme(theme);
    if (theme !== 'system' || !window.matchMedia) return undefined;
    const dark = window.matchMedia('(prefers-color-scheme: dark)');
    const follow = () => applyTheme('system');
    dark.addEventListener?.('change', follow);
    return () => dark.removeEventListener?.('change', follow);
  }, [theme]);

  useEffect(() => {
    if (!user) { setJobRole(''); return undefined; }
    let alive = true;
    fetchProfile().then((p) => { if (alive) setJobRole(p?.job_role || ''); }).catch(() => {});
    return () => { alive = false; };
  }, [user]);

  const handleSaveRole = async (value) => {
    const saved = await saveProfile(value);
    setJobRole(saved?.job_role ?? value);
  };

  // A typed request goes the same way as "send this to the team": the details are kept for a while so the team can read them.
  const handleSubmitRequest = async (subject, details) => {
    await submitMaterial([{ name: 'Use case request', text: details || subject }], subject);
    const { requests } = await fetchMyRequests();
    setMyRequests(requests || []);
  };

  const [notices, setNotices] = useState(null);
  useEffect(() => {
    if (!user) { setNotices(null); return undefined; }
    let alive = true;
    const check = async () => {
      try {
        const found = await fetchNotices();
        if (!alive) return;
        setNotices(found);
        const line = noticeToast(found.new);
        if (line) {
          showToast(line, 10000);
          markNoticesSeen().catch(() => {});
        }
      } catch {
        /* a missed check is fine: the next one will catch up */
      }
    };
    check();
    window.addEventListener('focus', check);
    return () => { alive = false; window.removeEventListener('focus', check); };
  }, [user, showToast]);

  // ── Notifications: on sign-in, every half minute and on focus. New ones also pop up on the desktop when allowed. ──
  const refreshNotifications = useCallback(async () => {
    try {
      const next = await fetchNotifications(view === 'notifications');
      const items = next.items || [];
      showDesktop(newArrivals(items, knownNotificationsRef.current), { onClick: (n) => openNotificationRef.current(n) });
      knownNotificationsRef.current = new Set([...(knownNotificationsRef.current || []), ...idsOf(items)]);
      setNotifications({ items, unread: next.unread || 0 });
    } catch {
      /* a missed check is fine: the next one will catch up */
    }
  }, [view]);
  useEffect(() => {
    if (!user) { setNotifications({ items: [], unread: 0 }); knownNotificationsRef.current = null; return undefined; }
    refreshNotifications();
    const timer = setInterval(refreshNotifications, NOTIFICATION_POLL_MS);
    window.addEventListener('focus', refreshNotifications);
    return () => { clearInterval(timer); window.removeEventListener('focus', refreshNotifications); };
  }, [user, refreshNotifications]);

  const changeNotifications = useCallback(async (change) => {
    try {
      await change();
      await refreshNotifications();
    } catch (err) {
      showToast(err.message);
    }
  }, [refreshNotifications, showToast]);

  // ── The administrator is told when someone is waiting ────────────────────────
  // On opening the app, and then every minute and whenever the window is focused again: how many bug reports and
  // use case requests are waiting. A toast says so on the first look and whenever a new request has arrived.
  useEffect(() => {
    if (!isAdmin) return undefined;
    let alive = true;
    const poll = async () => {
      try {
        const summary = await fetchAdminSummary();
        if (!alive) return;
        setOpenBugs(summary.open_bugs || 0);
        setOpenRequests(summary.open_requests || 0);
        setOpenHealth(summary.open_health || 0);
        const news = waitingToast(summary.open_requests || 0, lastRequestsRef.current);
        lastRequestsRef.current = summary.open_requests || 0;
        if (news) showToast(news, 7000);
      } catch {
        /* a missed check is fine: the next one will catch up */
      }
    };
    lastRequestsRef.current = null;               // the first look announces what is already waiting
    poll();
    const timer = setInterval(poll, 60000);
    window.addEventListener('focus', poll);
    return () => { alive = false; clearInterval(timer); window.removeEventListener('focus', poll); };
  }, [isAdmin, showToast]);

  // ── The administrator is told when an ingestion has finished ─────────────────
  // Checked every 20 seconds while a run is going (a minute otherwise) and whenever the window is focused again. When a run has
  // finished since the last look, a toast says what it did; the badge stays until the administrator has opened the panel.
  const refreshIngestion = useCallback(async () => {
    try {
      const summary = await fetchIngestionSummary();
      const news = finishedToast(summary, lastIngestionRef.current);
      lastIngestionRef.current = summary;
      setIngestion(summary);
      if (news) showToast(news, 10000);
    } catch {
      /* a missed check is fine: the next one will catch up */
    }
  }, [showToast]);

  const ingestionRunning = Boolean(ingestion.running);
  useEffect(() => {
    if (!isAdmin) return undefined;
    lastIngestionRef.current = null;              // the first look announces a finished run the administrator has not seen
    refreshIngestion();
    const timer = setInterval(refreshIngestion, ingestionRunning ? 20000 : 60000);
    window.addEventListener('focus', refreshIngestion);
    return () => { clearInterval(timer); window.removeEventListener('focus', refreshIngestion); };
  }, [isAdmin, ingestionRunning, refreshIngestion]);

  // ── Google Drive Connection Management ─────────────────────────────────────
  useEffect(() => {
    if (!user) {
      setDriveStatus({ connected: false, google_account_email: null });
      return;
    }
    fetchDriveStatus()
      .then((status) => {
        if (status) setDriveStatus(status);
      })
      .catch((err) => console.warn('Could not fetch Drive status:', err));
  }, [user]);

  const handleConnectDrive = useCallback(async () => {
    try {
      showToast('Connecting to Google Drive...');
      const res = await connectGoogleDrive(user?.email);
      setDriveStatus({
        connected: true,
        google_account_email: res.email || user?.email,
      });
      showToast('Google Drive connected successfully');
    } catch (err) {
      console.error('Drive connection error:', err);
      showToast('Drive connection failed: ' + err.message);
    }
  }, [user, showToast]);

  const handleDisconnectDrive = async () => {
    try {
      await disconnectDrive();
      setDriveStatus({ connected: false, google_account_email: null });
      showToast('Google Drive disconnected');
    } catch (err) {
      console.error('Drive disconnect error:', err);
      showToast('Drive disconnect failed: ' + err.message);
    }
  };

  const handleRetryDriveUpload = useCallback(async (deliverableType, filename) => {
    try {
      showToast('Saving deliverable to Google Drive...');
      const result = await uploadDeliverableToDrive({ deliverableType, filename });
      if (result.connected && result.web_view_link) {
        showToast('Saved to Google Drive!');
      }
      return result;
    } catch (err) {
      showToast('Failed to save to Drive: ' + err.message);
      throw err;
    }
  }, [showToast]);

  // ── Sessions ─────────────────────────────────────────────────────────────────
  // NOTE: depends on `user` — only runs once the Firebase user is fully resolved.
  // This ensures auth.currentUser is set when authHeader() is called, so the
  // Bearer token is included and the backend correctly returns per-user history.
  useEffect(() => {
    if (!user) return;          // wait until authenticated
    const load = async () => {
      const newId = makeId('s');
      const freshSession = { id: newId, title: 'New Conversation', turns: [] };
      try {
        const dbSessions = await fetchSessions();
        if (dbSessions?.length > 0) {
          const formatted = dbSessions.map((s) => ({
            id: s.session_id, title: s.title, turns: [], turnCount: s.turn_count, updatedAt: s.updated_at,
          }));
          setSessions([freshSession, ...formatted]);
          setActiveSessionId(newId);
          return;
        }
      } catch (err) {
        console.warn('Could not fetch sessions from DB:', err);
      }
      // Fallback — start with a blank session
      setSessions([freshSession]);
      setActiveSessionId(newId);
    };
    load();
  }, [user]);   // re-run if user changes (login / logout)

  // Keep a ref to the latest sessions for callbacks that must not capture stale state.
  useEffect(() => {
    sessionsRef.current = sessions;
  }, [sessions]);

  // Load the turns of a saved conversation. Only sessions that exist on the server (turnCount > 0)
  // are fetched — a brand-new local session has nothing to load. The result is merged only if the
  // session is still empty, so a message sent while loading is never overwritten.
  const loadHistory = useCallback((sessionId) => {
    setSessions((prev) => prev.map((s) => (s.id === sessionId ? { ...s, historyState: 'loading' } : s)));
    fetchSessionHistory(sessionId)
      .then((data) => {
        setSessions((prev) =>
          prev.map((s) => {
            if (s.id !== sessionId) return s;
            const untouched = !s.turns || s.turns.length === 0;
            return { ...s, historyState: 'loaded', turns: untouched ? (data?.turns || []) : s.turns };
          })
        );
      })
      .catch((err) => {
        console.warn('Failed to load session turns:', err);
        setSessions((prev) => prev.map((s) => (s.id === sessionId ? { ...s, historyState: 'error' } : s)));
      });
  }, []);

  useEffect(() => {
    if (!activeSessionId) return;
    const current = sessionsRef.current.find((s) => s.id === activeSessionId);
    const isEmpty = !current?.turns || current.turns.length === 0;
    if (current && isEmpty && current.turnCount > 0 && !current.historyState) {
      loadHistory(activeSessionId);
    }
  }, [activeSessionId, sessions.length, loadHistory]);

  // Leaving the page cancels whatever is still generating.
  useEffect(() => () => {
    if (abortRef.current) abortRef.current.abort();
  }, []);

  const activeSession = sessions.find((s) => s.id === activeSessionId) || { id: '', title: 'New Conversation', turns: [] };
  const turns = activeSession.turns || [];
  const liveTurn = turns.find((t) => t.loading);          // the answer being prepared, if any (the robot beside the chat bar follows its stage)

  // ── Scroll-follow ────────────────────────────────────────────────────────────
  // Follow growing content (new turns, streamed text, reveal ticks) only while the user is
  // within a short distance of the bottom. Scrolling up to read earlier text detaches us;
  // scrolling back down (or sending a message) re-attaches.
  const NEAR_BOTTOM_PX = 80;
  const scrollToBottom = useCallback(() => {
    const el = threadRef.current;
    if (el && !el.querySelector('.empty-state')) el.scrollTop = el.scrollHeight;     // the welcome screen starts at its top
  }, []);

  const handleThreadScroll = useCallback(() => {
    const el = threadRef.current;
    if (!el) return;
    stickToBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < NEAR_BOTTOM_PX;
  }, []);

  // Content height changes without any React state change in this component (word reveal
  // happens inside Turn), so observe the DOM instead of depending on `turns`.
  useEffect(() => {
    const inner = threadInnerRef.current;
    if (!inner || typeof ResizeObserver === 'undefined') return undefined;
    const ro = new ResizeObserver(() => {
      if (stickToBottomRef.current) scrollToBottom();
    });
    ro.observe(inner);
    return () => ro.disconnect();
  }, [user, scrollToBottom]);

  // Opening another conversation starts at the bottom.
  useEffect(() => {
    stickToBottomRef.current = true;
    scrollToBottom();
  }, [activeSessionId, scrollToBottom]);

  useEffect(() => {
    if (stickToBottomRef.current) scrollToBottom();
  }, [turns, scrollToBottom]);

  // ── Session Actions ──────────────────────────────────────────────────────────
  const handleNewChat = () => {
    const id = makeId('s');
    setSessions((prev) => [{ id, title: 'New Conversation', turns: [] }, ...prev]);
    setActiveSessionId(id);
  };

  const handleDeleteSession = async (e, sessionId) => {
    e.stopPropagation();
    // Deleting the conversation that is being generated stops that generation first.
    if (streamingSessionRef.current === sessionId && abortRef.current) abortRef.current.abort();
    try { await deleteSession(sessionId); } catch (err) { console.warn('Delete failed:', err); }
    // Compute the follow-up state here, not inside a state updater (updaters must stay pure).
    const remaining = sessionsRef.current.filter((s) => s.id !== sessionId);
    if (remaining.length === 0) {
      const id = makeId('s');
      setSessions([{ id, title: 'New Conversation', turns: [] }]);
      setActiveSessionId(id);
    } else {
      setSessions(remaining);
      if (activeSessionId === sessionId) setActiveSessionId(remaining[0].id);
    }
    showToast('Conversation deleted');
  };

  const handleRenameSession = async (sessionId, newTitle) => {
    setSessions((prev) => prev.map((s) => s.id === sessionId ? { ...s, title: newTitle } : s));
    showToast('Conversation renamed');
    try { await renameSession(sessionId, newTitle); } catch (err) { console.warn('Rename failed:', err); }
  };

  // ── Turn state helpers ───────────────────────────────────────────────────────
  // Every update addresses a turn by (sessionId, turnId), so a stream can only ever write to the
  // turn that started it — never to the previous response or to another conversation.
  const updateTurn = useCallback((sessionId, turnId, updater) => {
    setSessions((prev) =>
      prev.map((s) => {
        if (s.id !== sessionId) return s;
        return { ...s, turns: (s.turns || []).map((t) => (t.id === turnId ? updater(t) : t)) };
      })
    );
  }, []);

  // A finished reveal must not replay when the conversation is re-opened or re-rendered.
  const handleAnimationDone = useCallback((sessionId, turnId) => {
    updateTurn(sessionId, turnId, (t) => (t.animate ? { ...t, animate: false } : t));
  }, [updateTurn]);

  // Pitch version history is kept on the turn (session memory only; never sent to the server).
  const handlePitchHistory = useCallback((sessionId, turnId, pitchHistory) => {
    updateTurn(sessionId, turnId, (t) => ({ ...t, pitchHistory }));
  }, [updateTurn]);

  const handleSelectPrompt = useCallback((text) => {
    setInput(text);
    requestAnimationFrame(() => document.getElementById('pitch-input')?.focus());     // ready to edit or send
  }, []);

  const handleStop = useCallback(() => {
    if (abortRef.current) abortRef.current.abort();
  }, []);

  // ── Attachments ──────────────────────────────────────────────────────────────
  useEffect(() => { attachmentsRef.current = attachments; }, [attachments]);

  const handleAttachFiles = useCallback((files) => {
    const accepted = [];
    files.forEach((file) => {
      const problem = fileProblem(file, attachmentsRef.current.length, accepted.length);
      if (problem) { showToast(problem, 5000); return; }
      accepted.push({ file, entry: { id: makeId('a'), name: file.name, status: 'reading' } });
    });
    if (!accepted.length) return;
    setAttachments((prev) => [...prev, ...accepted.map((a) => a.entry)]);
    accepted.forEach(async ({ file, entry }) => {
      const finish = (patch) => setAttachments((prev) => prev.map((a) => (a.id === entry.id ? { ...a, ...patch } : a)));
      try {
        const read = await extractAttachment(file);
        finish({ status: 'ready', text: read.text, kind: read.kind, truncated: read.truncated });
      } catch (err) {
        finish({ status: 'error', error: err.message || 'Could not read this file.' });
        showToast(err.message || `${file.name} could not be read.`, 5000);
      }
    });
  }, [showToast]);

  const handleRemoveAttachment = useCallback((id) => {
    setAttachments((prev) => prev.filter((a) => a.id !== id));
  }, []);

  // ── Chat Submission (streaming) ──────────────────────────────────────────────
  const runQuery = async (query, sentAttachments = []) => {
    // submitLockRef closes the window between a click and the `submitting` state update, so
    // double-clicks / double-Enter cannot start two requests.
    if (!query || submitLockRef.current) return;
    submitLockRef.current = true;
    const turnId = makeId('t');
    const currentSessionId = activeSessionId || makeId('s');
    setSubmitting(true);
    stickToBottomRef.current = true; // sending a message re-attaches scroll-follow
    streamingSessionRef.current = currentSessionId;

    // Optimistically add the loading turn
    setSessions((prev) =>
      prev.map((s) => {
        if (s.id !== currentSessionId) return s;
        const updatedTitle = (!s.turns || s.turns.length === 0)
          ? shortTitle(query)
          : s.title;
        return {
          ...s, title: updatedTitle,
          turns: [...(s.turns || []), {
            id: turnId, user_query: query, response: null, loading: true,
            attachments: sentAttachments,
            stream: { text: '', stage: 'starting', label: 'Starting' },
          }],
        };
      })
    );

    // Build conversation history from prior turns
    const priorTurns = (activeSession?.turns || []).filter((t) => !t.loading && t.response);
    const history = priorTurns.flatMap((t) => [
      { role: 'user', content: t.user_query },
      {
        role: 'assistant',
        content: t.response.chat_response
          ? t.response.chat_response
          : (t.response.one_slide_summary?.title
            ? `Pitch: ${t.response.one_slide_summary.title}. ${t.response.one_slide_summary.body}`
            : 'Pitch generated'),
      },
    ]);

    const controller = new AbortController();
    abortRef.current = controller;

    // Model fragments are coalesced to one React update per animation frame.
    let streamedText = '';
    let pending = '';
    let frame = 0;
    const flushPending = () => {
      if (frame) { cancelAnimationFrame(frame); frame = 0; }
      if (!pending) return;
      const chunk = pending;
      pending = '';
      updateTurn(currentSessionId, turnId, (t) => (
        t.loading ? { ...t, stream: { ...t.stream, text: (t.stream?.text || '') + chunk } } : t
      ));
    };

    try {
      const data = await generatePitchStream({
        query,
        sessionId: currentSessionId,
        history,
        attachments: sentAttachments,
        signal: controller.signal,
        onEvent: ({ event, data: evt }) => {
          if (event === 'status') {
            updateTurn(currentSessionId, turnId, (t) => (
              t.loading ? { ...t, stream: { ...t.stream, stage: evt.stage, label: evt.label } } : t
            ));
          } else if (event === 'delta' && evt?.text) {
            streamedText += evt.text;
            pending += evt.text;
            if (!frame) frame = requestAnimationFrame(flushPending);
          }
        },
      });
      flushPending();

      const returnedId = data.session_id || currentSessionId;
      const completedTurn = {
        id: turnId,
        user_query: query,
        attachments: sentAttachments,
        loading: false,
        stream: null,
        animate: true,            // reveal once; cleared by handleAnimationDone
        response: data.response,
        related_files: data.related_files || [],
        include_email: data.include_email || false,
        include_deck: data.include_deck || false,
        source_quality_note: data.source_quality_note || 'case_study',
        company_context: data.company_context || null,
        pptx_filename: data.pptx_filename,
        eml_filename: data.eml_filename,
        deliverable_type: data.deliverable_type || data.response?.deliverable_type || 'NONE',
        deliverable: data.deliverable || data.response?.deliverable || null,
        deliverables: data.deliverables || data.response?.deliverables || null,
        source_documents: data.source_documents || data.response?.source_documents || [],
        context: data.context || data.response?.context || null,
        validation: data.validation || data.response?.validation || null,
        drive: data.drive || data.response?.drive || null,
      };

      setSessions((prev) =>
        prev.map((s) => {
          if (s.id !== currentSessionId && s.id !== returnedId) return s;
          return {
            ...s, id: returnedId,
            turns: (s.turns || []).map((t) => t.id === turnId ? completedTurn : t),
          };
        })
      );
      // The server names a new conversation with the model a moment after the first answer is saved.
      // Pick that name up quietly (the trimmed question shows until then).
      if (priorTurns.length === 0) {
        [4000, 12000].forEach((ms) => setTimeout(async () => {
          try {
            const fresh = await fetchSessions();
            const titles = new Map((fresh || []).map((r) => [r.session_id, r.title]));
            setSessions((prev) => prev.map((s) => (titles.has(s.id) && titles.get(s.id) && titles.get(s.id) !== s.title
              ? { ...s, title: titles.get(s.id) } : s)));
          } catch { /* the trimmed name stays */ }
        }, ms));
      }
      // If the server answered under a different session id, follow it — otherwise the active
      // session would no longer exist and the conversation (and any pitch edits) would vanish.
      if (returnedId !== currentSessionId) {
        setActiveSessionId((cur) => (cur === currentSessionId ? returnedId : cur));
      }
    } catch (err) {
      flushPending();
      const cancelled = err?.name === 'AbortError' || err instanceof StreamCancelledError;
      const failure = classifyFailure(err);
      if (cancelled || streamedText) {
        // Keep what arrived, but never present it as a finished answer.
        updateTurn(currentSessionId, turnId, (t) => ({
          ...t,
          loading: false,
          stream: null,
          animate: false,
          response: null,
          interrupted: cancelled ? 'cancelled' : 'error',
          errorMessage: cancelled ? '' : failure.message,
          partialText: streamedText,
        }));
      } else if (failure.kind === 'server') {
        // The server answered with an error (validation, auth, rate limit, …): say what it said.
        updateTurn(currentSessionId, turnId, (t) => ({
          ...t,
          loading: false,
          stream: null,
          animate: false,
          response: null,
          interrupted: 'error',
          errorMessage: failure.message,
          errorIssues: failure.issues,
          partialText: '',
        }));
      } else {
        console.warn('Backend unreachable — showing offline notice.', err);
        const fallbackTurn = {
          id: turnId,
          user_query: query,
          loading: false,
          stream: null,
          response: OFFLINE_RESPONSE,
          related_files: EMPTY_FILES,
          include_email: false,
          include_deck: false,
          source_quality_note: 'offline',
          company_context: null,
          pptx_filename: null,
          eml_filename: null,
          drive: null,
          offline: true,
        };
        updateTurn(currentSessionId, turnId, () => fallbackTurn);
      }
    } finally {
      if (frame) cancelAnimationFrame(frame);
      abortRef.current = null;
      streamingSessionRef.current = null;
      submitLockRef.current = false;
      setSubmitting(false);
    }
  };

  const handleSubmit = () => {
    const ready = toRequestAttachments(attachments);
    if (submitting || attachments.some((a) => a.status === 'reading')) return;
    if (!input.trim() && !ready.length) return;
    // Files alone are a complete request: build a use case from them.
    const query = input.trim() || DEFAULT_ATTACHMENT_QUERY;
    setInput('');
    setAttachments([]);
    runQuery(query, ready);
  };

  // Retry a failed / stopped / offline turn: drop it and ask the same question again.
  const runQueryRef = useRef(runQuery);
  useEffect(() => {
    runQueryRef.current = runQuery;
  });
  const handleRetryTurn = useCallback((sessionId, turnId) => {
    if (submitLockRef.current) return;
    const session = sessionsRef.current.find((s) => s.id === sessionId);
    const failed = session?.turns?.find((t) => t.id === turnId);
    if (!failed?.user_query) return;
    setSessions((prev) =>
      prev.map((s) => (s.id === sessionId
        ? { ...s, turns: (s.turns || []).filter((t) => t.id !== turnId) }
        : s))
    );
    runQueryRef.current(failed.user_query, failed.attachments || []);
  }, []);
  // ── Render ───────────────────────────────────────────────────────────────────
  // A returning visitor is probably about to land in the app, so a spinner is calmer than flashing the
  // sign-in page. A new visitor gets the sign-in page immediately instead of waiting for the check.
  if (authLoading && returningVisitor) {
    return <BrandLoader />;
  }

  // ── Pages in the main area: the profile (everyone) and the admin console (administrators; the server refuses everyone else) ──
  const showChat = () => { setView('chat'); setProfileOpen(false); };
  const openProfile = (tab) => { setProfileTab(tab); setView('profile'); setProfileOpen(false); };
  const openConsole = (tab) => { setConsoleTab(tab || (openRequests ? 'requests' : 'ingestion')); setView('console'); setProfileOpen(false); };
  const inConsole = isAdmin && view === 'console';
  const page = view === 'profile' ? PROFILE_PAGE : view === 'notifications' ? NOTIFICATIONS_PAGE : inConsole ? ADMIN_PAGES[consoleTab] : null;
  // A notification opens the screen it is about (and counts as read).
  const openNotification = (note) => {
    const target = linkTarget(note.link);
    if (!note.read && note.id !== 'many') changeNotifications(() => markNotificationsRead(note.id));
    if (!target) { setView('notifications'); return; }
    if (target.view === 'profile') openProfile(target.tab);
    else if (isAdmin) openConsole(target.tab);
  };
  openNotificationRef.current = openNotification;
  const bell = (
    <NotificationBell
      items={notifications.items}
      unread={notifications.unread}
      permission={desktop}
      onEnableDesktop={async () => setDesktop(await askDesktopPermission())}
      onOpen={openNotification}
      onRead={(id) => changeNotifications(() => markNotificationsRead(id))}
      onReadAll={() => changeNotifications(() => markNotificationsRead())}
      onClear={(id) => changeNotifications(() => clearNotifications(id))}
      onClearAll={() => changeNotifications(() => clearNotifications())}
      onOpenAll={() => { setView('notifications'); setProfileOpen(false); }}
    />
  );
  const adminPages = inConsole ? (
    <>
      <ConsoleTabs tab={consoleTab} onTab={setConsoleTab} openRequests={openRequests} openBugs={openBugs} ingestion={ingestion} openHealth={openHealth} />
    </>
  ) : null;
  // The admin pages stay mounted for an administrator, so an upload keeps going while another page is open.
  const adminPanels = isAdmin ? (
    <>
      <AdminIngestionPanel open={inConsole && consoleTab === 'ingestion'} onClose={showChat} onChanged={refreshIngestion} showToast={showToast} />
      <AdminBugsPanel open={inConsole && consoleTab === 'bugs'} onClose={showChat} onCountsChange={(counts) => setOpenBugs(counts?.open || 0)} showToast={showToast} />
      <AdminRequestsPanel
        open={inConsole && consoleTab === 'requests'}
        onClose={showChat}
        onCountsChange={(counts) => { setOpenRequests(counts?.open || 0); lastRequestsRef.current = counts?.open || 0; }}
        showToast={showToast}
      />
      <AdminUsersPanel open={inConsole && consoleTab === 'users'} showToast={showToast} />
      <AdminHealthPanel open={inConsole && consoleTab === 'health'} showToast={showToast} onCountsChange={setOpenHealth} />
    </>
  ) : null;
  if (!user) {
    return <AuthGate onLogin={handleGoogleLogin} signingIn={signingIn} error={signInError} />;
  }

  const waitingForYou = (isAdmin ? openBugs + openRequests + (ingestion.unseen || 0) + openHealth : 0) + unseenRequests;

  return (
    <div className="app-layout">
      <Sidebar
        isOpen={sidebarOpen}
        sessions={sessions}
        activeSessionId={activeSessionId}
        onNewChat={() => { showChat(); handleNewChat(); }}
        onSelectSession={(id) => { showChat(); setActiveSessionId(id); if (isOverlay('sidebar', viewportW)) setSidebarOpen(false); }}
        onDeleteSession={handleDeleteSession}
        onRenameSession={handleRenameSession}
        onToggle={() => setSidebarOpen((o) => !o)}
        bugContext={buildBugContext({
          sessionId: activeSessionId,
          turn: latestAnsweredTurn(turns),
          userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : '',
          page: typeof window !== 'undefined' ? window.location.href : '',
        })}
        showToast={showToast}
        user={user}
        driveConnected={Boolean(driveStatus?.connected)}
        profileOpen={profileOpen}
        onOpenProfile={() => setProfileOpen((o) => !o)}
        profileAlertCount={waitingForYou}
        menu={profileOpen ? (
          <UserMenu
            user={user}
            isAdmin={isAdmin}
            theme={theme}
            onTheme={setTheme}
            onClose={() => setProfileOpen(false)}
            onOpenProfile={() => openProfile('account')}
            onOpenRequests={() => openProfile('requests')}
            onOpenConsole={() => openConsole()}
            onLogout={() => { showChat(); handleLogout(); }}
            newAnswers={unseenRequests}
            adminWaiting={isAdmin ? openBugs + openRequests + (ingestion.unseen || 0) + openHealth : 0}
          />
        ) : null}
      />

      <main className="main-content">
        <TopBar
          activeSession={activeSession}
          onToggleSidebar={() => setSidebarOpen((o) => !o)}
          onRenameSession={handleRenameSession}
          alert={waitingForYou > 0}
          page={page}
          onBack={showChat}
          actions={bell}
        />

        {adminPages}
        {adminPanels}

        <ProfilePage
          open={view === 'profile'}
          tab={profileTab}
          onTab={setProfileTab}
          user={user}
          isAdmin={isAdmin}
          role={jobRole}
          onSaveRole={handleSaveRole}
          theme={theme}
          onTheme={setTheme}
          driveStatus={driveStatus}
          onConnectDrive={handleConnectDrive}
          onDisconnectDrive={handleDisconnectDrive}
          onLogout={() => { showChat(); handleLogout(); }}
          conversationCount={sessions.filter((s) => (s.turns?.length || 0) > 0 || (s.turnCount || 0) > 0).length}
          myRequests={myRequests}
          seenRequests={seenHandled}
          notices={notices}
          onSubmitRequest={handleSubmitRequest}
        />

        <NotificationsPage
          open={view === 'notifications'}
          items={notifications.items}
          unread={notifications.unread}
          onOpen={openNotification}
          onRead={(id) => changeNotifications(() => markNotificationsRead(id))}
          onReadAll={() => changeNotifications(() => markNotificationsRead())}
          onDelete={(id) => changeNotifications(() => deleteNotifications(id))}
          onDeleteAll={() => changeNotifications(() => deleteNotifications())}
        />

        {view === 'chat' && (<>

        <div className="thread" ref={threadRef} onScroll={handleThreadScroll} role="main" aria-label="Conversation thread">
          <div className="thread-inner" ref={threadInnerRef}>
            {turns.length === 0 && activeSession.historyState === 'loading' ? (
              <div className="history-status" role="status">Loading conversation…</div>
            ) : turns.length === 0 && activeSession.historyState === 'error' ? (
              <div className="history-status history-status--error" role="alert">
                <span>Could not load this conversation.</span>
                <button className="pitch-link-btn" onClick={() => loadHistory(activeSession.id)}>Retry</button>
              </div>
            ) : turns.length === 0 ? (
              <EmptyState onSelectPrompt={handleSelectPrompt} />
            ) : (
              turns.map((turn, turnIdx) => (
                <Turn
                  key={turn.id}
                  turn={turn}
                  user={user}
                  turnNumber={turnIdx + 1}
                  sessionId={activeSessionId}
                  onSelectPrompt={handleSelectPrompt}
                  onConnectDrive={handleConnectDrive}
                  onRetryUpload={handleRetryDriveUpload}
                  onAnimationDone={handleAnimationDone}
                  onPitchHistory={handlePitchHistory}
                  onRetryTurn={handleRetryTurn}
                  isLatest={turn.id === turns[turns.length - 1]?.id}
                  showToast={showToast}
                />
              ))
            )}
          </div>
        </div>

        <Composer
          value={input}
          onChange={setInput}
          onSubmit={handleSubmit}
          disabled={submitting}
          generating={submitting}
          onStop={handleStop}
          attachments={attachments}
          onAttachFiles={handleAttachFiles}
          onRemoveAttachment={handleRemoveAttachment}
          stage={liveTurn?.stream?.stage || ''}
          stageLabel={liveTurn?.stream?.label || ''}
        />
        </>)}
      </main>

      {view === 'chat' && (
        <SuggestionDrawer
          key={activeSessionId}
          questions={questionsOf(latestAnsweredTurn(turns))}
          busy={submitting}
          onSelect={handleSelectPrompt}
        />
      )}

      {sidebarOpen && isOverlay('sidebar', viewportW) && (
        <div className="panel-scrim" aria-hidden="true" onClick={() => setSidebarOpen(false)} />
      )}

      <Toast message={toast} />
    </div>
  );
}
