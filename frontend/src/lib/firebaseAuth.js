/**
 * src/lib/firebaseAuth.js
 * Firebase Authentication as a proper ES module using npm packages.
 * Fetches the (public) Firebase web config from /api/firebase-config.
 *
 * There is deliberately NO built-in project config: a missing backend setting must fail loudly
 * rather than silently pointing a deployment at someone else's Firebase project. For Vite-only
 * local development, set VITE_FIREBASE_CONFIG (a JSON string) in frontend/.env.local.
 */

import { initializeApp, getApps } from 'firebase/app';
import {
  getAuth,
  GoogleAuthProvider,
  signInWithPopup,
  signOut,
  onAuthStateChanged,
} from 'firebase/auth';
import { DomainNotAllowedError, emailAllowed } from './signIn.js';

// Dev-only override, never present in a production build unless explicitly provided.
function devConfig() {
  const raw = import.meta.env?.DEV ? import.meta.env.VITE_FIREBASE_CONFIG : '';
  if (!raw) return null;
  try {
    return JSON.parse(raw);
  } catch {
    console.error('[FirebaseAuth] VITE_FIREBASE_CONFIG is not valid JSON.');
    return null;
  }
}

let configError = '';
let allowedDomains = [];     // email domains the server accepts (empty: any); the server enforces it, this steers

let auth = null;
let googleProvider = null;
let initPromise = null;

async function initFirebaseAuth() {
  if (auth) return { auth, googleProvider };
  if (initPromise) return initPromise;

  initPromise = (async () => {
    let config = null;
    try {
      const res = await fetch('/api/firebase-config');
      if (res.ok) {
        const { allowed_domains: domains, ...remote } = await res.json();
        allowedDomains = Array.isArray(domains) ? domains : [];
        if (remote.apiKey) config = remote;
      } else {
        configError = 'Authentication is not configured on the server.';
      }
    } catch {
      configError = 'Could not reach the server to load the authentication settings.';
    }
    if (!config) config = devConfig();
    if (!config) {
      console.error(`[FirebaseAuth] ${configError || 'No Firebase configuration available.'}`);
      return { auth, googleProvider };
    }
    configError = '';

    try {
      if (!getApps().length) {
        initializeApp(config);
      }
      auth = getAuth();
      googleProvider = new GoogleAuthProvider();
    } catch (err) {
      console.error('[FirebaseAuth] Firebase initialization failed:', err);
    }

    return { auth, googleProvider };
  })();

  return initPromise;
}

// Kick off initialization eagerly
initFirebaseAuth();

export const FirebaseAuth = {
  signInWithGoogle: async () => {
    await initFirebaseAuth();
    if (!auth || !googleProvider) {
      throw new Error(configError || 'Sign-in is unavailable: authentication is not configured.');
    }
    // Always offer the account chooser; when exactly one domain is allowed, steer Google towards it.
    googleProvider.setCustomParameters({
      prompt: 'select_account',
      ...(allowedDomains.length === 1 ? { hd: allowedDomains[0] } : {}),
    });
    const result = await signInWithPopup(auth, googleProvider);
    if (!emailAllowed(result.user?.email, allowedDomains)) {
      await signOut(auth);                       // the server would refuse this account anyway
      throw new DomainNotAllowedError(allowedDomains);
    }
    return result;
  },

  /** The email domains that may sign in (empty: any). Known once the sign-in settings have loaded. */
  allowedDomains: () => allowedDomains,

  signOut: async () => {
    await initFirebaseAuth();
    if (!auth) return;
    return signOut(auth);
  },

  onAuthStateChanged: (callback) => {
    // Return cleanup function
    let unsubscribe = () => {};
    initFirebaseAuth().then(() => {
      if (auth) {
        unsubscribe = onAuthStateChanged(auth, callback);
      } else {
        // If Firebase couldn't load, treat as logged out
        callback(null);
      }
    });
    return () => unsubscribe();
  },

  /**
   * Returns a fresh Firebase ID token for the currently signed-in user.
   * Pass forceRefresh=true to always get a new token (e.g. after token expiry).
   * Returns null if no user is signed in.
   */
  getIdToken: async (forceRefresh = false) => {
    await initFirebaseAuth();
    if (!auth || !auth.currentUser) return null;
    try {
      return await auth.currentUser.getIdToken(forceRefresh);
    } catch (err) {
      console.error('[FirebaseAuth] getIdToken error:', err);
      return null;
    }
  },
};

