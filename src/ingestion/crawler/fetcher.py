"""
src/ingestion/crawler/fetcher.py

Fetches page content for a given URL.

Strategy:
  1. Try a plain httpx GET (fast, no browser overhead).
  2. If the body looks like a JS-only shell (< 500 chars of visible text,
     or contains common SPA markers), fall back to Playwright headless Chromium.
  3. Enforce 1-second minimum gap between requests (rate limiting).
  4. Exponential backoff on 429 / 503 responses (up to 3 retries).
  5. Skip login/CAPTCHA pages (401, 403, CAPTCHA keywords) — log reason.

Returns a FetchResult dataclass.
"""

import time
import re
from dataclasses import dataclass

import httpx

USER_AGENT = "EconzRAGBot/1.0 (+https://econz.com/bot-policy)"
REQUEST_TIMEOUT = 15        # seconds
RATE_LIMIT_DELAY = 1.0      # seconds between requests
MAX_RETRIES = 3
BACKOFF_BASE = 2            # seconds; wait = BACKOFF_BASE^attempt

# Markers that suggest a page is a JS-rendered shell with no real content
JS_SHELL_MARKERS = [
    '<div id="root">',
    '<div id="app">',
    '<div id="__next">',
    "window.__NUXT__",
    "window.__NEXT_DATA__",
]

# Keywords that suggest a login/captcha block
BLOCK_KEYWORDS = ["captcha", "verify you are human", "access denied", "login required"]


@dataclass
class FetchResult:
    url: str
    status_code: int
    html: str
    method: str       # "static" | "playwright" | "skipped"
    skip_reason: str  # "" if not skipped


def _is_js_shell(html: str) -> bool:
    """Heuristic: page is an empty JS shell with no real body content."""
    stripped = re.sub(r"<[^>]+>", "", html).strip()
    if len(stripped) < 500:
        return True
    for marker in JS_SHELL_MARKERS:
        if marker in html:
            return True
    return False


def _is_blocked(html: str, status_code: int) -> str:
    """Returns skip reason string if page is a login/captcha block, else ''."""
    if status_code in (401, 403):
        return f"HTTP {status_code} (login/access denied)"
    lower = html.lower()
    for kw in BLOCK_KEYWORDS:
        if kw in lower:
            return f"CAPTCHA/block detected (keyword: '{kw}')"
    return ""


def _static_fetch(url: str) -> FetchResult:
    """Try a plain httpx fetch with retry + backoff on 429/503."""
    headers = {"User-Agent": USER_AGENT}
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = httpx.get(url, headers=headers, timeout=REQUEST_TIMEOUT,
                             follow_redirects=True)
            if resp.status_code in (429, 503) and attempt < MAX_RETRIES:
                wait = BACKOFF_BASE ** attempt
                print(f"[fetch]    {url} -> {resp.status_code}, retrying in {wait}s (attempt {attempt})")
                time.sleep(wait)
                continue
            return FetchResult(
                url=url,
                status_code=resp.status_code,
                html=resp.text,
                method="static",
                skip_reason="",
            )
        except Exception as e:
            if attempt == MAX_RETRIES:
                return FetchResult(url=url, status_code=0, html="",
                                   method="static", skip_reason=f"Request error: {e}")
            time.sleep(BACKOFF_BASE ** attempt)

    return FetchResult(url=url, status_code=0, html="",
                       method="static", skip_reason="Max retries exceeded")


def _playwright_fetch(url: str) -> FetchResult:
    """Fetch with headless Chromium. Only called if static returned a JS shell."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return FetchResult(url=url, status_code=0, html="",
                           method="playwright",
                           skip_reason="playwright not installed — run: playwright install chromium")

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page(user_agent=USER_AGENT)
            resp = page.goto(url, timeout=REQUEST_TIMEOUT * 1000,
                             wait_until="networkidle")
            status = resp.status if resp else 0
            html = page.content()
            browser.close()
            return FetchResult(url=url, status_code=status, html=html,
                               method="playwright", skip_reason="")
    except Exception as e:
        return FetchResult(url=url, status_code=0, html="",
                           method="playwright", skip_reason=f"Playwright error: {e}")


_last_request_time: dict[str, float] = {}


def fetch_page(url: str, domain: str) -> FetchResult:
    """
    Main entry point. Enforces rate limiting, then fetches.
    Falls back to Playwright if static fetch returns a JS shell.
    """
    # ── Rate limit ────────────────────────────────────────────────
    now = time.time()
    last = _last_request_time.get(domain, 0.0)
    gap = now - last
    if gap < RATE_LIMIT_DELAY:
        time.sleep(RATE_LIMIT_DELAY - gap)
    _last_request_time[domain] = time.time()

    # ── Static fetch ──────────────────────────────────────────────
    result = _static_fetch(url)
    if result.skip_reason:
        print(f"[skip]     {url} -> {result.skip_reason}")
        return result

    # ── Check for login / CAPTCHA block ───────────────────────────
    block_reason = _is_blocked(result.html, result.status_code)
    if block_reason:
        result.skip_reason = block_reason
        print(f"[skip]     {url} -> {block_reason}")
        return result

    # ── Playwright fallback if JS shell ───────────────────────────
    if _is_js_shell(result.html):
        print(f"[fetch]    {url} -> JS shell detected, launching Playwright...")
        time.sleep(RATE_LIMIT_DELAY)   # extra politeness before browser fetch
        result = _playwright_fetch(url)
        if result.skip_reason:
            print(f"[skip]     {url} -> {result.skip_reason}")
            return result

    status_emoji = "OK" if result.status_code == 200 else f"HTTP {result.status_code}"
    method_label = f"({result.method}, {len(result.html):,}B)"
    print(f"[fetch]    GET {url} -> {status_emoji} {method_label}")
    return result
