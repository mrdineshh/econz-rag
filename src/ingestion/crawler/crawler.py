"""
src/ingestion/crawler/crawler.py

Orchestrates the full crawl pipeline for a domain:
  1. Check robots.txt
  2. Fetch homepage
  3. Discover internal links matching target page types
  4. Fetch each target page (respecting robots.txt + rate limits)
  5. Clean HTML -> plain text
  6. Extract structured JSON via Gemini
  7. Store to SQLite

Returns a CrawlSummary with counts and per-page results.
"""

import re
from datetime import datetime, timezone
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse

from src.ingestion.crawler.robots import RobotsChecker
from src.ingestion.crawler.fetcher import fetch_page, FetchResult
from src.ingestion.crawler.cleaner import clean_html
from src.ingestion.crawler.extractor import extract_structured_info
from src.ingestion.crawler.store import (
    get_db_connection,
    ensure_crawled_pages_schema,
    save_page,
    get_cached_page,
)

MAX_PAGES_PER_DOMAIN = 25
MAX_DEPTH = 2

# Target page patterns: (page_type, list of path/link-text fragments to match)
TARGET_PATTERNS: list[tuple[str, list[str]]] = [
    ("about",      ["about", "company", "who-we-are", "our-story"]),
    ("careers",    ["careers", "jobs", "hiring", "join-us", "work-with-us"]),
    ("news",       ["news", "press", "media", "blog", "insights", "updates"]),
    ("case_study", ["case-stud", "customers", "success-stor", "clients", "portfolio"]),
    ("contact",    ["contact", "team", "leadership", "management", "executive"]),
]


@dataclass
class PageResult:
    url: str
    page_type: str
    status: str          # "ok" | "skipped" | "error"
    skip_reason: str = ""
    raw_text: str = ""
    extracted: dict = field(default_factory=dict)
    scraped_at: str = ""


@dataclass
class CrawlSummary:
    domain: str
    discovered: list[str] = field(default_factory=list)
    pages: list[PageResult] = field(default_factory=list)

    @property
    def ok_count(self): return sum(1 for p in self.pages if p.status == "ok")
    @property
    def skipped_count(self): return sum(1 for p in self.pages if p.status == "skipped")
    @property
    def error_count(self): return sum(1 for p in self.pages if p.status == "error")


def _classify_url(url: str) -> str:
    """Return the page_type for a URL based on its path, or '' if not a target page."""
    path = urlparse(url).path.lower()
    for page_type, patterns in TARGET_PATTERNS:
        for pat in patterns:
            if pat in path:
                return page_type
    return ""


def _discover_links(html: str, base_url: str, domain: str) -> list[tuple[str, str]]:
    """
    Extract internal links from HTML. Returns list of (absolute_url, page_type).
    Only returns links matching target page patterns.
    """
    href_pattern = re.compile(r'href=["\']([^"\'#?]+)["\']', re.IGNORECASE)
    found = []
    seen = set()

    for match in href_pattern.finditer(html):
        href = match.group(1).strip()
        if not href or href.startswith(("mailto:", "tel:", "javascript:")):
            continue
        abs_url = urljoin(base_url, href)
        parsed = urlparse(abs_url)
        # Internal links only
        if parsed.netloc and domain not in parsed.netloc:
            continue
        # Clean URL
        clean = f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")
        if clean in seen:
            continue
        seen.add(clean)
        page_type = _classify_url(clean)
        if page_type:
            found.append((clean, page_type))

    return found


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def crawl_domain(domain: str) -> CrawlSummary:
    """
    Full crawl of a domain. Returns a CrawlSummary.
    """
    summary = CrawlSummary(domain=domain)
    robots = RobotsChecker()
    base_url = f"https://{domain}"

    print(f"\n{'='*60}")
    print(f"  CRAWL START: {domain}")
    print(f"{'='*60}")

    # ── Setup SQLite ─────────────────────────────────────────────
    conn = get_db_connection()
    ensure_crawled_pages_schema(conn)

    # ── Step 1: Check robots.txt ──────────────────────────────────
    can_fetch_home = robots.can_fetch(base_url)
    if not can_fetch_home:
        print(f"[robots]   {domain} -- homepage disallowed by robots.txt. Aborting.")
        conn.close()
        return summary

    # ── Step 2: Fetch homepage ───────────────────────────────────
    home_result: FetchResult = fetch_page(base_url, domain)
    if home_result.skip_reason or not home_result.html:
        print(f"[skip]     {base_url} -- {home_result.skip_reason or 'empty response'}")
        conn.close()
        return summary

    # ── Step 3: Discover target links ────────────────────────────
    candidate_links = _discover_links(home_result.html, base_url, domain)
    # Always include homepage as "home" type
    all_targets = [(base_url, "home")] + candidate_links
    # Deduplicate, cap at MAX_PAGES_PER_DOMAIN
    seen_urls: set[str] = set()
    deduped: list[tuple[str, str]] = []
    for url, ptype in all_targets:
        if url not in seen_urls:
            seen_urls.add(url)
            deduped.append((url, ptype))

    deduped = deduped[:MAX_PAGES_PER_DOMAIN]
    summary.discovered = [u for u, _ in deduped]

    print(f"\n[discover] Found {len(deduped)} candidate pages:")
    for url, ptype in deduped:
        print(f"           [{ptype:12s}] {url}")

    # ── Step 4–7: Fetch, clean, extract, store each page ─────────
    print(f"\n[crawl]    Processing {len(deduped)} pages...\n")
    for url, page_type in deduped:
        scraped_at = _now_iso()

        # ── Cache check: skip Gemini call if already stored ───────
        cached = get_cached_page(conn, url)
        if cached:
            print(f"[cache]    {url} -> HIT (skipping fetch + Gemini call)")
            pr = PageResult(
                url=url,
                page_type=cached["page_type"],
                status="ok",
                raw_text=cached["raw_text"],
                extracted=cached["extracted"],
                scraped_at=cached["scraped_at"],
            )
            summary.pages.append(pr)
            continue   # no fetch, no clean, no Gemini, no re-save

        # robots check
        if not robots.can_fetch(url):
            reason = "disallowed by robots.txt"
            print(f"[skip]     {url} -> {reason}")
            pr = PageResult(url=url, page_type=page_type,
                            status="skipped", skip_reason=reason,
                            scraped_at=scraped_at)
            summary.pages.append(pr)
            save_page(conn, {**pr.__dict__, "source_url": pr.url, "domain": domain})
            continue

        # Use cached HTML for homepage, fetch others
        if url == base_url:
            fetch_result = home_result
        else:
            fetch_result = fetch_page(url, domain)

        if fetch_result.skip_reason:
            pr = PageResult(url=url, page_type=page_type,
                            status="skipped", skip_reason=fetch_result.skip_reason,
                            scraped_at=scraped_at)
            summary.pages.append(pr)
            save_page(conn, {**pr.__dict__, "source_url": pr.url, "domain": domain})
            continue

        # Clean
        raw_text = clean_html(fetch_result.html, url)
        if not raw_text:
            reason = "empty after cleaning"
            pr = PageResult(url=url, page_type=page_type,
                            status="skipped", skip_reason=reason,
                            scraped_at=scraped_at)
            summary.pages.append(pr)
            save_page(conn, {**pr.__dict__, "source_url": pr.url, "domain": domain})
            continue
        print(f"[clean]    {url} -> {len(raw_text):,} chars")

        # Extract via Gemini (only reached on cache MISS)
        extracted = extract_structured_info(raw_text, page_type, url)
        print(f"[extract]  {url} -> {sum(1 for v in extracted.values() if v)} fields populated")

        pr = PageResult(url=url, page_type=page_type,
                        status="ok", raw_text=raw_text,
                        extracted=extracted, scraped_at=scraped_at)
        summary.pages.append(pr)
        save_page(conn, {**pr.__dict__, "source_url": pr.url, "domain": domain})

    conn.close()
    robots.log_summary(domain)

    print(f"\n{'='*60}")
    print(f"  CRAWL COMPLETE: {domain}")
    print(f"  OK: {summary.ok_count}  |  Skipped: {summary.skipped_count}  |  Errors: {summary.error_count}")
    print(f"{'='*60}\n")
    return summary
