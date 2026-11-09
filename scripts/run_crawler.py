"""
scripts/run_crawler.py

CLI entry point for the company web crawler.

Usage:
    python scripts/run_crawler.py --domain econz.com
    python scripts/run_crawler.py --domain econz.com --show-json

Output:
    - Crawl log to stdout
    - Structured JSON saved to SQLite (data/econz_metadata.db -> crawled_pages)
    - Summary JSON printed at the end
"""

import sys
import json
import argparse
from pathlib import Path

# Load .env automatically
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.crawler.crawler import crawl_domain
from src.ingestion.crawler.store import get_db_connection, get_all_pages_for_domain


def main():
    parser = argparse.ArgumentParser(description="Crawl a company domain and extract structured info.")
    parser.add_argument("--domain", required=True, help="Domain to crawl, e.g. econz.com")
    parser.add_argument("--show-json", action="store_true",
                        help="Print the extracted JSON for each successful page at the end")
    args = parser.parse_args()

    domain = args.domain.lstrip("https://").lstrip("http://").rstrip("/")

    try:
        summary = crawl_domain(domain)
    except Exception as e:
        print(f"\n[FAIL] Crawler raised exception: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ── Print discovered vs skipped summary ───────────────────────
    print("\n" + "=" * 60)
    print("  CRAWL SUMMARY")
    print("=" * 60)
    print(f"  Domain    : {domain}")
    print(f"  Discovered: {len(summary.discovered)} pages")
    print(f"  OK        : {summary.ok_count}")
    print(f"  Skipped   : {summary.skipped_count}")
    print(f"  Errors    : {summary.error_count}")
    print()

    if summary.skipped_count > 0:
        print("  Skipped pages:")
        for pr in summary.pages:
            if pr.status == "skipped":
                print(f"    [SKIP] {pr.url}")
                print(f"           Reason: {pr.skip_reason}")

    # ── Optionally print extracted JSON ───────────────────────────
    if args.show_json:
        ok_pages = [pr for pr in summary.pages if pr.status == "ok"]
        print(f"\n  Extracted JSON ({len(ok_pages)} successful pages):\n")
        for pr in ok_pages:
            output = {
                "company_domain": domain,
                "source_url": pr.url,
                "scraped_at": pr.scraped_at,
                "page_type": pr.page_type,
                "raw_text": pr.raw_text[:300] + "..." if len(pr.raw_text) > 300 else pr.raw_text,
                "extracted": pr.extracted,
            }
            print(f"  --- {pr.url} ---")
            print(json.dumps(output, indent=4))
            print()

    if summary.ok_count > 0:
        print(f"[PASS] Crawled {domain}: {summary.ok_count} pages scraped and stored in SQLite.")
        sys.exit(0)
    else:
        print(f"[FAIL] Crawled {domain}: no pages successfully scraped.")
        sys.exit(1)


if __name__ == "__main__":
    main()
