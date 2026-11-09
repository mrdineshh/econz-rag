"""
src/ingestion/crawler/robots.py

Checks robots.txt for a domain before crawling.
Uses Python's built-in urllib.robotparser — no extra deps.

User-Agent used for checking: EconzRAGBot/1.0
"""

import urllib.robotparser
import urllib.request
from urllib.parse import urlparse

USER_AGENT = "EconzRAGBot/1.0"


class RobotsChecker:
    """
    Fetches and caches robots.txt per domain.
    Provides can_fetch(url) to check if a URL is allowed.
    """

    def __init__(self):
        self._cache: dict[str, urllib.robotparser.RobotFileParser] = {}
        self._disallowed_log: dict[str, list[str]] = {}

    def _get_parser(self, domain: str) -> urllib.robotparser.RobotFileParser:
        if domain in self._cache:
            return self._cache[domain]

        robots_url = f"https://{domain}/robots.txt"
        rp = urllib.robotparser.RobotFileParser()
        rp.set_url(robots_url)
        try:
            rp.read()
            print(f"[robots] {domain} -- robots.txt fetched from {robots_url}")
        except Exception as e:
            # If robots.txt is unreachable, allow all (fail open)
            print(f"[robots] {domain} -- could not fetch robots.txt ({e}). Allowing all.")

        self._cache[domain] = rp
        return rp

    def can_fetch(self, url: str) -> bool:
        parsed = urlparse(url)
        domain = parsed.netloc
        rp = self._get_parser(domain)
        allowed = rp.can_fetch(USER_AGENT, url)
        if not allowed:
            self._disallowed_log.setdefault(domain, []).append(url)
        return allowed

    def get_disallowed(self, domain: str) -> list[str]:
        return self._disallowed_log.get(domain, [])

    def log_summary(self, domain: str):
        rp = self._cache.get(domain)
        if rp:
            disallowed = self.get_disallowed(domain)
            print(f"[robots] {domain} -- {len(disallowed)} URL(s) blocked by robots.txt")
