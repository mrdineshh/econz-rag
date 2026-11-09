"""
src/ingestion/crawler/cleaner.py

Strips nav, footer, boilerplate from raw HTML.
Returns clean plain text using trafilatura.

Falls back to basic regex stripping if trafilatura fails.
"""

import re


def clean_html(html: str, url: str = "") -> str:
    """
    Convert raw HTML to clean plain text.
    Primary: trafilatura (best-in-class boilerplate removal).
    Fallback: strip all tags with regex.
    """
    if not html or not html.strip():
        return ""

    try:
        import trafilatura
        result = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
            favor_recall=True,
        )
        if result and len(result.strip()) > 100:
            return result.strip()
    except Exception:
        pass

    # Fallback: basic HTML tag stripping
    text = re.sub(r"<style[^>]*>.*?</style>", " ", html, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<script[^>]*>.*?</script>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
