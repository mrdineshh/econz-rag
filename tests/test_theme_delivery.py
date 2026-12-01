"""
tests/test_theme_delivery.py

Everyone must see the same theme after a deploy. That needs the page to be fetched fresh (so nobody keeps an old stylesheet) and nothing in the
browser that can pin or rewrite it: no service worker, and a page that applies the person's own light or dark choice itself.
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent


def _spa(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<html></html>", encoding="utf-8")
    (tmp_path / "manifest.webmanifest").write_text("{}", encoding="utf-8")
    (tmp_path / "assets" / "index-a1b2c3.css").write_text("body{}", encoding="utf-8")
    import api.server as server
    app = FastAPI()
    app.mount("/", server._CachingStaticFiles(directory=tmp_path, html=True), name="spa")
    return TestClient(app)


def test_the_page_is_never_cached_so_a_deploy_reaches_everyone_on_their_next_load(tmp_path):
    client = _spa(tmp_path)
    for path in ("/", "/index.html", "/manifest.webmanifest"):
        assert client.get(path).headers["cache-control"] == "no-cache, no-store, must-revalidate", path


def test_the_stylesheet_has_a_new_name_every_build_so_it_can_be_cached_for_ever(tmp_path):
    res = _spa(tmp_path).get("/assets/index-a1b2c3.css")
    assert res.headers["cache-control"] == "public, max-age=31536000, immutable"


def test_nothing_in_the_browser_can_pin_an_old_version_of_the_app():
    public = ROOT / "frontend" / "public"
    assert not [p.name for p in public.iterdir() if "sw" == p.stem.lower() or "service-worker" in p.name.lower() or p.name.lower().startswith("workbox")]
    sources = "".join(p.read_text(encoding="utf-8", errors="ignore") for p in (ROOT / "frontend" / "src").rglob("*.js*"))
    assert "serviceWorker.register" not in sources and "navigator.serviceWorker" not in sources


def test_the_page_applies_the_chosen_theme_itself_before_first_paint():
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert '<meta name="color-scheme" content="light dark"' in html and "econz.theme" in html
    assert "fonts.googleapis" not in html
