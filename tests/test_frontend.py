import dataclasses
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.main import create_app

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "app" / "static"
KEY = "alpha-key-0123456789"


def client(settings, **changes):
    return TestClient(create_app(dataclasses.replace(settings, **changes)))


# ---------------------------------------------------------------- serving
def test_the_page_needs_no_key_and_no_database(settings, monkeypatch):
    monkeypatch.setattr(main_module, "build_service", lambda s: pytest.fail("the page must not build the service"))
    r = client(settings, api_keys=(KEY,)).get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert 'id="ask-form"' in r.text and KEY not in r.text


def test_scripts_and_styles_are_served_with_the_right_types(settings):
    c = client(settings)
    assert "javascript" in c.get("/static/app.js").headers["content-type"]
    assert "javascript" in c.get("/static/boot.js").headers["content-type"]
    assert c.get("/static/style.css").headers["content-type"].startswith("text/css")


@pytest.mark.parametrize("path", [
    "/static/nope.js", "/static/", "/static/..%2fconfig.py", "/static/%2e%2e/config.py",
    "/static/../config.py", "/static/..\\config.py", "/static/%2e%2e%2f%2e%2e%2f.env",
])
def test_missing_files_and_path_tricks_are_404(settings, path):
    assert client(settings).get(path).status_code == 404


def test_every_file_the_page_loads_exists():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    refs = re.findall(r'(?:src|href)="(/static/[^"]+)"', html)
    assert sorted(refs) == ["/static/boot.js", "/static/style.css"]
    for ref in refs:
        assert (STATIC / ref.removeprefix("/static/")).is_file()
    for js in STATIC.glob("*.js"):                                         # every import resolves to a real file
        for name in re.findall(r'from "\./([\w.-]+)"', js.read_text(encoding="utf-8")):
            assert (STATIC / name).is_file(), f"{js.name} imports missing {name}"


# ---------------------------------------------------------------- headers
@pytest.mark.parametrize("path", ["/", "/static/app.js", "/static/style.css", "/api/health", "/static/missing.js"])
def test_security_headers_are_on_every_response(settings, path):
    h = client(settings).get(path).headers
    csp = h["content-security-policy"]
    for needed in ("default-src 'self'", "script-src 'self'", "style-src 'self'", "connect-src 'self'",
                   "frame-ancestors 'none'", "base-uri 'none'", "form-action 'self'"):
        assert needed in csp
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp and "*" not in csp
    assert h["x-content-type-options"] == "nosniff" and h["x-frame-options"] == "DENY" and h["referrer-policy"] == "no-referrer"


def test_answers_are_never_cached_but_the_page_files_may_be(settings):
    c = client(settings)
    assert c.get("/api/health").headers["cache-control"] == "no-store"
    assert c.get("/").headers.get("cache-control") != "no-store"


def test_authentication_errors_carry_the_same_headers(settings):
    r = client(settings, api_keys=(KEY,)).post("/api/ask", json={"question": "a fine question"})
    assert r.status_code == 401 and "script-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["cache-control"] == "no-store"


# ---------------------------------------------------------------- what the page is made of
def test_the_html_has_no_inline_code_styles_or_outside_resources():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script\b[^>]*>(.*?)</script>", html, re.S)
    assert len(scripts) == 1 and scripts[0].strip() == ""                  # one script tag, no code inside it
    assert 'type="module" src="/static/boot.js"' in html
    assert "<style" not in html.lower() and not re.search(r"\sstyle\s*=", html, re.I)
    assert not re.search(r"\son\w+\s*=", html, re.I) and "javascript:" not in html.lower()
    assert not re.search(r'(?:src|href|action)="(?:https?:)?//', html)


@pytest.mark.parametrize("name", ["app.js", "boot.js", "format.js", "render.js"])
def test_scripts_never_use_dangerous_apis_or_browser_storage(name):
    source = (STATIC / name).read_text(encoding="utf-8")
    for pattern in (r"\binnerHTML\b", r"\bouterHTML\b", r"insertAdjacentHTML", r"document\.write", r"\beval\s*\(",
                    r"new\s+Function", r"\blocalStorage\b", r"\bsessionStorage\b", r"document\.cookie", r"\.srcdoc\b"):
        assert not re.search(pattern, source), f"{name} uses {pattern}"


# ---------------------------------------------------------------- the JavaScript tests, run from here too
@pytest.mark.skipif(not shutil.which("npm") or not (ROOT / "node_modules" / "jsdom").is_dir(),
                    reason="Node.js or jsdom is not installed (run: npm install)")
def test_javascript_unit_tests_pass():
    done = subprocess.run([shutil.which("npm"), "test"], cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-1000:]