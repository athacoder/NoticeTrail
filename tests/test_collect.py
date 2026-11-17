from __future__ import annotations

import datetime as dt
from pathlib import Path

import httpx
import pytest

from noticetrail import collect as col
from noticetrail.db import connect
from noticetrail.net import Page, PoliteClient
from noticetrail.registry import App, load, validate
from noticetrail.store import BlobStore

POLICY = b"<html><body><h1>Privacy Policy</h1><p>We collect your name.</p></body></html>"


def make_app(app_id: str = "demo", url: str = "https://demo.in/privacy") -> App:
    return App(app_id, "Demo", "Demo Pvt Ltd", "payments", url, "draft", app_id, "2026-11-09", "")


class Clock:
    def __init__(self) -> None:
        self.t = 0.0
        self.slept: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


def client_for(handler, delay: float = 10.0) -> tuple[PoliteClient, Clock]:
    clock = Clock()
    http = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)
    return PoliteClient(delay, http, clock=clock.now, sleep=clock.sleep), clock


def test_panel_file_is_valid() -> None:
    apps = load(Path(__file__).parents[1] / "data" / "registry" / "apps.csv")
    assert validate(apps) == []
    assert len(apps) >= 140


def test_validate_reports_problems() -> None:
    a = make_app()
    bad = App("Bad_ID", "", "", "toys", "http://x.in", "", "", "9 Nov", "")
    msgs = validate([a, a, bad])
    assert any("duplicate" in m for m in msgs)
    for needle in ("app_id must", "name and company", "unknown sector", "https", "added_on"):
        assert any(needle in m for m in msgs), needle


def test_robots_disallow_is_honoured() -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.url.path)
        if req.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /privacy\n")
        return httpx.Response(200, content=POLICY)

    client, _ = client_for(handler)
    r = col.fetch_live(client, "https://demo.in/privacy")
    assert r.outcome == "robots_disallowed"
    assert seen == ["/robots.txt"]


@pytest.mark.parametrize(
    ("status", "outcome"), [(404, "ok"), (403, "ok"), (503, "robots_unreachable")]
)
def test_robots_status_rules(status: int, outcome: str) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/robots.txt":
            return httpx.Response(status)
        return httpx.Response(200, content=POLICY, headers={"content-type": "text/html"})

    client, _ = client_for(handler)
    assert col.fetch_live(client, "https://demo.in/privacy").outcome == outcome


def test_redirect_is_followed_and_recorded(tmp_path: Path) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        if req.url.path == "/privacy":
            return httpx.Response(301, headers={"location": "https://demo.in/legal/privacy"})
        return httpx.Response(200, content=POLICY, headers={"content-type": "text/html"})

    client, _ = client_for(handler)
    conn = connect(tmp_path / "t.db")
    store = BlobStore(tmp_path / "raw")
    run = col.collect(conn, store, client, [make_app()])
    row = conn.execute("SELECT * FROM fetch WHERE run_id = ?", (run,)).fetchone()
    assert row["outcome"] == "ok"
    assert row["final_url"] == "https://demo.in/legal/privacy"
    assert store.get(row["sha256"]) == POLICY


def test_redirect_to_another_host_reads_that_hosts_robots() -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(f"{req.url.host}{req.url.path}")
        if req.url.host == "demo.in":
            if req.url.path == "/robots.txt":
                return httpx.Response(404)
            return httpx.Response(301, headers={"location": "https://demo.bank.in/privacy"})
        if req.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /privacy\n")
        return httpx.Response(200, content=POLICY)

    client, _ = client_for(handler)
    r = col.fetch_live(client, "https://demo.in/privacy")
    assert r.outcome == "robots_disallowed" and "demo.bank.in" in (r.error or "")
    assert "demo.bank.in/privacy" not in seen  # never fetched


def test_redirect_loop_stops() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(302, headers={"location": req.url.path})

    client, _ = client_for(handler)
    r = col.fetch_live(client, "https://demo.in/privacy")
    assert r.outcome == "network_error" and "redirects" in (r.error or "")


class FakeBrowser:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.urls: list[str] = []

    def get(self, url: str) -> Page:
        self.urls.append(url)
        return Page(url, url, 200, "text/html", self.body)


def test_browser_fallback_only_for_short_pages(tmp_path: Path) -> None:
    shell = b"<html><body><div id='root'></div></body></html>"
    full = b"<html><body><p>" + b"We protect your personal data. " * 80 + b"</p></body></html>"

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        body = shell if req.url.host == "spa.in" else full
        return httpx.Response(200, content=body, headers={"content-type": "text/html"})

    client, _ = client_for(handler)
    conn = connect(tmp_path / "t.db")
    browser = FakeBrowser(full)
    apps = [make_app("spa", "https://spa.in/p"), make_app("static", "https://static.in/p")]
    col.collect(conn, BlobStore(tmp_path / "raw"), client, apps, browser=browser)
    assert browser.urls == ["https://spa.in/p"]
    methods = [r["method"] for r in conn.execute("SELECT method FROM fetch WHERE app_id='spa'")]
    assert methods == ["httpx", "browser"]

    from noticetrail.pipeline import app_status, parse_pending

    parse_pending(conn, BlobStore(tmp_path / "raw"))
    assert app_status(conn, ["spa", "static", "nobody"], "live") == {
        "spa": "policy",
        "static": "policy",
        "nobody": "never_fetched",
    }


def test_identical_bytes_stored_once(tmp_path: Path) -> None:
    store = BlobStore(tmp_path)
    assert store.put(POLICY) == store.put(POLICY)
    assert len(list(tmp_path.rglob("*.gz"))) == 1


def test_failures_get_a_row_with_a_reason(tmp_path: Path) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        if req.url.host == "gone.in":
            return httpx.Response(404)
        raise httpx.ConnectError("refused", request=req)

    client, _ = client_for(handler)
    conn = connect(tmp_path / "t.db")
    apps = [make_app("gone", "https://gone.in/p"), make_app("down", "https://down.in/p")]
    col.collect(conn, BlobStore(tmp_path / "raw"), client, apps)
    rows = {r["app_id"]: r for r in conn.execute("SELECT * FROM fetch")}
    assert rows["gone"]["outcome"] == "http_error" and rows["gone"]["http_status"] == 404
    assert rows["down"]["outcome"] == "network_error"
    assert "ConnectError" in rows["down"]["error"]
    assert rows["gone"]["sha256"] is None


def test_same_host_waits_between_requests() -> None:
    client, clock = client_for(lambda req: httpx.Response(200, content=b"x"), delay=10.0)
    client.get("https://a.in/1")
    client.get("https://b.in/1")
    client.get("https://a.in/2")
    assert clock.slept == [10.0]


CDX_ROWS = [
    ["20250731120000", "https://demo.in/privacy", "200"],  # before the window
    ["20250915000000", "https://demo.in/privacy", "200"],
    ["20251003000000", "https://demo.in/privacy", "200"],  # closest to 1 October
    ["20251001000000", "https://demo.in/privacy", "404"],  # not a 200
    ["20251120000000", "https://demo.in/privacy", "200"],  # after the Rules
]


def test_closest_capture_inside_window() -> None:
    row = col.closest_capture(CDX_ROWS, col.WAYBACK_TARGET, col.WAYBACK_FROM, col.WAYBACK_TO)
    assert row is not None and row[0] == "20251003000000"


def test_no_capture_outside_window() -> None:
    rows = [CDX_ROWS[0], CDX_ROWS[4]]
    assert col.closest_capture(rows, col.WAYBACK_TARGET, col.WAYBACK_FROM, col.WAYBACK_TO) is None


def test_closest_capture_tie_goes_to_earlier() -> None:
    rows = [["20250930000000", "u", "200"], ["20251002000000", "u", "200"]]
    row = col.closest_capture(rows, dt.date(2025, 10, 1), col.WAYBACK_FROM, col.WAYBACK_TO)
    assert row is not None and row[0] == "20250930000000"


def test_wayback_fetch_records_served_capture() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/cdx/search/cdx":
            assert req.url.params["from"] == "20250801"
            header = [["timestamp", "original", "statuscode"]]
            return httpx.Response(200, json=header + CDX_ROWS)
        if "20251003000000id_" in req.url.path:
            return httpx.Response(
                302, headers={"location": "/web/20251004000000id_/https://demo.in/privacy"}
            )
        return httpx.Response(200, content=POLICY, headers={"content-type": "text/html"})

    client, _ = client_for(handler, delay=1.5)
    r = col.fetch_wayback(client, "https://demo.in/privacy")
    assert r.outcome == "ok"
    assert r.capture_ts == "20251004000000"


def test_wayback_backs_off_on_429() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/cdx/search/cdx":
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(429)
            return httpx.Response(200, json=[["timestamp", "original", "statuscode"]])
        raise AssertionError("no capture should be fetched")

    client, clock = client_for(handler, delay=1.5)
    assert col.fetch_wayback(client, "https://demo.in/privacy").outcome == "no_capture"
    assert 30.0 in clock.slept
