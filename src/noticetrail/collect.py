"""Live collection and the Internet Archive backfill. Every attempt leaves a fetch row."""

from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from urllib.parse import urljoin

import httpx

from .browser import Fetcher
from .net import Page, PoliteClient, TooLarge
from .parse import SHORT_TEXT, normalise, raw_to_text
from .registry import App
from .store import BlobStore

TEXT_TYPES = {"text/html", "application/xhtml+xml", "application/pdf", "text/plain"}

# Pre-Rules window: the DPDP Rules were notified on 13 November 2025.
WAYBACK_FROM = dt.date(2025, 8, 1)
WAYBACK_TO = dt.date(2025, 11, 12)
WAYBACK_TARGET = dt.date(2025, 10, 1)
CDX_URL = "https://web.archive.org/cdx/search/cdx"
_CAPTURE_TS = re.compile(r"/web/(\d{14})id_/")


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


@dataclass
class FetchResult:
    outcome: str
    method: str
    page: Page | None = None
    error: str | None = None
    capture_ts: str | None = None


def start_run(conn: sqlite3.Connection, kind: str, target_date: str | None = None) -> int:
    with conn:
        cur = conn.execute(
            "INSERT INTO run (kind, started_at, target_date) VALUES (?, ?, ?)",
            (kind, _now(), target_date),
        )
    assert cur.lastrowid is not None
    return cur.lastrowid


def finish_run(conn: sqlite3.Connection, run_id: int) -> None:
    with conn:
        conn.execute("UPDATE run SET finished_at = ? WHERE id = ?", (_now(), run_id))


def record(
    conn: sqlite3.Connection, store: BlobStore, run_id: int, app: App, url: str, r: FetchResult
) -> str:
    sha = None
    if r.page is not None and r.outcome == "ok":
        sha = store.put(r.page.body)
    p = r.page
    with conn:
        conn.execute(
            """INSERT INTO fetch (run_id, app_id, requested_url, fetched_at, outcome, method,
               http_status, final_url, content_type, sha256, n_bytes, capture_ts, error)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run_id,
                app.app_id,
                url,
                _now(),
                r.outcome,
                r.method,
                p.status if p else None,
                p.final_url if p else None,
                p.content_type if p else None,
                sha,
                len(p.body) if p else None,
                r.capture_ts,
                r.error,
            ),
        )
    return r.outcome


def _classify(page: Page, method: str, capture_ts: str | None = None) -> FetchResult:
    if page.status != 200:
        return FetchResult("http_error", method, page, f"HTTP {page.status}", capture_ts)
    if page.content_type and page.content_type not in TEXT_TYPES:
        return FetchResult("not_text", method, page, page.content_type, capture_ts)
    if not page.body.strip():
        return FetchResult("empty", method, page, None, capture_ts)
    return FetchResult("ok", method, page, None, capture_ts)


MAX_REDIRECTS = 5


def fetch_live(client: PoliteClient, url: str) -> FetchResult:
    """Redirects are followed one hop at a time, so each new host's robots.txt is read
    before it is fetched (Indian banks are moving their sites to *.bank.in)."""
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        verdict = client.robots(current)
        if not verdict.allowed:
            outcome = (
                "robots_disallowed" if verdict.reason == "disallowed" else "robots_unreachable"
            )
            where = "" if current == url else f" (after redirect to {current})"
            return FetchResult(outcome, "httpx", error=verdict.reason + where)
        try:
            page = client.get(current, follow_redirects=False)
        except (httpx.HTTPError, TooLarge) as e:
            return FetchResult("network_error", "httpx", error=f"{type(e).__name__}: {e}"[:300])
        if not (300 <= page.status < 400 and page.location):
            return _classify(page, "httpx")
        current = urljoin(current, page.location)
    return FetchResult("network_error", "httpx", error=f"more than {MAX_REDIRECTS} redirects")


def is_short(page: Page) -> bool:
    return len(normalise(raw_to_text(page.body, page.content_type))) < SHORT_TEXT


def fetch_browser(client: PoliteClient, browser: Fetcher, url: str) -> FetchResult:
    """Re-fetch a page whose plain GET had too little text. robots.txt was already checked
    by the plain GET; the per-host delay still applies."""
    client.wait_for(url)
    try:
        page = browser.get(url)
    except Exception as e:  # noqa: BLE001 - Playwright raises many unrelated error types
        return FetchResult("network_error", "browser", error=f"{type(e).__name__}: {e}"[:300])
    return _classify(page, "browser")


# --- Internet Archive -----------------------------------------------------------------


def _ts_to_dt(ts: str) -> dt.datetime:
    return dt.datetime.strptime(ts, "%Y%m%d%H%M%S").replace(tzinfo=dt.UTC)


def closest_capture(
    rows: Iterable[list[str]], target: dt.date, start: dt.date, end: dt.date
) -> list[str] | None:
    """Pick the capture nearest `target` with start <= capture date <= end.

    `rows` are CDX JSON rows after the header: [timestamp, original, statuscode, ...].
    Ties go to the earlier capture, so the choice is deterministic."""
    t = dt.datetime.combine(target, dt.time(), tzinfo=dt.UTC)
    best: tuple[float, str, list[str]] | None = None
    for row in rows:
        ts = row[0]
        if not re.fullmatch(r"\d{14}", ts) or row[2] != "200":
            continue
        when = _ts_to_dt(ts)
        if not (start <= when.date() <= end):
            continue
        key = (abs((when - t).total_seconds()), ts, row)
        if best is None or key[:2] < best[:2]:
            best = key
    return best[2] if best else None


class CdxError(Exception):
    pass


def _get_with_backoff(client: PoliteClient, url: str, tries: int = 3) -> Page:
    """The archive answers 429 or 503 when pushed; wait 30 s, then 60 s, and try again."""
    page = client.get(url)
    for attempt in range(1, tries):
        if page.status not in (429, 503):
            break
        client.pause(30.0 * attempt)
        page = client.get(url)
    return page


def cdx_query(client: PoliteClient, url: str, start: dt.date, end: dt.date) -> list[list[str]]:
    params = httpx.QueryParams(
        url=url,
        output="json",
        fl="timestamp,original,statuscode,digest,mimetype",
        filter="statuscode:200",
        **{"from": start.strftime("%Y%m%d"), "to": end.strftime("%Y%m%d")},
    )
    page = _get_with_backoff(client, f"{CDX_URL}?{params}")
    if page.status != 200:
        raise CdxError(f"HTTP {page.status}")
    try:
        data = json.loads(page.body or b"[]")
    except ValueError as e:
        raise CdxError(f"bad JSON: {e}") from e
    return data[1:] if data else []


def fetch_wayback(
    client: PoliteClient,
    url: str,
    target: dt.date = WAYBACK_TARGET,
    start: dt.date = WAYBACK_FROM,
    end: dt.date = WAYBACK_TO,
) -> FetchResult:
    method = "wayback"
    try:
        row = closest_capture(cdx_query(client, url, start, end), target, start, end)
    except (httpx.HTTPError, TooLarge, CdxError) as e:
        return FetchResult("network_error", method, error=f"CDX: {type(e).__name__}: {e}"[:300])
    if row is None:
        return FetchResult("no_capture", method)
    ts, original = row[0], row[1]
    capture_url = f"https://web.archive.org/web/{ts}id_/{original}"
    try:
        page = _get_with_backoff(client, capture_url)
    except (httpx.HTTPError, TooLarge) as e:
        return FetchResult("network_error", method, error=f"{type(e).__name__}: {e}"[:300])
    # The archive may redirect to a neighbouring capture; record the one actually served.
    m = _CAPTURE_TS.search(page.final_url)
    served = m.group(1) if m else ts
    result = _classify(page, method, served)
    if result.outcome == "ok" and not (start <= _ts_to_dt(served).date() <= end):
        result = FetchResult("no_capture", method, page, f"redirected to {served}", served)
    return result


def collect(
    conn: sqlite3.Connection,
    store: BlobStore,
    client: PoliteClient,
    apps: list[App],
    wayback: bool = False,
    browser: Fetcher | None = None,
    progress: Callable[[App, str], None] | None = None,
) -> int:
    run_id = start_run(
        conn, "wayback" if wayback else "live", WAYBACK_TARGET.isoformat() if wayback else None
    )
    if not wayback:
        # Read every robots.txt first, so the per-host wait before each policy GET has
        # already elapsed instead of costing 10 s per app.
        for app in apps:
            client.robots(app.policy_url)
    for app in apps:
        r = fetch_wayback(client, app.policy_url) if wayback else fetch_live(client, app.policy_url)
        outcome = record(conn, store, run_id, app, app.policy_url, r)
        if browser is not None and r.outcome == "ok" and r.page is not None and is_short(r.page):
            rb = fetch_browser(client, browser, app.policy_url)
            outcome = f"{outcome}, browser {record(conn, store, run_id, app, app.policy_url, rb)}"
        if progress:
            progress(app, outcome)
    finish_run(conn, run_id)
    return run_id
