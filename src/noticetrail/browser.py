"""Headless Chromium fallback for policy pages that are rendered by JavaScript.

Optional: needs `pip install -e ".[browser]"` and `python -m playwright install chromium`.
The user agent stays Chromium's own, with Noticetrail's identifier appended."""

from __future__ import annotations

import contextlib
from typing import Protocol

from .net import USER_AGENT, Page


class Fetcher(Protocol):
    def get(self, url: str) -> Page: ...


class BrowserFetcher:
    def __init__(self, timeout_ms: int = 45_000) -> None:
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=True)
        probe = self._browser.new_page()
        base_ua = probe.evaluate("navigator.userAgent")
        probe.close()
        self._context = self._browser.new_context(user_agent=f"{base_ua} {USER_AGENT}")
        self.timeout_ms = timeout_ms

    def get(self, url: str) -> Page:
        from playwright.sync_api import TimeoutError as PlaywrightTimeout

        page = self._context.new_page()
        try:
            response = page.goto(url, wait_until="load", timeout=self.timeout_ms)
            # Single-page apps fetch the policy after "load"; give them a few seconds.
            with contextlib.suppress(PlaywrightTimeout):
                page.wait_for_load_state("networkidle", timeout=10_000)
            html = page.content()
            return Page(
                url=url,
                final_url=page.url,
                status=response.status if response else 0,
                content_type="text/html",
                body=html.encode("utf-8"),
            )
        finally:
            page.close()

    def close(self) -> None:
        self._context.close()
        self._browser.close()
        self._pw.stop()
