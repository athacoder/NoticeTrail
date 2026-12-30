"""Polite HTTP: one identified client, a per-host delay, robots.txt, and a size cap."""

from __future__ import annotations

import time
import urllib.robotparser
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

from . import __version__

USER_AGENT = f"Noticetrail/{__version__} (+https://github.com/athacoder/NoticeTrail)"
ROBOTS_TOKEN = "Noticetrail"
MAX_BYTES = 10_000_000


class TooLarge(Exception):
    pass


@dataclass
class Page:
    url: str
    final_url: str
    status: int
    content_type: str
    body: bytes
    location: str = ""  # the Location header of a redirect not followed


@dataclass
class RobotsVerdict:
    allowed: bool
    reason: str  # "allowed", "disallowed", "no_robots" or "unreachable: ..."


class PoliteClient:
    """Sequential client that waits `delay` seconds between requests to the same host."""

    def __init__(
        self,
        delay: float,
        client: httpx.Client | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.delay = delay
        self.client = client or httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=30.0,
            follow_redirects=True,
            # An IPv4 source address skips IPv6: on a network with broken IPv6, each of a
            # host's IPv6 addresses costs a full connect timeout (26 Dec 2026 run).
            transport=httpx.HTTPTransport(local_address="0.0.0.0"),
        )
        self._clock = clock
        self._sleep = sleep
        self._last: dict[str, float] = {}
        self._robots: dict[str, RobotsVerdict | urllib.robotparser.RobotFileParser] = {}

    def _wait(self, host: str) -> None:
        last = self._last.get(host)
        if last is not None:
            remaining = self.delay - (self._clock() - last)
            if remaining > 0:
                self._sleep(remaining)
        self._last[host] = self._clock()

    def wait_for(self, url: str) -> None:
        """Wait out the per-host delay before a request made by another client."""
        self._wait(urlsplit(url).hostname or "")

    def pause(self, seconds: float) -> None:
        self._sleep(seconds)

    def get(self, url: str, follow_redirects: bool = True) -> Page:
        self._wait(urlsplit(url).hostname or "")
        with self.client.stream("GET", url, follow_redirects=follow_redirects) as r:
            chunks: list[bytes] = []
            size = 0
            for chunk in r.iter_bytes():
                size += len(chunk)
                if size > MAX_BYTES:
                    raise TooLarge(f"{url}: more than {MAX_BYTES} bytes")
                chunks.append(chunk)
            # The redirect chain's hosts were also contacted; count them as just used.
            for h in r.history:
                self._last[h.url.host] = self._clock()
            return Page(
                url=url,
                final_url=str(r.url),
                status=r.status_code,
                content_type=r.headers.get("content-type", "").split(";")[0].strip().lower(),
                body=b"".join(chunks),
                location=r.headers.get("location", ""),
            )

    def robots(self, url: str) -> RobotsVerdict:
        """robots.txt per RFC 9309: a 4xx means no rules; a 5xx or network error means
        the site is unreachable, which we treat as a full disallow."""
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        cached = self._robots.get(origin)
        if cached is None:
            try:
                page = self.get(origin + "/robots.txt")
            except (httpx.HTTPError, TooLarge) as e:
                cached = RobotsVerdict(False, f"unreachable: {type(e).__name__}")
            else:
                if 400 <= page.status < 500:
                    cached = RobotsVerdict(True, "no_robots")
                elif page.status >= 500:
                    cached = RobotsVerdict(False, f"unreachable: HTTP {page.status}")
                else:
                    rp = urllib.robotparser.RobotFileParser()
                    rp.parse(page.body.decode("utf-8", errors="replace").splitlines())
                    cached = rp
            self._robots[origin] = cached
        if isinstance(cached, RobotsVerdict):
            return cached
        ok = cached.can_fetch(ROBOTS_TOKEN, url)
        return RobotsVerdict(ok, "allowed" if ok else "disallowed")

    def close(self) -> None:
        self.client.close()
