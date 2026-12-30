from __future__ import annotations

import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from noticetrail.net import PoliteClient


class _V6Server(HTTPServer):
    address_family = socket.AF_INET6


def test_connects_over_ipv4_when_the_host_lists_ipv6_first(monkeypatch) -> None:
    used: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            used.append(self.client_address[0])
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args) -> None:
            pass

    v4 = HTTPServer(("127.0.0.1", 0), Handler)
    port = v4.server_port
    try:
        v6 = _V6Server(("::1", port), Handler)
    except OSError:
        v4.server_close()
        pytest.skip("no IPv6 loopback")
    for server in (v4, v6):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *a, **k: [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", port, 0, 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port)),
        ],
    )
    client = PoliteClient(delay=0)
    try:
        assert client.get(f"http://demo.test:{port}/").status == 200
    finally:
        client.close()
        for server in (v4, v6):
            server.shutdown()
            server.server_close()
    assert used == ["127.0.0.1"]
