from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from noticetrail import __version__, net, registry
from noticetrail.cli import app

PANEL = Path(__file__).parents[1] / "data" / "registry" / "apps.csv"


def test_version():
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


@pytest.mark.parametrize(
    ("down", "in_robots", "exit_code"), [(2, False, 0), (3, False, 1), (3, True, 1)]
)
def test_collect_fails_when_most_sites_are_unreachable(
    tmp_path, monkeypatch, down, in_robots, exit_code
):
    by_host = {httpx.URL(a.policy_url).host: a.app_id for a in registry.load(PANEL)}
    hosts = list(by_host)[:4]

    def handler(req: httpx.Request) -> httpx.Response:
        is_robots = req.url.path == "/robots.txt"
        if req.url.host in hosts[:down] and is_robots == in_robots:
            raise httpx.ConnectError("no network", request=req)
        return httpx.Response(404) if is_robots else httpx.Response(200, text="policy")

    real = net.PoliteClient
    http = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(net, "PoliteClient", lambda delay: real(delay, http, sleep=lambda s: None))
    args = ["collect", "--no-browser", "--path", str(PANEL)]
    args += ["--db", str(tmp_path / "t.db"), "--raw", str(tmp_path / "raw")]
    for h in hosts:
        args += ["--only", by_host[h]]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == exit_code, result.output
    assert ("could not be reached" in result.output) == bool(exit_code)
