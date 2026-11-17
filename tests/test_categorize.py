from __future__ import annotations

import sqlite3
import zipfile
from pathlib import Path
from typing import Any

import pytest

from noticetrail import categorize as cat
from noticetrail import opp115
from noticetrail.llm import MockModel


def make_zip(path: Path) -> Path:
    policy = "Privacy <br> We collect your email.|||We share data with &amp; partners.|||Hi"
    cons = (
        'a1,b,c,1,0,First Party Collection/Use,"{}",x,u\n'
        'a2,b,c,1,1,Third Party Sharing/Collection,"{}",x,u\n'
        'a3,b,c,1,1,Other,"{}",x,u\n'
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("OPP-115/sanitized_policies/1_demo.com.html", policy)
        z.writestr("OPP-115/consolidation/threshold-0.75-overlap-similarity/1_demo.com.csv", cons)
    return path


def test_load_segments_and_labels(tmp_path: Path) -> None:
    policies = opp115.load(make_zip(tmp_path / "o.zip"))
    segs = policies["1_demo.com"]
    assert [s.text for s in segs] == [
        "Privacy\nWe collect your email.",
        "We share data with & partners.",
        "Hi",
    ]
    assert segs[0].labels == {"First Party Collection/Use"}
    assert segs[1].labels == {"Third Party Sharing/Collection", "Other"}
    assert segs[2].labels == frozenset()


def test_split_is_fixed_and_disjoint() -> None:
    ids = [f"p{i}" for i in range(115)]
    dev, test = opp115.split(ids)
    assert len(dev) == 15 and len(test) == 100 and not set(dev) & set(test)
    assert opp115.split(list(reversed(ids))) == (dev, test)


def test_gold_scored_against_itself_is_perfect() -> None:
    gold = [frozenset({"Other"}), frozenset({"Data Security", "Other"}), frozenset()]
    scores = {s.category: s for s in cat.score(gold, gold)}
    assert scores["Other"].f1 == 1.0 and scores["Other"].support == 2
    assert scores["Data Retention"].support == 0


def test_score_by_hand() -> None:
    gold = [frozenset({"Other"}), frozenset({"Other"}), frozenset()]
    pred = [frozenset({"Other"}), frozenset(), frozenset({"Other"})]
    s = {x.category: x for x in cat.score(gold, pred)}["Other"]
    assert (s.precision, s.recall) == (0.5, 0.5)
    assert s.f1 == pytest.approx(0.5)


def test_label_all_caches(tmp_path: Path) -> None:
    def answer(system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        out = {k: False for k in schema["properties"]}
        out[cat.KEYS["Data Security"]] = "encrypt" in user
        return out

    conn = sqlite3.connect(tmp_path / "b.db")
    model = MockModel(answer)
    labels = cat.label_all(conn, model, ["We encrypt data.", "Hello.", "We encrypt data."])
    assert labels["We encrypt data."] == {"Data Security"}
    assert labels["Hello."] == frozenset()
    assert len(model.calls) == 2
    cat.label_all(conn, model, ["Hello."])
    assert len(model.calls) == 2


def test_label_all_retries_failed_calls(tmp_path: Path) -> None:
    def broken(system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        raise TimeoutError("down")

    conn = sqlite3.connect(tmp_path / "b.db")
    assert cat.label_all(conn, MockModel(broken), ["Hello."])["Hello."] is None
    ok = MockModel(lambda s, u, sc: {k: k == cat.KEYS["Other"] for k in sc["properties"]})
    assert cat.label_all(conn, ok, ["Hello."])["Hello."] == {"Other"}
