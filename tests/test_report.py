from __future__ import annotations

from pathlib import Path
from typing import Any

from noticetrail import extract as ex
from noticetrail.db import connect
from noticetrail.llm import MockModel
from noticetrail.parse import normalise, sectionise, version_hash
from noticetrail.registry import App
from noticetrail.report import compare, load_metrics, paired_panel, render

OLD = "## Rights\n\n" + "You can contact us with questions about your data at any time. " * 4
NEW = (
    OLD
    + "\n\n## Nomination\n\n"
    + (
        "You may nominate any other individual to exercise your rights in the event of your "
        "death or incapacity. Write to us to register a nominee for your account today."
    )
)


def app(i: int, group: str | None = None, sector: str = "payments") -> App:
    return App(f"a{i}", "n", "c", sector, "https://x.in", "d", group or f"g{i}", "2026-11-09", "")


def load(conn, text: str) -> str:
    norm = normalise(text)
    vh = version_hash(norm)
    with conn:
        conn.execute("INSERT OR IGNORE INTO version VALUES (?, ?, ?)", (vh, norm, len(norm)))
        conn.executemany(
            "INSERT OR IGNORE INTO section VALUES (?, ?, ?, ?, ?)",
            [(vh, i, s.sha256, s.heading, s.text) for i, s in enumerate(sectionise(norm))],
        )
    return vh


def nominator(system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
    out = {k: {"present": False, "evidence": "", "detail": None} for k in schema["properties"]}
    if "right_nomination" in out and "nominate" in user:
        out["right_nomination"] = {
            "present": True,
            "evidence": "You may nominate any other individual to exercise your rights in the "
            "event of your death or incapacity.",
            "detail": None,
        }
    return out


def test_paired_panel_rules() -> None:
    apps = [app(1), app(2, "g1"), app(3), app(4, sector="government"), app(5)]
    before = {"a1": "x", "a2": "x", "a3": "x", "a4": "x"}
    after = {"a1": "y", "a2": "y", "a4": "y", "a5": "y"}
    assert [a.app_id for a in paired_panel(apps, before, after)] == ["a1"]


def test_compare_counts_added_fields(tmp_path: Path) -> None:
    conn = connect(tmp_path / "t.db")
    old, new = load(conn, OLD), load(conn, NEW)
    model = MockModel(nominator)
    ex.extract_pending(conn, model)
    fp = ex.fingerprint(model.identity())
    apps = [app(i) for i in range(6)]
    before = {a.app_id: old for a in apps}
    after = {a.app_id: (new if i < 5 else old) for i, a in enumerate(apps)}
    panel, rows = compare(conn, apps, before, after, fp)
    nom = {r.field: r for r in rows}["right_nomination"]
    assert (nom.before, nom.after, nom.added, nom.dropped) == (0, 5, 5, 0)
    assert nom.p_value < 0.07
    text = render(panel, rows, "T", "b", "a", {"live policy": 6}, fp, "mock")
    assert "| `right_nomination` | 0/6" in text and "compliance" in text


def test_metrics_from_another_fingerprint_are_ignored(tmp_path: Path) -> None:
    import json

    path = tmp_path / "m.json"
    fields = {"children": {"n": 4, "tp": 2, "fp": 0, "fn": 0, "tn": 2}}
    path.write_text(json.dumps({"fingerprint": "aaa", "fields": fields}), encoding="utf-8")
    assert load_metrics(path, "aaa") == fields
    assert load_metrics(path, "bbb") is None
    assert load_metrics(tmp_path / "none.json", "aaa") is None
