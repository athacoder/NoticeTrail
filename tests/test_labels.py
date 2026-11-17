from __future__ import annotations

from pathlib import Path

import pytest

from noticetrail.labels import (
    append_label,
    draw_sample,
    latest,
    make_label,
    read_labels,
    score_fields,
)
from noticetrail.registry import SECTORS, App

POLICY = "Our Grievance Officer is Mr. A. Kumar. We delete data after 3 years."


def apps() -> list[App]:
    out = []
    for s in SECTORS:
        for i in range(12):
            group = f"{s}-shared" if i < 2 else f"{s}-{i}"
            out.append(
                App(f"{s[:4]}-{i}", "n", "c", s, "https://x.in/p", "d", group, "2026-11-09", "")
            )
    return out


def test_sample_is_fixed_spread_and_one_per_group() -> None:
    a = apps()
    with_policy = {x.app_id for x in a}
    s1 = draw_sample(a, with_policy)
    assert s1 == draw_sample(list(reversed(a)), with_policy)
    assert [sp for _, sp in s1].count("dev") == 10 and len(s1) == 40
    chosen = {x.app_id: x for x in a if x.app_id in {i for i, _ in s1}}
    assert "government" not in {x.sector for x in chosen.values()}
    groups = [x.policy_group for x in chosen.values()]
    assert len(groups) == len(set(groups))
    assert len({x.sector for x in chosen.values()}) == 12


def test_quotes_are_checked() -> None:
    lab = make_label("a", "v", "grievance_officer", True, "our grievance officer is Mr. A. Kumar",
                     "me", POLICY)  # fmt: skip
    assert lab.value
    with pytest.raises(ValueError):
        make_label("a", "v", "grievance_officer", True, "Ms. B is our officer", "me", POLICY)
    with pytest.raises(ValueError):
        make_label("a", "v", "no_such_field", False, "", "me", POLICY)
    assert make_label("a", "v", "children", False, "ignored", "me", POLICY).quote == ""


def test_label_file_round_trip_and_latest_wins(tmp_path: Path) -> None:
    path = tmp_path / "labels.csv"
    append_label(path, make_label("a", "v", "children", True, "We delete data after 3 years",
                                  "me", POLICY))  # fmt: skip
    append_label(path, make_label("a", "v", "children", False, "", "me", POLICY))
    append_label(path, make_label("a", "v", "children", True, "We delete data after 3 years",
                                  "friend", POLICY))  # fmt: skip
    labs = read_labels(path)
    assert len(labs) == 3
    assert latest(labs, "me")[("a", "children")].value is False
    assert latest(labs, "friend")[("a", "children")].value is True


def test_score_fields_by_hand() -> None:
    gold = {("a", "children"): True, ("b", "children"): False, ("c", "children"): True,
            ("d", "children"): False}  # fmt: skip
    pred = {("a", "children"): True, ("b", "children"): True, ("c", "children"): False}
    s = {x.field: x for x in score_fields(gold, pred)}["children"]
    assert (s.tp, s.fp, s.fn, s.tn) == (1, 1, 1, 1)
    assert s.sensitivity == 0.5 and s.specificity == 0.5 and s.f1 == 0.5
