"""Human labels for the Group B fields: the sample, the label file, and scoring.

Labels are made by a person reading the policy, never by the extractor. Every positive
label carries a quote, checked against the policy text like the extractor's quotes."""

from __future__ import annotations

import csv
import datetime as dt
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .extract import FIELD_NAMES, evidence_ok
from .registry import App

LABEL_COLUMNS = ("app_id", "version_hash", "field", "value", "quote", "labeller", "labelled_at")


def draw_sample(
    apps: list[App], with_policy: set[str], n_dev: int = 10, n_test: int = 30, seed: int = 2026
) -> list[tuple[str, str]]:
    """(app_id, split) pairs: one app per policy group, spread over sectors round-robin
    in a seeded random order, the first `n_dev` for codebook work, the rest held out."""
    rng = random.Random(seed)
    by_sector: dict[str, list[str]] = defaultdict(list)
    seen_groups: set[str] = set()
    for a in sorted(apps, key=lambda a: a.app_id):
        if (
            a.app_id in with_policy
            and a.sector != "government"
            and a.policy_group not in seen_groups
        ):
            seen_groups.add(a.policy_group)
            by_sector[a.sector].append(a.app_id)
    for ids in by_sector.values():
        rng.shuffle(ids)
    sectors = sorted(by_sector)
    rng.shuffle(sectors)
    order: list[str] = []
    while len(order) < n_dev + n_test and any(by_sector.values()):
        for s in sectors:
            if by_sector[s] and len(order) < n_dev + n_test:
                order.append(by_sector[s].pop())
    return [(a, "dev" if i < n_dev else "test") for i, a in enumerate(order)]


@dataclass(frozen=True)
class Label:
    app_id: str
    version_hash: str
    field: str
    value: bool
    quote: str
    labeller: str
    labelled_at: str


def read_labels(path: Path) -> list[Label]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return [
            Label(
                r["app_id"],
                r["version_hash"],
                r["field"],
                r["value"] == "1",
                r["quote"],
                r["labeller"],
                r["labelled_at"],
            )
            for r in csv.DictReader(f)
        ]


def append_label(path: Path, label: Label) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(LABEL_COLUMNS)
        w.writerow(
            [label.app_id, label.version_hash, label.field, int(label.value), label.quote,
             label.labeller, label.labelled_at]
        )  # fmt: skip


def make_label(
    app_id: str, version_hash: str, field: str, value: bool, quote: str, labeller: str,
    policy_text: str,
) -> Label:  # fmt: skip
    if field not in FIELD_NAMES:
        raise ValueError(f"unknown field {field!r}")
    if value and not evidence_ok(quote, policy_text):
        raise ValueError("the quote is not in the policy text (copy it exactly)")
    now = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    return Label(app_id, version_hash, field, value, quote if value else "", labeller, now)


def latest(labels: list[Label], labeller: str | None = None) -> dict[tuple[str, str], Label]:
    """The last label per (app, field), so a corrected label replaces the earlier one."""
    out: dict[tuple[str, str], Label] = {}
    for lab in labels:
        if labeller is None or lab.labeller == labeller:
            out[(lab.app_id, lab.field)] = lab
    return out


@dataclass(frozen=True)
class FieldScore:
    field: str
    n: int
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def sensitivity(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")

    @property
    def specificity(self) -> float:
        return self.tn / (self.tn + self.fp) if self.tn + self.fp else float("nan")

    @property
    def f1(self) -> float:
        d = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / d if d else float("nan")


def score_fields(
    gold: dict[tuple[str, str], bool], pred: dict[tuple[str, str], bool]
) -> list[FieldScore]:
    """Policy-level confusion counts per field over the (app, field) pairs in `gold`."""
    out = []
    for field in FIELD_NAMES:
        keys = [k for k in gold if k[1] == field]
        tp = sum(gold[k] and pred.get(k, False) for k in keys)
        fp = sum(not gold[k] and pred.get(k, False) for k in keys)
        fn = sum(gold[k] and not pred.get(k, False) for k in keys)
        out.append(FieldScore(field, len(keys), tp, fp, fn, len(keys) - tp - fp - fn))
    return out
