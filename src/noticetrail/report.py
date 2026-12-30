"""Before/after comparison of two snapshots on the same apps, written as Markdown."""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .extract import FIELD_NAMES, policy_fields
from .registry import App
from .stats import (
    MIN_YOUDEN_SUM,
    benjamini_hochberg,
    corrected_prevalence,
    mcnemar_exact,
    wilson,
)


@dataclass
class FieldRow:
    field: str
    before: int
    after: int
    added: int
    dropped: int
    p_value: float
    q_value: float = math.nan
    corrected_after: str = ""


def paired_panel(apps: list[App], before: dict[str, str], after: dict[str, str]) -> list[App]:
    """One app per policy group, non-government, with a policy in both snapshots."""
    seen: set[str] = set()
    out = []
    for a in apps:
        if a.sector == "government" or a.policy_group in seen:
            continue
        if a.app_id in before and a.app_id in after:
            seen.add(a.policy_group)
            out.append(a)
    return out


def compare(
    conn: sqlite3.Connection,
    apps: list[App],
    before: dict[str, str],
    after: dict[str, str],
    fp: str,
    metrics: dict[str, dict[str, int]] | None = None,
) -> tuple[list[App], list[FieldRow]]:
    panel = paired_panel(apps, before, after)
    b = {a.app_id: policy_fields(conn, before[a.app_id], fp) for a in panel}
    f = {a.app_id: policy_fields(conn, after[a.app_id], fp) for a in panel}
    rows = []
    for name in FIELD_NAMES:
        xb = [b[a.app_id][name].present for a in panel]
        xa = [f[a.app_id][name].present for a in panel]
        ch = mcnemar_exact(xb, xa)
        row = FieldRow(name, sum(xb), sum(xa), ch.added, ch.dropped, ch.p_value)
        if metrics and name in metrics:
            m = metrics[name]
            truth = [True] * (m["tp"] + m["fn"]) + [False] * (m["fp"] + m["tn"])
            pred = [True] * m["tp"] + [False] * m["fn"] + [True] * m["fp"] + [False] * m["tn"]
            c = corrected_prevalence(xa, truth, pred) if panel else None
            if c is not None and c.corrected is not None:
                e = c.corrected
                row.corrected_after = f"{e.value:.0%} [{e.low:.0%}, {e.high:.0%}]"
            elif c is not None:
                row.corrected_after = f"raw only ({c.reason})"
        rows.append(row)
    q = benjamini_hochberg([r.p_value for r in rows])
    for r, qv in zip(rows, q, strict=True):
        r.q_value = float(qv)
    return panel, rows


def _pct(k: int, n: int) -> str:
    e = wilson(k, n)
    return f"{k}/{n} ({e.value:.0%}, {e.low:.0%}–{e.high:.0%})" if n else "–"


def render(
    panel: list[App],
    rows: list[FieldRow],
    title: str,
    before_label: str,
    after_label: str,
    coverage: dict[str, int],
    fp: str,
    model: str,
    unchanged: int | None = None,
    policy_changed: int | None = None,
) -> str:
    n = len(panel)
    lines = [
        f"# {title}",
        "",
        f"Apps with a readable policy in both snapshots: **{n}** (one app per shared "
        "policy; government apps excluded). Before: "
        f"{before_label}. After: {after_label}.",
        "",
    ]
    if unchanged is not None:
        lines += [
            f"Policy text identical after normalisation: **{_pct(unchanged, n)}**. A "
            "difference can also come from fetching (archive copy vs live page, plain "
            "request vs browser), so a changed text is a candidate change, not a "
            "confirmed one.",
            "",
        ]
    if policy_changed is not None:
        lines += [
            f"Changed in sentences about data practices: **{_pct(policy_changed, n)}**. The "
            "rest of the differences are page chrome (menus, banners, tickers) or cosmetic. "
            "This filter misses edits with no data word in the changed line and can count "
            "a footer that carries an email address; treat it as a screen, not a count of "
            "edits.",
            "",
        ]
    lines += [
        "These are facts about what the policy texts say, extracted by a local model "
        f"(`{model}`, fingerprint `{fp}`) and backed by verified quotes. They are not "
        "statements about compliance; the notice rules apply from 13 May 2027.",
        "",
        "**A quote can be real and still not support its field.** The model has taken "
        '"These Terms are governed by the laws of India" as data sent '
        "abroad. So *Added* and *Dropped* point to passages worth reading; they are not "
        "findings. Only `mentions_dpdp` is decided by the words themselves.",
        "",
        "| Field | Before | After | Added | Dropped | p (exact McNemar) | q (BH) |"
        + (" Corrected after |" if any(r.corrected_after for r in rows) else ""),
        "|---|---|---|---|---|---|---|" + ("---|" if any(r.corrected_after for r in rows) else ""),
    ]
    for r in rows:
        line = (
            f"| `{r.field}` | {_pct(r.before, n)} | {_pct(r.after, n)} | {r.added} | "
            f"{r.dropped} | {r.p_value:.3g} | {r.q_value:.3g} |"
        )
        if any(x.corrected_after for x in rows):
            line += f" {r.corrected_after or '–'} |"
        lines.append(line)
    lines += [
        "",
        "## Coverage",
        "",
        *(f"- {k}: {v}" for k, v in coverage.items()),
        "",
        "## How to read this",
        "",
        "- Shares carry 95% Wilson intervals. With this many apps, differences of a few "
        "points are within noise.",
        "- *Added* and *Dropped* count apps whose policy gained or lost the field between "
        "the two snapshots. The p-value tests whether additions and drops are equally "
        "likely; q adjusts for testing all fields at once.",
        "- The extractor makes mistakes. Until its error rates are measured on hand-labelled "
        "policies, the shares above are raw. With measured rates, a corrected share is shown "
        f"where sensitivity + specificity >= {MIN_YOUDEN_SUM}.",
        "- The before snapshot comes from the Internet Archive, the after snapshot from the "
        "live sites; apps blocked live or missing from the Archive drop out.",
    ]
    return "\n".join(lines) + "\n"


def load_metrics(path: Path, fp: str) -> dict[str, dict[str, int]] | None:
    """Error rates from `label score`, only if measured under this extractor fingerprint:
    rates from another prompt or model would correct the shares with the wrong numbers."""
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("fingerprint") != fp:
        return None
    data: dict[str, dict[str, int]] = raw["fields"]
    return data
