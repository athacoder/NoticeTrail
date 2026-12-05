"""Shared pieces for the fine-tuning comparison: the frozen split, segments, and scoring.

Every method is scored with the same functions on the same policies, so numbers are
comparable. Intervals resample policies, not segments: segments from one policy are not
independent.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from noticetrail import opp115

ROOT = Path(__file__).resolve().parent.parent
ZIP = ROOT / "data" / "external" / "opp115" / "OPP-115_v1_0.zip"
SPLITS = Path(__file__).resolve().parent / "splits.json"
RUNS = Path(__file__).resolve().parent / "runs"
CATEGORIES = opp115.CATEGORIES


def load_splits() -> dict[str, list[str]]:
    return json.loads(SPLITS.read_text())["policies"]


def segments(policies: dict[str, list[opp115.Segment]], ids: list[str]) -> list[opp115.Segment]:
    return [s for p in ids for s in policies[p] if s.text]


def _counts(gold: list[frozenset[str]], pred: list[frozenset[str]]) -> np.ndarray:
    """Per-segment (tp, fp, fn) for each category: shape (segments, categories, 3)."""
    out = np.zeros((len(gold), len(CATEGORIES), 3), dtype=np.int32)
    for i, (g, p) in enumerate(zip(gold, pred, strict=True)):
        for j, c in enumerate(CATEGORIES):
            out[i, j] = (c in g and c in p, c not in g and c in p, c in g and c not in p)
    return out


def _macro_from_totals(t: np.ndarray) -> float:
    tp, fp, fn = t[..., 0], t[..., 1], t[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    return float(f1.mean(axis=-1)) if f1.ndim == 1 else f1.mean(axis=-1)


def macro_f1(gold: list[frozenset[str]], pred: list[frozenset[str]]) -> float:
    """Mean of per-category F1; same definition as `categorize.score`."""
    return _macro_from_totals(_counts(gold, pred).sum(axis=0))


def per_category_f1(gold: list[frozenset[str]], pred: list[frozenset[str]]) -> dict[str, float]:
    t = _counts(gold, pred).sum(axis=0)
    tp, fp, fn = t[:, 0], t[:, 1], t[:, 2]
    return {
        c: float(2 * tp[j] / (2 * tp[j] + fp[j] + fn[j])) if 2 * tp[j] + fp[j] + fn[j] else 0.0
        for j, c in enumerate(CATEGORIES)
    }


def policy_bootstrap(
    policy_of: list[str],
    gold: list[frozenset[str]],
    pred: list[frozenset[str]],
    n: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """95% percentile interval for macro F1, resampling policies with replacement."""
    counts = _counts(gold, pred)
    ids = sorted(set(policy_of))
    per_policy = np.stack(
        [counts[[i for i, p in enumerate(policy_of) if p == pid]].sum(axis=0) for pid in ids]
    )
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(n, len(ids)))
    totals = per_policy[draws].sum(axis=1)
    stats = _macro_from_totals(totals)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def to_sets(probs: np.ndarray, threshold: float) -> list[frozenset[str]]:
    return [
        frozenset(c for c, p in zip(CATEGORIES, row, strict=True) if p >= threshold)
        for row in probs
    ]


def best_threshold(gold: list[frozenset[str]], probs: np.ndarray) -> tuple[float, float]:
    """One global threshold, chosen on dev: (threshold, dev macro F1)."""
    grid = [round(float(t), 2) for t in np.arange(0.05, 0.96, 0.05)]
    scores = [macro_f1(gold, to_sets(probs, t)) for t in grid]
    i = int(np.argmax(scores))
    return grid[i], scores[i]


def summary(policy_of: list[str], gold: list[frozenset[str]], pred: list[frozenset[str]]) -> dict:
    lo, hi = policy_bootstrap(policy_of, gold, pred)
    per = per_category_f1(gold, pred)
    keep = [c for c in CATEGORIES if c != "Do Not Track"]
    return {
        "policies": len(set(policy_of)),
        "segments": len(gold),
        "macro_f1": round(macro_f1(gold, pred), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "macro_f1_without_do_not_track": round(sum(per[c] for c in keep) / len(keep), 4),
        "per_category_f1": {c: round(v, 4) for c, v in per.items()},
    }
