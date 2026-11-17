"""Statistics behind every published number. Pure: arrays in, numbers out."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

# Below this, sensitivity + specificity - 1 is so small that the correction amplifies noise
# more than it removes bias; such fields are reported raw only.
MIN_YOUDEN_SUM = 1.5


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float


def _bools(x: ArrayLike) -> NDArray[np.bool_]:
    a = np.asarray(x)
    if a.dtype != np.bool_:
        if not np.isin(a, (0, 1)).all():
            raise ValueError("expected booleans or 0/1 values")
        a = a.astype(bool)
    return a


def wilson(k: int, n: int, confidence: float = 0.95) -> Estimate:
    """Share k/n with a Wilson score interval."""
    if n == 0:
        return Estimate(math.nan, math.nan, math.nan)
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=confidence, method="wilson")
    return Estimate(k / n, float(ci.low), float(ci.high))


def rogan_gladen(p_obs: float, sensitivity: float, specificity: float) -> float:
    """True prevalence from an apparent one, given the classifier's error rates; clipped
    to [0, 1]. NaN when sensitivity + specificity <= 1 (the test carries no information)."""
    j = sensitivity + specificity - 1
    if j <= 0:
        return math.nan
    return min(1.0, max(0.0, (p_obs + specificity - 1) / j))


def sens_spec(truth: ArrayLike, pred: ArrayLike) -> tuple[float, float]:
    t, p = _bools(truth), _bools(pred)
    pos, neg = t.sum(), (~t).sum()
    se = float((p & t).sum() / pos) if pos else math.nan
    sp = float((~p & ~t).sum() / neg) if neg else math.nan
    return se, sp


@dataclass(frozen=True)
class Corrected:
    raw: Estimate  # apparent share with a Wilson interval
    corrected: Estimate | None  # None when the correction is not reliable
    sensitivity: float
    specificity: float
    reason: str = ""  # why `corrected` is None
    unusable_draws: float = 0.0  # share of bootstrap draws with no positives or negatives


def corrected_prevalence(
    panel: ArrayLike,
    truth: ArrayLike,
    pred: ArrayLike,
    n_boot: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Corrected:
    """Rogan-Gladen corrected share of `panel` (the extractor's outputs on the panel), with
    a percentile bootstrap that resamples both the panel and the labelled test set
    (`truth` vs `pred`), so uncertainty in the error rates is part of the interval."""
    y = _bools(panel)
    t, p = _bools(truth), _bools(pred)
    if len(t) != len(p):
        raise ValueError("truth and pred differ in length")
    raw = wilson(int(y.sum()), len(y), confidence)
    se, sp = sens_spec(t, p)
    if math.isnan(se) or math.isnan(sp):
        return Corrected(raw, None, se, sp, "labelled set lacks positives or negatives")
    if se + sp < MIN_YOUDEN_SUM:
        return Corrected(raw, None, se, sp, f"sensitivity + specificity < {MIN_YOUDEN_SUM}")

    rng = np.random.default_rng(seed)
    p_obs = y[rng.integers(0, len(y), (n_boot, len(y)))].mean(axis=1)
    idx = rng.integers(0, len(t), (n_boot, len(t)))
    tb, pb = t[idx], p[idx]
    pos, neg = tb.sum(axis=1), (~tb).sum(axis=1)
    usable = (pos > 0) & (neg > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        se_b = (pb & tb).sum(axis=1) / pos
        sp_b = (~pb & ~tb).sum(axis=1) / neg
        j = se_b + sp_b - 1
        est = np.clip((p_obs + sp_b - 1) / j, 0.0, 1.0)
    usable &= j > 0
    draws = est[usable]
    alpha = (1 - confidence) / 2
    point = rogan_gladen(raw.value, se, sp)
    lo, hi = np.quantile(draws, [alpha, 1 - alpha]) if len(draws) else (math.nan, math.nan)
    return Corrected(
        raw,
        Estimate(point, float(lo), float(hi)),
        se,
        sp,
        unusable_draws=float(1 - usable.mean()),
    )


@dataclass(frozen=True)
class PairedChange:
    added: int  # false before, true after
    dropped: int  # true before, false after
    n: int  # apps present in both
    p_value: float


def mcnemar_exact(before: ArrayLike, after: ArrayLike) -> PairedChange:
    """Exact McNemar test: a two-sided binomial test on the discordant pairs."""
    b, a = _bools(before), _bools(after)
    if len(b) != len(a):
        raise ValueError("before and after must cover the same apps")
    added, dropped = int((~b & a).sum()), int((b & ~a).sum())
    discordant = added + dropped
    p = stats.binomtest(added, discordant, 0.5).pvalue if discordant else 1.0
    return PairedChange(added, dropped, len(b), float(p))


def benjamini_hochberg(p_values: ArrayLike) -> NDArray[np.float64]:
    """Adjusted p-values controlling the false discovery rate across fields."""
    p = np.asarray(p_values, dtype=float)
    if p.size == 0:
        return p
    return np.asarray(stats.false_discovery_control(p, method="bh"), dtype=float)


def cohen_kappa(a: ArrayLike, b: ArrayLike) -> float:
    x, y = _bools(a), _bools(b)
    if len(x) != len(y) or len(x) == 0:
        raise ValueError("need two equal-length, non-empty label vectors")
    po = float((x == y).mean())
    pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
    if pe == 1.0:
        return math.nan  # both labellers gave one constant label: kappa is undefined
    return (po - pe) / (1 - pe)


def kappa_interval(
    a: ArrayLike, b: ArrayLike, n_boot: int = 2000, confidence: float = 0.95, seed: int = 0
) -> Estimate:
    """Cohen's kappa with a percentile bootstrap over the labelled items."""
    x, y = _bools(a), _bools(b)
    k = cohen_kappa(x, y)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        v = cohen_kappa(x[i], y[i])
        if not math.isnan(v):
            draws.append(v)
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(draws, [alpha, 1 - alpha]) if draws else (math.nan, math.nan)
    return Estimate(k, float(lo), float(hi))
