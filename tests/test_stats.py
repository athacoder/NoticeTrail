from __future__ import annotations

import math

import numpy as np
import pytest

from noticetrail import stats


def test_wilson_matches_textbook_values() -> None:
    e = stats.wilson(50, 100)
    assert e.value == 0.5
    assert e.low == pytest.approx(0.4038, abs=1e-4)
    assert e.high == pytest.approx(0.5962, abs=1e-4)
    assert math.isnan(stats.wilson(0, 0).value)


def test_rogan_gladen_undoes_known_error() -> None:
    p_obs = 0.3 * 0.9 + 0.7 * 0.05  # true 30%, sensitivity 0.9, specificity 0.95
    assert stats.rogan_gladen(p_obs, 0.9, 0.95) == pytest.approx(0.3)
    assert stats.rogan_gladen(0.42, 1.0, 1.0) == pytest.approx(0.42)
    assert stats.rogan_gladen(0.01, 0.9, 0.95) == 0.0  # clipped
    assert math.isnan(stats.rogan_gladen(0.5, 0.5, 0.5))


def test_mcnemar_counts_and_exact_p() -> None:
    before = [0] * 8 + [1] * 2 + [1] * 30 + [0] * 60
    after = [1] * 8 + [0] * 2 + [1] * 30 + [0] * 60
    r = stats.mcnemar_exact(before, after)
    assert (r.added, r.dropped, r.n) == (8, 2, 100)
    assert r.p_value == pytest.approx(0.109375)  # 2 * P(X <= 2), X ~ Bin(10, 0.5)
    assert stats.mcnemar_exact([1, 0], [1, 0]).p_value == 1.0


def test_benjamini_hochberg_by_hand() -> None:
    adj = stats.benjamini_hochberg([0.01, 0.04, 0.03, 0.2])
    assert adj == pytest.approx([0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.2])


def test_kappa_by_hand() -> None:
    assert stats.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    assert stats.cohen_kappa([1, 0, 1], [1, 0, 1]) == 1.0
    assert math.isnan(stats.cohen_kappa([1, 1], [1, 1]))
    k = stats.kappa_interval([1, 1, 0, 0] * 10, [1, 0, 0, 0] * 10, n_boot=300)
    assert k.low < 0.5 < k.high


def test_bad_inputs_raise() -> None:
    with pytest.raises(ValueError):
        stats.mcnemar_exact([1, 0], [1])
    with pytest.raises(ValueError):
        stats.sens_spec([2, 0], [1, 0])


def test_correction_refused_for_a_weak_extractor() -> None:
    truth = [1] * 20 + [0] * 20
    pred = [1] * 12 + [0] * 8 + [1] * 8 + [0] * 12  # se 0.6, sp 0.6
    r = stats.corrected_prevalence([1, 0] * 50, truth, pred)
    assert r.corrected is None and "1.5" in r.reason


def test_corrected_interval_covers_truth_about_95_percent() -> None:
    """Simulated panels with a known prevalence and a known extractor error rate."""
    rng = np.random.default_rng(7)
    true_p, se, sp, n_panel, n_lab, sims = 0.3, 0.9, 0.95, 150, 60, 200
    covered = 0
    for s in range(sims):
        z = rng.random(n_panel) < true_p
        panel = np.where(z, rng.random(n_panel) < se, rng.random(n_panel) > sp)
        t = rng.random(n_lab) < 0.5
        pred = np.where(t, rng.random(n_lab) < se, rng.random(n_lab) > sp)
        r = stats.corrected_prevalence(panel, t, pred, n_boot=400, seed=s)
        assert r.corrected is not None
        covered += r.corrected.low <= true_p <= r.corrected.high
    assert covered / sims >= 0.9
