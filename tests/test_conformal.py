"""Split conformal intervals (brief T3.3)."""

from __future__ import annotations

import numpy as np
import pytest

from ber.conformal import conformal_quantile, fit_split_conformal


def test_conformal_quantile_is_the_finite_sample_order_statistic() -> None:
    scores = np.arange(1.0, 10.0)  # 9 scores
    # ceil((9 + 1) * 0.8) = 8 -> 8th smallest
    assert conformal_quantile(scores, 0.8) == 8.0
    # ceil(10 * 0.95) = 10 > 9 -> infinite interval
    assert conformal_quantile(scores, 0.95) == np.inf


@pytest.mark.parametrize("mode", ["absolute", "scaled"])
def test_coverage_holds_on_exchangeable_data(mode: str) -> None:
    rng = np.random.default_rng(0)
    pred = rng.uniform(50, 400, 40_000)
    y = pred + rng.normal(0, 1, pred.size) * 0.2 * pred  # error grows with the level
    cal, test = slice(0, 20_000), slice(20_000, None)
    cp = fit_split_conformal(y[cal], pred[cal], levels=(0.8, 0.9), mode=mode)
    for level in (0.8, 0.9):
        lo, hi = cp.interval(pred[test], level)
        cov = np.mean((y[test] >= lo) & (y[test] <= hi))
        assert cov == pytest.approx(level, abs=0.015)


def test_scaled_intervals_widen_with_the_prediction() -> None:
    rng = np.random.default_rng(1)
    pred = rng.uniform(50, 400, 5000)
    y = pred * (1 + rng.normal(0, 0.2, pred.size))
    cp = fit_split_conformal(y, pred, levels=(0.9,), mode="scaled")
    lo, hi = cp.interval(np.array([50.0, 400.0]), 0.9)
    widths = hi - lo
    assert widths[1] > 4 * widths[0]


def test_unknown_mode_rejected() -> None:
    with pytest.raises(ValueError):
        fit_split_conformal(np.ones(3), np.ones(3), levels=(0.9,), mode="nope")
