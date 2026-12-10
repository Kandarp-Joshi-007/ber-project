"""Regression, band and interval metrics plus the month-block bootstrap (brief section 6)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from ber.metrics import (
    BAND_ORDER,
    band_metrics,
    block_bootstrap_ci,
    confusion,
    interval_metrics,
    regression_metrics,
)


def test_regression_metrics_known_values() -> None:
    y = np.array([100.0, 200.0, 300.0])
    p = np.array([110.0, 190.0, 330.0])
    m = regression_metrics(y, p)
    assert m["mae"] == pytest.approx(50 / 3)
    assert m["rmse"] == pytest.approx(np.sqrt((100 + 100 + 900) / 3))
    assert m["r2"] == pytest.approx(1 - 1100 / 20000)


def test_confusion_uses_fixed_band_order_and_ignores_unknown_labels() -> None:
    cm = confusion(np.array(["A", "B", "B", "G"]), np.array(["A", "C", "B", "G"]))
    assert cm.shape == (len(BAND_ORDER), len(BAND_ORDER))
    a, b, c, g = (BAND_ORDER.index(x) for x in "ABCG")
    assert cm[a, a] == 1 and cm[b, c] == 1 and cm[b, b] == 1 and cm[g, g] == 1
    assert cm.sum() == 4


def test_band_metrics_perfect_and_off_by_one() -> None:
    truth = np.array(["A", "B", "C", "D"])
    perfect = band_metrics(confusion(truth, truth))
    assert perfect["accuracy"] == 1.0
    assert perfect["macro_f1"] == 1.0
    assert perfect["balanced_accuracy"] == 1.0
    shifted = band_metrics(confusion(truth, np.array(["B", "C", "D", "E"])))
    assert shifted["accuracy"] == 0.0
    assert shifted["within_one"] == 1.0


def test_macro_f1_averages_only_bands_present_in_truth_or_prediction() -> None:
    # Only A and B occur; absent bands must not drag the average down to 2/8.
    truth = np.array(["A", "A", "B", "B"])
    m = band_metrics(confusion(truth, truth))
    assert m["macro_f1"] == 1.0


def test_interval_metrics() -> None:
    y = np.array([1.0, 5.0, 10.0])
    lo = np.array([0.0, 6.0, 9.0])
    hi = np.array([2.0, 8.0, 11.0])
    m = interval_metrics(y, lo, hi)
    assert m["coverage"] == pytest.approx(2 / 3)
    assert m["mean_width"] == pytest.approx(2.0)


def test_block_bootstrap_ci_brackets_point_estimate_and_is_seeded() -> None:
    rng = np.random.default_rng(0)
    n = 6000
    months = np.array([date(2025, 1 + i % 12, 1) for i in range(n)])
    y = rng.normal(150, 50, n)
    p = y + rng.normal(0, 20, n)
    pt = regression_metrics(y, p)["mae"]
    ci1 = block_bootstrap_ci(y, p, months, n_boot=200, seed=1)
    ci2 = block_bootstrap_ci(y, p, months, n_boot=200, seed=1)
    assert ci1 == ci2
    lo, hi = ci1["mae"]
    assert lo < pt < hi
    assert hi - lo < 2.0


def test_block_bootstrap_includes_band_metrics_when_bands_given() -> None:
    months = np.array([date(2025, 1 + i % 6, 1) for i in range(600)])
    y = np.linspace(20, 400, 600)
    truth = np.where(y <= 150, "B", "D")
    ci = block_bootstrap_ci(y, y, months, n_boot=50, seed=0, true_band=truth, pred_band=truth)
    assert ci["macro_f1"] == (1.0, 1.0)
