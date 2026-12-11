"""Metrics and bootstrap (brief section 6)."""

import numpy as np
import polars as pl
import pytest

from ber.metrics import band_metrics, block_bootstrap_ci, regression_metrics


def test_regression_metrics_perfect_and_constant() -> None:
    y = np.array([1.0, 2.0, 3.0])
    assert regression_metrics(y, y) == {"mae": 0.0, "rmse": 0.0, "r2": 1.0}
    m = regression_metrics(y, np.array([2.0, 2.0, 2.0]))
    assert m["mae"] == pytest.approx(2 / 3) and m["r2"] == pytest.approx(0.0)


def test_band_metrics_within_one_uses_band_order() -> None:
    truth = ["A", "B", "C", "G"]
    pred = ["A", "C", "C", "E"]
    m = band_metrics(truth, pred)
    assert m["within_one"] == 0.75  # G->E is two bands off
    assert 0 < m["macro_f1"] < 1 and 0 < m["balanced_accuracy"] < 1


def test_block_bootstrap_ci_brackets_the_estimate() -> None:
    rng = np.random.default_rng(0)
    df = pl.DataFrame({"block": np.repeat(np.arange(24), 50), "err": rng.normal(10, 2, 1200)})
    lo, hi = block_bootstrap_ci(df, lambda d: float(d["err"].abs().mean()), "block", n=200)
    est = float(df["err"].abs().mean())
    assert lo < est < hi and hi - lo < 1.0
