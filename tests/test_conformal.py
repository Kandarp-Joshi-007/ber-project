"""Split conformal intervals (T3.3)."""

import numpy as np
import pytest

from ber.conformal import conformal_quantile, coverage


def test_quantile_gives_nominal_coverage_on_exchangeable_data() -> None:
    rng = np.random.default_rng(0)
    cal = np.abs(rng.normal(0, 10, 5000))
    test = rng.normal(0, 10, 20000)
    q = conformal_quantile(cal, 0.9)
    cov = coverage(np.zeros_like(test), test, q)
    assert cov == pytest.approx(0.9, abs=0.01)


def test_quantile_uses_finite_sample_correction() -> None:
    cal = np.arange(1, 11, dtype=float)  # n = 10
    # ceil((n+1)*0.8)/n = 9/10 -> 9th smallest
    assert conformal_quantile(cal, 0.8) == 9.0


def test_too_few_points_for_level_is_infinite() -> None:
    assert conformal_quantile(np.array([1.0, 2.0]), 0.9) == float("inf")
