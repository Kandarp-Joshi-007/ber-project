"""Split conformal intervals (T3.3)."""

from datetime import date

import numpy as np
import polars as pl
import pytest

from ber.conformal import conformal_quantile, coverage, rolling_mondrian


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


def _stream(seed: int = 0) -> pl.DataFrame:
    """12 months of residuals; from month 7 one group shifts down by 30 (a method change)."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(1, 13):
        for g in ("old", "new"):
            if g == "new" and m < 7:
                continue
            shift = -30.0 if g == "new" else 0.0
            r = rng.normal(shift, 10, 2000)
            rows.append(pl.DataFrame({"month": [date(2025, m, 1)] * r.size, "grp": g, "resid": r}))
    return pl.concat(rows)


def test_rolling_mondrian_tracks_a_shift_and_never_looks_ahead() -> None:
    s = _stream()
    out = rolling_mondrian(s, s, level=0.9, window_months=3, group="grp", min_rows=500)
    assert out.height == s.height
    late_new = out.filter((pl.col("grp") == "new") & (pl.col("month") >= date(2025, 9, 1)))
    cov = ((late_new["resid"] >= late_new["lo"]) & (late_new["resid"] <= late_new["hi"])).mean()
    assert cov == pytest.approx(0.9, abs=0.02)
    # the first month has no history: interval is infinite
    first = out.filter(pl.col("month") == date(2025, 1, 1))
    assert np.isinf(first["hi"].to_numpy()).all()


def test_rolling_mondrian_falls_back_to_all_groups_when_a_group_is_thin() -> None:
    s = _stream()
    out = rolling_mondrian(s, s, level=0.9, window_months=3, group="grp", min_rows=500)
    # month 7 is the first "new" month: no new rows in its window, so it uses the pooled one
    m7 = out.filter((pl.col("month") == date(2025, 7, 1)) & (pl.col("grp") == "new"))
    assert m7["fallback"].all()
    m8 = out.filter((pl.col("month") == date(2025, 8, 1)) & (pl.col("grp") == "new"))
    assert not m8["fallback"].any()


def test_static_shift_is_zero_without_bias_correction() -> None:
    s = _stream()
    out = rolling_mondrian(s, s, 0.9, 3, "grp", 500, bias_shift=False)
    assert (out["shift"] == 0.0).all()
