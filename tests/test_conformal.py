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


def test_binned_calibration_tracks_a_proportional_bias() -> None:
    from ber.conformal import binned_calibration, binned_lookup

    rng = np.random.default_rng(0)
    pred = rng.uniform(20, 400, 20000)
    # Truth sits 25% below the prediction, with noise that grows with the prediction.
    resid = -0.25 * pred + rng.normal(0, 1, pred.size) * 0.1 * pred
    bins = binned_calibration(pred, resid, (0.8, 0.9), n_bins=10, grid=101)
    assert len(bins) == 10
    assert [b["upper"] for b in bins][-1] == float("inf")
    low, high = binned_lookup(bins, 30.0), binned_lookup(bins, 390.0)
    assert low["shift"] == pytest.approx(-0.25 * 30, abs=4)
    assert high["shift"] == pytest.approx(-0.25 * 390, abs=15)
    assert high["q"]["0.9"] > low["q"]["0.9"]
    assert len(low["residual_quantiles"]) == 101
    # Each bin covers about 90% of fresh data from the same process.
    p2 = rng.uniform(20, 400, 20000)
    r2 = -0.25 * p2 + rng.normal(0, 1, p2.size) * 0.1 * p2
    hits = [
        abs(r - binned_lookup(bins, p)["shift"]) <= binned_lookup(bins, p)["q"]["0.9"]
        for p, r in zip(p2[:3000], r2[:3000], strict=True)
    ]
    assert np.mean(hits) == pytest.approx(0.9, abs=0.03)


def test_binned_calibration_uses_fewer_bins_for_small_samples() -> None:
    from ber.conformal import binned_calibration

    rng = np.random.default_rng(1)
    pred = rng.uniform(0, 100, 1200)
    bins = binned_calibration(pred, rng.normal(0, 5, 1200), (0.9,), n_bins=10, min_rows=500)
    assert len(bins) == 2
    assert all(b["n"] >= 500 for b in bins)


def test_range_ends_follow_skewed_errors_and_stay_above_zero() -> None:
    from ber.conformal import binned_calibration, range_ends

    rng = np.random.default_rng(2)
    pred = rng.uniform(100, 700, 20000)
    # Truth is a positive, right-skewed multiple of the prediction, like old homes.
    truth = pred * rng.lognormal(-0.3, 0.5, pred.size)
    (cal,) = binned_calibration(pred, truth - pred, (0.9,), n_bins=1)
    p2 = rng.uniform(100, 700, 5000)
    t2 = p2 * rng.lognormal(-0.3, 0.5, p2.size)
    ends = np.array([range_ends(cal, p, "0.9") for p in p2])
    assert ends[:, 0].min() > 0
    assert (t2 < ends[:, 0]).mean() == pytest.approx(0.05, abs=0.01)
    assert (t2 > ends[:, 1]).mean() == pytest.approx(0.05, abs=0.01)
    symmetric = {k: v for k, v in cal.items() if k != "ends"}
    assert range_ends(symmetric, 100.0, "0.9")[0] < 0


def test_range_ends_are_offsets_for_low_predictions() -> None:
    from ber.conformal import binned_calibration, range_ends

    rng = np.random.default_rng(3)
    pred = rng.uniform(-1, 40, 2000)
    (cal,) = binned_calibration(pred, rng.normal(0, 5, 2000), (0.9,), n_bins=1)
    assert not cal["ends"]["0.9"]["scaled"]
    lo, hi = range_ends(cal, 0.0, "0.9")
    assert lo == pytest.approx(-8.2, abs=0.8)
    assert hi == pytest.approx(8.2, abs=0.8)
