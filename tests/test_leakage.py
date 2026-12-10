"""Single-feature leakage screen (T1.4, brief trap 1)."""

import numpy as np
import polars as pl

from ber.leakage import single_feature_r2


def test_screen_flags_a_copy_of_the_target_and_not_noise() -> None:
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.normal(200, 50, n)
    df = pl.DataFrame(
        {
            "berrating": y,
            "leaky": y * 0.5 + rng.normal(0, 1, n),
            "noise": rng.normal(0, 1, n),
            "cat": rng.choice(["a", "b"], n),
            "empty": [None] * n,
        },
        schema_overrides={"empty": pl.Float64},
    )
    train, val = df[: n // 2], df[n // 2 :]
    res = single_feature_r2(train, val, target="berrating")
    assert res["column"][0] == "leaky"
    assert res["r2_val"][0] > 0.9
    noise = res.filter(pl.col("column") == "noise")["r2_val"][0]
    assert noise < 0.05
    assert "berrating" not in res["column"].to_list()
    empty = res.filter(pl.col("column") == "empty")
    assert empty["r2_val"][0] == 0.0 and empty["corr2_val"][0] == 0.0


def test_corr2_ignores_a_mean_shift_between_periods() -> None:
    rng = np.random.default_rng(1)
    n = 4000
    cat = rng.choice(["a", "b"], n)
    y = np.where(cat == "a", 100.0, 200.0) + rng.normal(0, 10, n)
    y[n // 2 :] -= 150  # validation period is much lower on average
    df = pl.DataFrame({"berrating": y, "cat": cat})
    res = single_feature_r2(df[: n // 2], df[n // 2 :])
    assert res["r2_val"][0] < 0.5 < res["corr2_val"][0]


def test_render_lists_flagged_columns() -> None:
    from ber.leakage import render_leakage

    res = pl.DataFrame(
        {"column": ["a", "b"], "r2_val": [0.95, 0.1], "corr2_val": [0.95, 0.2], "groups": [3, 4]}
    )
    text = render_leakage(res, n_train=10, n_val=5)
    assert "Columns above 0.9: `a`" in text
