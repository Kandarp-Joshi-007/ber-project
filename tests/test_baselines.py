"""Baselines (T3.1)."""

import polars as pl

from ber.baselines import GroupMedian, decade


def test_decade() -> None:
    df = pl.DataFrame({"year_of_construction": [1899, 1900, 2009]})
    assert df.select(decade())["decade"].to_list() == [1890, 1900, 2000]


def test_group_median_falls_back_to_global() -> None:
    train = pl.DataFrame({"g": ["a", "a", "a", "b"], "berrating": [100.0, 110.0, 120.0, 300.0]})
    m = GroupMedian(["g"]).fit(train)
    test = pl.DataFrame({"g": ["a", "b", "c"]})
    assert m.predict(test).to_list() == [110.0, 300.0, m.global_median]
    assert m.global_median == 115.0


def test_global_median_with_no_groups() -> None:
    train = pl.DataFrame({"berrating": [1.0, 2.0, 3.0]})
    assert GroupMedian([]).fit(train).predict(pl.DataFrame({"x": [0, 0]})).to_list() == [2.0, 2.0]
