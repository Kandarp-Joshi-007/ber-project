"""Tier feature lists, the feature encoder and the baselines (brief T3.1, T3.2)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ber.baselines import GlobalMedian, GroupMedian, decade
from ber.features import FeatureEncoder
from ber.tiers import TIERS, tier_features


def test_tiers_are_cumulative_and_exclude_leaky_columns() -> None:
    t0, t1, t2 = (tier_features(t) for t in TIERS)
    assert set(t0) < set(t1) < set(t2)
    assert "countyname" in t0
    assert "mainspaceheatingfuel" in t1 and "mainspaceheatingfuel" not in t0
    for leaky in ("berrating", "energyrating", "co2rating", "dateofassessment", "fp_id"):
        assert leaky not in t2


def test_tier_feature_counts_match_the_approved_csv() -> None:
    assert [len(tier_features(t)) for t in TIERS] == [6, 16, 156]


def test_unknown_tier_rejected() -> None:
    with pytest.raises(ValueError):
        tier_features("T9")


def test_encoder_maps_categories_from_train_only() -> None:
    train = pl.DataFrame({"c": ["b", "a", None], "x": [1, 2, None]})
    test = pl.DataFrame({"c": ["a", "z", "b"], "x": [3, 4, 5]})
    enc = FeatureEncoder.fit(train, ["c", "x"])
    assert enc.categorical == ["c"]
    m = enc.transform(test)
    assert m.dtype == np.float32
    assert m.shape == (3, 2)
    assert m[0, 0] == 0.0  # "a" sorted first
    assert np.isnan(m[1, 0])  # unseen category -> missing
    assert m[2, 0] == 1.0
    assert list(m[:, 1]) == [3.0, 4.0, 5.0]


def test_encoder_treats_missing_pv_panel_count_as_zero() -> None:
    df = pl.DataFrame({"firstsolarpvnopanels": [None, 4.0]})
    enc = FeatureEncoder.fit(df, ["firstsolarpvnopanels"])
    assert list(enc.transform(df)[:, 0]) == [0.0, 4.0]


def test_decade() -> None:
    s = pl.Series([1899, 1900, 1987, 2026, None])
    assert decade(s).to_list() == [1890, 1900, 1980, 2020, None]


def test_baselines() -> None:
    train = pl.DataFrame(
        {
            "dwellingtypedescr": ["A", "A", "A", "B"],
            "year_of_construction": [1990, 1995, 1999, 1990],
            "berrating": [100.0, 200.0, 300.0, 50.0],
        }
    )
    test = pl.DataFrame(
        {"dwellingtypedescr": ["A", "B", "C"], "year_of_construction": [1991, 1993, 1990]}
    )
    assert list(GlobalMedian.fit(train).predict(test)) == [150.0] * 3
    gm = GroupMedian.fit(train, min_count=1)
    # C is unseen -> falls back to the global median
    assert list(gm.predict(test)) == [200.0, 50.0, 150.0]


def test_group_median_falls_back_for_small_groups() -> None:
    train = pl.DataFrame(
        {
            "dwellingtypedescr": ["A", "A", "B"],
            "year_of_construction": [1990, 1990, 1990],
            "berrating": [10.0, 20.0, 99.0],
        }
    )
    gm = GroupMedian.fit(train, min_count=2)
    test = pl.DataFrame({"dwellingtypedescr": ["A", "B"], "year_of_construction": [1990, 1990]})
    assert list(gm.predict(test)) == [15.0, 20.0]
