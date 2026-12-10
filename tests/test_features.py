"""Tier feature sets (docs/feature_tiers.csv) and the model frame."""

from __future__ import annotations

import polars as pl
import pytest

from ber.features import TIERS, tier_columns, to_model_frame


def test_tiers_are_cumulative_and_never_leaky() -> None:
    t0, t1, t2 = (set(tier_columns(t)) for t in TIERS)
    assert t0 < t1 < t2
    assert "countyname" in t0 and "mainspaceheatingfuel" in t1 and "uvaluewall" in t2
    for leaky in ("berrating", "energyrating", "co2rating", "epc", "assessment_date"):
        assert leaky not in t2


def test_unknown_tier_is_rejected() -> None:
    with pytest.raises(ValueError, match="tier"):
        tier_columns("T9")


def test_model_frame_uses_training_categories() -> None:
    train = pl.DataFrame({"county": ["a", "b", "a"], "x": [1.0, 2.0, None]})
    test = pl.DataFrame({"county": ["b", "zzz"], "x": [3.0, 4.0]})
    xtr, cats = to_model_frame(train, ["county", "x"])
    xte, _ = to_model_frame(test, ["county", "x"], cats)
    assert list(xtr["county"].cat.categories) == ["a", "b"]
    assert list(xte["county"].cat.categories) == ["a", "b"]
    assert xte["county"].isna().tolist() == [False, True]  # unseen level -> missing
    assert xtr["x"].isna().sum() == 1
