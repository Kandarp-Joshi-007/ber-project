"""Baselines every model must beat (brief T3.1). Both use public (T0) facts only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from ber.io import TARGET

GROUP = ("dwellingtypedescr", "decade")


def decade(s: pl.Series) -> pl.Series:
    return (s // 10 * 10).alias("decade")


@dataclass(frozen=True)
class GlobalMedian:
    value: float

    @classmethod
    def fit(cls, train: pl.DataFrame) -> GlobalMedian:
        return cls(float(train[TARGET].median()))  # type: ignore[arg-type]

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        return np.full(df.height, self.value)


@dataclass(frozen=True)
class GroupMedian:
    """Median rating by dwelling type x construction decade; small or unseen groups get the
    global median."""

    table: pl.DataFrame
    fallback: float

    @classmethod
    def fit(cls, train: pl.DataFrame, min_count: int = 30) -> GroupMedian:
        t = (
            train.with_columns(decade(train["year_of_construction"]))
            .group_by(GROUP)
            .agg(pl.col(TARGET).median().alias("pred"), pl.len().alias("n"))
            .filter(pl.col("n") >= min_count)
            .select(*GROUP, "pred")
        )
        return cls(t, float(train[TARGET].median()))  # type: ignore[arg-type]

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        keys = df.select(pl.col(GROUP[0]), decade(df["year_of_construction"]))
        joined = keys.join(self.table, on=list(GROUP), how="left", maintain_order="left")
        return joined["pred"].fill_null(self.fallback).to_numpy()
