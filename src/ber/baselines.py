"""Baselines (PROJECT_BRIEF.md T3.1): global median and median by group."""

from __future__ import annotations

import polars as pl

from ber.io import TARGET


def decade() -> pl.Expr:
    return ((pl.col("year_of_construction") // 10) * 10).alias("decade")


class GroupMedian:
    """Median target per group, falling back to the global median for unseen groups."""

    def __init__(self, by: list[str]) -> None:
        self.by = by
        self.global_median = float("nan")
        self.table: pl.DataFrame | None = None

    def fit(self, train: pl.DataFrame) -> GroupMedian:
        self.global_median = float(train[TARGET].median())  # type: ignore[arg-type]
        if self.by:
            self.table = train.group_by(self.by).agg(pl.col(TARGET).median().alias("_pred"))
        return self

    def predict(self, df: pl.DataFrame) -> pl.Series:
        if not self.by or self.table is None:
            return pl.Series("pred", [self.global_median] * df.height, dtype=pl.Float64)
        joined = df.select(self.by).join(self.table, on=self.by, how="left", maintain_order="left")
        return joined["_pred"].fill_null(self.global_median).alias("pred")
