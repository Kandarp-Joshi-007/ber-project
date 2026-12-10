"""Turn a polars frame into the float32 matrix LightGBM trains on.

Text columns become integer category codes learned on the training rows only; a value
never seen in training becomes missing. Numbers are passed through unchanged, with nulls
as NaN (LightGBM learns a direction for missing values).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

# D-013: a null PV panel count means no panels.
ZERO_IF_NULL = frozenset({"firstsolarpvnopanels"})


@dataclass(frozen=True)
class FeatureEncoder:
    columns: list[str]
    categories: dict[str, list[str]]

    @property
    def categorical(self) -> list[str]:
        return [c for c in self.columns if c in self.categories]

    @classmethod
    def fit(cls, train: pl.DataFrame, columns: list[str]) -> FeatureEncoder:
        cats = {
            c: sorted(train[c].drop_nulls().unique().to_list())
            for c in columns
            if train.schema[c] == pl.String
        }
        return cls(columns=list(columns), categories=cats)

    def _expr(self, c: str) -> pl.Expr:
        if c in self.categories:
            mapping = {v: i for i, v in enumerate(self.categories[c])}
            return pl.col(c).replace_strict(mapping, default=None, return_dtype=pl.Float32)
        e = pl.col(c).cast(pl.Float32)
        return e.fill_null(0.0) if c in ZERO_IF_NULL else e

    def transform(self, df: pl.DataFrame) -> np.ndarray:
        out = df.select([self._expr(c).alias(c) for c in self.columns])
        return out.to_numpy().astype(np.float32, copy=False)
