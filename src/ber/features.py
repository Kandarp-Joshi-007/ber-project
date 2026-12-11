"""Feature sets per information tier (PROJECT_BRIEF.md 3.3, docs/feature_tiers.csv).

Tiers are cumulative: T1 = T0 + homeowner fields, T2 = T1 + surveyor fields.
Leaky and Drop columns are never features.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl

TIERS = ("T0", "T1", "T2")
TIERS_CSV = Path(__file__).resolve().parents[2] / "docs" / "feature_tiers.csv"


def tier_columns(tier: str, path: Path = TIERS_CSV) -> list[str]:
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {TIERS}")
    allowed = set(TIERS[: TIERS.index(tier) + 1])
    with path.open(encoding="utf-8") as fh:
        return [r["column"] for r in csv.DictReader(fh) if r["tier"] in allowed]


def to_model_frame(
    df: pl.DataFrame, columns: list[str], categories: dict[str, list[str]] | None = None
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Pandas frame for LightGBM. Text columns become categoricals with the training
    levels; a level not seen in training becomes missing."""
    sub = df.select(columns)
    cats: dict[str, list[str]] = {} if categories is None else dict(categories)
    out: dict[str, Any] = {}
    for c in columns:
        s = sub[c]
        if s.dtype == pl.String:
            if categories is None:
                cats[c] = sorted(s.drop_nulls().unique().to_list())
            known = set(cats[c])
            values = [v if v in known else None for v in s.to_list()]
            out[c] = pd.Categorical(values, categories=cats[c])
        else:
            out[c] = s.cast(pl.Float64).to_numpy()
    return pd.DataFrame(out), cats
