"""Time-based split (PROJECT_BRIEF.md section 6) and repeat-assessment fingerprints.

There is no dwelling ID. A fingerprint groups rows that share the same building shell:
county, dwelling type, construction year, floor area and the main element areas. These do
not change when a home is insulated or gets a heat pump, so a re-assessment after works
keeps its fingerprint while its rating changes. Homes built to one design in one estate
can share a fingerprint too; that errs on the side of caution.

`fp_seen_before` is True for a validation or test row whose fingerprint already appears in
an earlier period. Headline metrics use rows where it is False (D-012).
"""

from __future__ import annotations

import polars as pl

from ber.config import SplitConfig
from ber.io import FLOOR_AREA

FINGERPRINT_COLUMNS: tuple[str, ...] = (
    "countyname",
    "dwellingtypedescr",
    "year_of_construction",
    FLOOR_AREA,
    "nostoreys",
    "wallarea",
    "windowarea",
    "roofarea",
)

# Areas are rounded so that re-measurement noise in the second decimal does not split a home.
_ROUND = {FLOOR_AREA: 1, "wallarea": 0, "windowarea": 0, "roofarea": 0}

SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}


def fingerprint() -> pl.Expr:
    parts = [pl.col(c).round(_ROUND[c]) if c in _ROUND else pl.col(c) for c in FINGERPRINT_COLUMNS]
    # Fixed seed: stable for a given polars version (pinned in uv.lock).
    return pl.struct(parts).hash(seed=0).alias("fp_id")


def add_split_columns(df: pl.DataFrame, cfg: SplitConfig) -> pl.DataFrame:
    """Add `split`, `fp_id` and `fp_seen_before`. Needs an `assessment_date` Date column."""
    d = pl.col("assessment_date")
    split = (
        pl.when(d <= cfg.train_end)
        .then(pl.lit("train"))
        .when((d >= cfg.val_start) & (d <= cfg.val_end))
        .then(pl.lit("val"))
        .when(d >= cfg.test_start)
        .then(pl.lit("test"))
        .otherwise(pl.lit(None))
        .alias("split")
    )
    out = df.with_columns(split, fingerprint())
    if out["split"].null_count():
        raise ValueError("some rows fall in a gap between split periods")
    rank = pl.col("split").replace_strict(SPLIT_ORDER, return_dtype=pl.Int8)
    return out.with_columns(fp_seen_before=rank > rank.min().over("fp_id"))
