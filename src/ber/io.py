"""Reading the pinned raw snapshot and parsing its awkward fields."""

from __future__ import annotations

from pathlib import Path

import polars as pl

RAW_FILE = Path("data/raw/building_energy_ratings.parquet")
CLEAN_FILE = Path("data/processed/ber_clean.parquet")

DATE_COLUMN = "dateofassessment"
TARGET = "berrating"
FLOOR_AREA = "groundfloorarea(sq_m)"

# Dates are text like "Apr  1 2008 12:00AM": single-digit days are padded with a space.
_DATE_FORMAT = "%b %d %Y %I:%M%p"


def parse_assessment_date(col: pl.Expr) -> pl.Expr:
    """Text assessment date to a Date. Unparseable or empty values become null."""
    return (
        col.str.strip_chars()
        .str.replace_all(r"\s+", " ")
        .str.strptime(pl.Datetime, _DATE_FORMAT, strict=False)
        .dt.date()
    )


def load_raw(path: Path = RAW_FILE) -> pl.DataFrame:
    """Load the raw parquet unchanged. data/raw is read-only (brief 2.3)."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download it with: uv run python -m ber.pull --revision <sha> "
            "(the revision is in data/SNAPSHOT.md)"
        )
    return pl.read_parquet(path)
