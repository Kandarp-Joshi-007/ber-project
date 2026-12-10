"""Time split (brief section 6) and repeat-assessment fingerprinting."""

from __future__ import annotations

from datetime import date
from typing import Any

import polars as pl

from ber.config import SplitConfig
from ber.split import FINGERPRINT_COLUMNS, add_split_columns

CFG = SplitConfig(
    date_column="dateofassessment",
    train_end=date(2023, 12, 31),
    val_start=date(2024, 1, 1),
    val_end=date(2024, 12, 31),
    test_start=date(2025, 1, 1),
)


def _frame(frame_factory: Any, rows: list[dict[str, Any]]) -> pl.DataFrame:
    df: pl.DataFrame = frame_factory(rows)
    return df.with_columns(assessment_date=pl.Series([r["d"] for r in rows]))


def test_split_boundaries(frame_factory: Any) -> None:
    days = [date(2023, 12, 31), date(2024, 1, 1), date(2024, 12, 31), date(2025, 1, 1)]
    out = add_split_columns(_frame(frame_factory, [{"d": d} for d in days]), CFG)
    assert out["split"].to_list() == ["train", "val", "val", "test"]


def test_same_home_later_is_flagged_seen_before(frame_factory: Any) -> None:
    rows = [
        {"d": date(2020, 1, 1)},
        {"d": date(2025, 6, 1), "berrating": 90.0, "uvaluewall": 0.2},  # retrofit, same shell
        {"d": date(2025, 6, 1), "groundfloorarea(sq_m)": 140.0},  # different home
    ]
    out = add_split_columns(_frame(frame_factory, rows), CFG)
    assert out["fp_seen_before"].to_list() == [False, True, False]
    assert out["fp_id"][0] == out["fp_id"][1] != out["fp_id"][2]


def test_repeat_within_one_period_is_not_flagged(frame_factory: Any) -> None:
    rows = [{"d": date(2025, 1, 1)}, {"d": date(2025, 9, 1)}]
    out = add_split_columns(_frame(frame_factory, rows), CFG)
    assert out["fp_seen_before"].to_list() == [False, False]


def test_test_rows_seen_in_val_are_flagged(frame_factory: Any) -> None:
    rows = [{"d": date(2024, 3, 1)}, {"d": date(2025, 3, 1)}]
    out = add_split_columns(_frame(frame_factory, rows), CFG)
    assert out["fp_seen_before"].to_list() == [False, True]


def test_fingerprint_uses_shell_geometry_not_ratings() -> None:
    assert "berrating" not in FINGERPRINT_COLUMNS
    assert "uvaluewall" not in FINGERPRINT_COLUMNS
    assert "groundfloorarea(sq_m)" in FINGERPRINT_COLUMNS


def test_exact_duplicates_never_straddle_splits(frame_factory: Any) -> None:
    # Exact duplicates share every raw column, the assessment date included, so the
    # time split always puts them on the same side (checked on the snapshot: 0 of
    # 14,890 duplicate groups span two splits).
    rows = [{"d": date(2023, 12, 31)}, {"d": date(2023, 12, 31)}, {"d": date(2024, 1, 1)}]
    out = add_split_columns(_frame(frame_factory, rows), CFG)
    assert out["split"].to_list() == ["train", "train", "val"]
