"""Cleaning rules (T1.5): each one removes what it says and is counted."""

from __future__ import annotations

import itertools
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from ber.clean import (
    CleanConfig,
    LargeDropError,
    clean,
    load_clean_config,
    render_cleaning_log,
)

REPO = Path(__file__).resolve().parents[1]

CFG = CleanConfig(
    snapshot_date=date(2026, 12, 10),
    min_assessment_date=date(2007, 1, 1),
    drop_rating_types=("Provisional",),
    domestic_dwelling_types=("Semi-detached house", "Mid-floor apartment"),
    max_build_years_after_assessment=1,
    floor_area_quantiles=(0.0, 1.0),
    berrating_quantiles=(0.0, 1.0),
    max_drop_fraction=1.0,
    approved_large_drops=(),
)


def _removed(log: list[Any], name: str) -> int:
    return next(r.rows_removed for r in log if r.name == name)


def test_config_file_loads_and_approves_only_provisional() -> None:
    cfg = load_clean_config(REPO / "configs" / "clean.yaml")
    assert cfg.snapshot_date == date(2026, 12, 10)
    assert cfg.min_assessment_date == date(2007, 1, 1)
    assert cfg.approved_large_drops == ("provisional_rating",)
    assert cfg.max_drop_fraction == 0.02


def test_unparseable_dates_are_dropped(frame_factory: Any) -> None:
    out, log = clean(frame_factory([{}, {"dateofassessment": "garbage"}]), CFG)
    assert out.height == 1
    assert _removed(log, "unparseable_date") == 1


def test_future_and_too_early_dates_are_dropped(frame_factory: Any) -> None:
    df = frame_factory(
        [
            {},
            {"dateofassessment": "Apr  4 2703 12:00AM"},
            {"dateofassessment": "Dec 11 2026 12:00AM"},
            {"dateofassessment": "Jul  1 2002 12:00AM"},
            {"dateofassessment": "Jan  1 2007 12:00AM"},
        ]
    )
    out, log = clean(df, CFG)
    assert _removed(log, "date_after_snapshot") == 2
    assert _removed(log, "date_before_ber_scheme") == 1
    assert out["assessment_date"].to_list() == [date(2015, 4, 1), date(2007, 1, 1)]


def test_provisional_ratings_are_dropped(frame_factory: Any) -> None:
    out, log = clean(frame_factory([{}, {"typeofrating": "Provisional"}]), CFG)
    assert _removed(log, "provisional_rating") == 1
    assert out["typeofrating"].to_list() == ["Existing"]


def test_non_domestic_types_are_dropped(frame_factory: Any) -> None:
    _out, log = clean(frame_factory([{}, {"dwellingtypedescr": "Office"}]), CFG)
    assert _removed(log, "non_domestic") == 1


def test_build_year_after_assessment_is_dropped(frame_factory: Any) -> None:
    df = frame_factory(
        [
            {"year_of_construction": 2016},  # one year slack is allowed
            {"year_of_construction": 2017},
        ]
    )
    out, log = clean(df, CFG)
    assert _removed(log, "built_after_assessment") == 1
    assert out["year_of_construction"].to_list() == [2016]


def test_percentile_rules_cut_both_tails(frame_factory: Any) -> None:
    rows = [{"berrating": float(v), "groundfloorarea(sq_m)": 100.0} for v in range(100)]
    rows[0]["groundfloorarea(sq_m)"] = 1.0
    cfg = replace(CFG, floor_area_quantiles=(0.01, 0.99), berrating_quantiles=(0.05, 0.95))
    out, log = clean(frame_factory(rows), cfg)
    assert _removed(log, "floor_area_outlier") == 1
    ber = next(r for r in log if r.name == "berrating_outlier")
    assert ber.rows_removed > 0
    assert ber.bounds is not None and ber.bounds[0] < ber.bounds[1]
    assert out["berrating"].min() >= ber.bounds[0]
    assert out["berrating"].max() <= ber.bounds[1]


def test_negative_berrating_survives_when_inside_bounds(frame_factory: Any) -> None:
    # Net PV export legitimately gives negative ratings (A1/A0 rows in the snapshot).
    out, _ = clean(frame_factory([{"berrating": -20.0}, {}]), CFG)
    assert out.height == 2


def test_large_unapproved_drop_stops_the_run(frame_factory: Any) -> None:
    cfg = replace(CFG, max_drop_fraction=0.02)
    df = frame_factory([{}, {"typeofrating": "Provisional"}])
    with pytest.raises(LargeDropError, match="provisional_rating"):
        clean(df, cfg)


def test_large_drop_passes_when_approved_by_name(frame_factory: Any) -> None:
    cfg = replace(CFG, max_drop_fraction=0.02, approved_large_drops=("provisional_rating",))
    out, _ = clean(frame_factory([{}, {"typeofrating": "Provisional"}]), cfg)
    assert out.height == 1


def test_exact_duplicates_are_kept_and_counted(frame_factory: Any) -> None:
    out, _ = clean(frame_factory([{}, {}, {"berrating": 170.0}]), CFG)
    assert out.height == 3
    assert sorted(out["exact_dup_count"].to_list()) == [1, 2, 2]


def test_log_counts_add_up(frame_factory: Any) -> None:
    df = frame_factory([{}, {"typeofrating": "Provisional"}, {"dateofassessment": "x"}])
    out, log = clean(df, CFG)
    assert log[0].rows_in == 3
    assert sum(r.rows_removed for r in log) == 3 - out.height
    for a, b in itertools.pairwise(log):
        assert b.rows_in == a.rows_in - a.rows_removed


def test_rendered_log_names_every_rule(frame_factory: Any) -> None:
    out, log = clean(frame_factory([{}, {"typeofrating": "Provisional"}]), CFG)
    text = render_cleaning_log(log, rows_in=2, rows_out=out.height)
    for r in log:
        assert r.name in text
    assert "| 2 |" in text or "2" in text


def test_outcome_section_counts_splits_and_flags(frame_factory: Any) -> None:
    from ber.clean import render_outcome
    from ber.config import load_split_config
    from ber.split import add_split_columns

    df = frame_factory([{}, {}, {"dateofassessment": "Jun  1 2025 12:00AM"}])
    out, _ = clean(df, CFG)
    final = add_split_columns(out, load_split_config(REPO / "configs" / "split.yaml"))
    text = render_outcome(final)
    assert "| train | 2 |" in text and "| test | 1 |" in text
    assert "identical to at least one other row" in text


def test_main_writes_parquet_and_log(frame_factory: Any, tmp_path: Path, monkeypatch: Any) -> None:
    import sys

    from ber import clean as clean_mod

    raw = tmp_path / "raw.parquet"
    frame_factory([{}, {"dateofassessment": "Jun  1 2025 12:00AM"}]).write_parquet(raw)
    out, log = tmp_path / "clean.parquet", tmp_path / "log.md"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "clean",
            f"--raw={raw}",
            f"--out={out}",
            f"--log={log}",
            f"--config={REPO / 'configs' / 'clean.yaml'}",
            f"--split-config={REPO / 'configs' / 'split.yaml'}",
        ],
    )
    clean_mod.main()
    assert pl.read_parquet(out).height == 2
    assert "Cleaning log" in log.read_text()
