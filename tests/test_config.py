"""The split dates must match PROJECT_BRIEF.md section 6 exactly."""

from datetime import date
from pathlib import Path

import pytest

from ber.config import SplitConfig, load_split_config

REPO = Path(__file__).resolve().parents[1]


def test_split_config_matches_brief() -> None:
    cfg = load_split_config(REPO / "configs" / "split.yaml")
    assert cfg == SplitConfig(
        date_column="dateofassessment",
        train_end=date(2023, 12, 31),
        val_start=date(2024, 1, 1),
        val_end=date(2024, 12, 31),
        test_start=date(2025, 1, 1),
    )


def test_periods_do_not_overlap() -> None:
    cfg = load_split_config(REPO / "configs" / "split.yaml")
    assert cfg.train_end < cfg.val_start <= cfg.val_end < cfg.test_start


def test_overlapping_periods_are_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "split.yaml"
    bad.write_text(
        "split:\n"
        "  date_column: dateofassessment\n"
        "  train_end: 2024-06-30\n"
        "  val_start: 2024-01-01\n"
        "  val_end: 2024-12-31\n"
        "  test_start: 2025-01-01\n"
    )
    with pytest.raises(ValueError, match="overlap"):
        load_split_config(bad)


def test_period_of_assigns_each_date_once() -> None:
    cfg = load_split_config(REPO / "configs" / "split.yaml")
    assert cfg.period_of(date(2023, 12, 31)) == "train"
    assert cfg.period_of(date(2024, 1, 1)) == "val"
    assert cfg.period_of(date(2024, 12, 31)) == "val"
    assert cfg.period_of(date(2025, 1, 1)) == "test"
    assert cfg.period_of(date(2026, 6, 1)) == "test"
