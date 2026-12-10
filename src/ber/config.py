"""Typed loaders for the YAML configs in configs/."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml

Period = Literal["train", "val", "test"]


@dataclass(frozen=True)
class SplitConfig:
    """Time-based split from PROJECT_BRIEF.md section 6."""

    date_column: str
    train_end: date
    val_start: date
    val_end: date
    test_start: date

    def __post_init__(self) -> None:
        if not (self.train_end < self.val_start <= self.val_end < self.test_start):
            raise ValueError(
                "split periods overlap or are out of order: "
                f"train_end={self.train_end}, val={self.val_start}..{self.val_end}, "
                f"test_start={self.test_start}"
            )

    def period_of(self, d: date) -> Period | None:
        """Return the period a date belongs to, or None if it falls in a gap."""
        if d <= self.train_end:
            return "train"
        if self.val_start <= d <= self.val_end:
            return "val"
        if d >= self.test_start:
            return "test"
        return None


def _as_date(value: Any, key: str) -> date:
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise ValueError(f"{key} must be an ISO date, got {value!r}")


def load_split_config(path: Path) -> SplitConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    s = raw["split"]
    return SplitConfig(
        date_column=str(s["date_column"]),
        train_end=_as_date(s["train_end"], "train_end"),
        val_start=_as_date(s["val_start"], "val_start"),
        val_end=_as_date(s["val_end"], "val_end"),
        test_start=_as_date(s["test_start"], "test_start"),
    )
