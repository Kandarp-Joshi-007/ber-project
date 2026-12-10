"""Phase 1 cleaning rules (PROJECT_BRIEF.md T1.5).

Every rule removes rows for one stated reason and is counted. A rule that would remove
more than `max_drop_fraction` of its input stops the run unless the owner approved that
rule by name (brief rule 8.3). Rules run in the order listed in RULES.

Usage:
    uv run python -m ber.clean
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from ber.config import load_split_config
from ber.io import (
    CLEAN_FILE,
    DATE_COLUMN,
    FLOOR_AREA,
    RAW_FILE,
    TARGET,
    load_raw,
    parse_assessment_date,
)
from ber.scales import label_scale
from ber.split import add_split_columns


class LargeDropError(RuntimeError):
    """A rule removed more rows than allowed without the owner's approval."""


@dataclass(frozen=True)
class CleanConfig:
    snapshot_date: date
    min_assessment_date: date
    drop_rating_types: tuple[str, ...]
    domestic_dwelling_types: tuple[str, ...]
    max_build_years_after_assessment: int
    floor_area_quantiles: tuple[float, float]
    berrating_quantiles: tuple[float, float]
    max_drop_fraction: float
    approved_large_drops: tuple[str, ...]


@dataclass(frozen=True)
class RuleResult:
    name: str
    description: str
    rows_in: int
    rows_removed: int
    bounds: tuple[float, float] | None = None

    @property
    def pct_removed(self) -> float:
        return 100.0 * self.rows_removed / self.rows_in if self.rows_in else 0.0


def _pair(v: Any, key: str) -> tuple[float, float]:
    lo, hi = (float(x) for x in v)
    if not 0.0 <= lo < hi <= 1.0:
        raise ValueError(f"{key} must be two quantiles 0 <= lo < hi <= 1, got {v!r}")
    return lo, hi


def load_clean_config(path: Path) -> CleanConfig:
    c = yaml.safe_load(path.read_text(encoding="utf-8"))["clean"]
    return CleanConfig(
        snapshot_date=date.fromisoformat(str(c["snapshot_date"])),
        min_assessment_date=date.fromisoformat(str(c["min_assessment_date"])),
        drop_rating_types=tuple(c["drop_rating_types"]),
        domestic_dwelling_types=tuple(c["domestic_dwelling_types"]),
        max_build_years_after_assessment=int(c["max_build_years_after_assessment"]),
        floor_area_quantiles=_pair(c["floor_area_quantiles"], "floor_area_quantiles"),
        berrating_quantiles=_pair(c["berrating_quantiles"], "berrating_quantiles"),
        max_drop_fraction=float(c["max_drop_fraction"]),
        approved_large_drops=tuple(c["approved_large_drops"]),
    )


# A rule sees the current frame and config and returns (rows to DROP, description, bounds).
RuleFn = Callable[[pl.DataFrame, CleanConfig], tuple[pl.Expr, str, tuple[float, float] | None]]


def _unparseable(df: pl.DataFrame, cfg: CleanConfig) -> tuple[pl.Expr, str, None]:
    return pl.col("assessment_date").is_null(), "assessment date missing or not parseable", None


def _after_snapshot(df: pl.DataFrame, cfg: CleanConfig) -> tuple[pl.Expr, str, None]:
    return (
        pl.col("assessment_date") > cfg.snapshot_date,
        f"assessment date after the snapshot date ({cfg.snapshot_date})",
        None,
    )


def _before_scheme(df: pl.DataFrame, cfg: CleanConfig) -> tuple[pl.Expr, str, None]:
    return (
        pl.col("assessment_date") < cfg.min_assessment_date,
        f"assessment date before the BER scheme began ({cfg.min_assessment_date})",
        None,
    )


def _provisional(df: pl.DataFrame, cfg: CleanConfig) -> tuple[pl.Expr, str, None]:
    types = ", ".join(cfg.drop_rating_types)
    return (
        pl.col("typeofrating").is_in(list(cfg.drop_rating_types)),
        f"typeofrating is {types} (design stage, D-003)",
        None,
    )


def _non_domestic(df: pl.DataFrame, cfg: CleanConfig) -> tuple[pl.Expr, str, None]:
    return (
        ~pl.col("dwellingtypedescr").is_in(list(cfg.domestic_dwelling_types))
        | pl.col("dwellingtypedescr").is_null(),
        "dwelling type not on the domestic list (D-004)",
        None,
    )


def _built_after(df: pl.DataFrame, cfg: CleanConfig) -> tuple[pl.Expr, str, None]:
    k = cfg.max_build_years_after_assessment
    return (
        pl.col("year_of_construction") > pl.col("assessment_date").dt.year() + k,
        f"year of construction more than {k} year(s) after the assessment year",
        None,
    )


def _quantile_rule(
    column: str, label: str
) -> Callable[[pl.DataFrame, tuple[float, float]], tuple[pl.Expr, str, tuple[float, float]]]:
    def rule(df: pl.DataFrame, q: tuple[float, float]) -> tuple[pl.Expr, str, tuple[float, float]]:
        s = df[column]
        lo = s.quantile(q[0], interpolation="nearest")
        hi = s.quantile(q[1], interpolation="nearest")
        if lo is None or hi is None:
            raise ValueError(f"cannot compute quantiles of {column}: no values")
        lo_f, hi_f = float(lo), float(hi)
        drop = (pl.col(column) < lo_f) | (pl.col(column) > hi_f) | pl.col(column).is_null()
        desc = (
            f"{label} outside its {q[0]:.2%} to {q[1]:.2%} percentile range "
            f"[{lo_f:g}, {hi_f:g}], or missing"
        )
        return drop, desc, (lo_f, hi_f)

    return rule


_area_q = _quantile_rule(FLOOR_AREA, "floor area (m2)")
_ber_q = _quantile_rule(TARGET, "berrating (kWh/m2/yr)")


def _floor_area(
    df: pl.DataFrame, cfg: CleanConfig
) -> tuple[pl.Expr, str, tuple[float, float] | None]:
    return _area_q(df, cfg.floor_area_quantiles)


def _berrating(
    df: pl.DataFrame, cfg: CleanConfig
) -> tuple[pl.Expr, str, tuple[float, float] | None]:
    return _ber_q(df, cfg.berrating_quantiles)


RULES: list[tuple[str, RuleFn]] = [
    ("unparseable_date", _unparseable),
    ("date_after_snapshot", _after_snapshot),
    ("date_before_ber_scheme", _before_scheme),
    ("provisional_rating", _provisional),
    ("non_domestic", _non_domestic),
    ("built_after_assessment", _built_after),
    ("floor_area_outlier", _floor_area),
    ("berrating_outlier", _berrating),
]


def clean(df: pl.DataFrame, cfg: CleanConfig) -> tuple[pl.DataFrame, list[RuleResult]]:
    """Apply RULES in order. Returns the kept rows and one RuleResult per rule.

    Adds `assessment_date` (Date), `exact_dup_count` (rows identical in every raw column,
    kept: identical flats in one block can be genuinely distinct homes) and `rating_scale`.
    """
    raw_cols = df.columns
    out = df.with_columns(
        assessment_date=parse_assessment_date(pl.col(DATE_COLUMN)),
        exact_dup_count=pl.len().over(pl.struct(raw_cols).hash(seed=0)).cast(pl.UInt32),
    )
    log: list[RuleResult] = []
    for name, fn in RULES:
        drop, desc, bounds = fn(out, cfg)
        n_in = out.height
        kept = out.filter(~drop.fill_null(False))
        result = RuleResult(name, desc, n_in, n_in - kept.height, bounds)
        if (
            n_in
            and result.rows_removed / n_in > cfg.max_drop_fraction
            and name not in cfg.approved_large_drops
        ):
            raise LargeDropError(
                f"rule {name} would remove {result.rows_removed} of {n_in} rows "
                f"({result.pct_removed:.2f}%), above the {cfg.max_drop_fraction:.0%} limit. "
                "Ask the owner (brief rule 8.3) and add the rule to approved_large_drops."
            )
        log.append(result)
        out = kept
    return out.with_columns(label_scale()), log


def render_cleaning_log(log: list[RuleResult], rows_in: int, rows_out: int) -> str:
    lines = [
        "# Cleaning log (T1.5)",
        "",
        "Generated by `uv run python -m ber.clean` from the snapshot in `data/SNAPSHOT.md`.",
        "Rules run top to bottom; each row counts what that rule removed from what was left.",
        "",
        f"- Rows in: {rows_in:,}",
        f"- Rows out: {rows_out:,}",
        f"- Removed: {rows_in - rows_out:,} ({100 * (rows_in - rows_out) / max(rows_in, 1):.2f}%)",
        "",
        "| # | Rule | Reason | Rows in | Removed | % of rule input |",
        "|---|---|---|---:|---:|---:|",
    ]
    for i, r in enumerate(log, 1):
        lines.append(
            f"| {i} | `{r.name}` | {r.description} | {r.rows_in:,} | {r.rows_removed:,} "
            f"| {r.pct_removed:.3f}% |"
        )
    return "\n".join(lines) + "\n"


def render_outcome(df: pl.DataFrame) -> str:
    """Counts per split, seen-before flags, duplicates and scale labels for the log."""
    by_split = (
        df.group_by("split")
        .agg(
            rows=pl.len(),
            first=pl.col("assessment_date").min(),
            last=pl.col("assessment_date").max(),
            seen_before=pl.col("fp_seen_before").sum(),
        )
        .sort(pl.col("split").replace_strict({"train": 0, "val": 1, "test": 2}))
    )
    lines = [
        "",
        "## Split and repeat-assessment flags",
        "",
        "| Split | Rows | First date | Last date | Shell seen in an earlier split | % |",
        "|---|---:|---|---|---:|---:|",
    ]
    for r in by_split.iter_rows(named=True):
        lines.append(
            f"| {r['split']} | {r['rows']:,} | {r['first']} | {r['last']} "
            f"| {r['seen_before']:,} | {100 * r['seen_before'] / r['rows']:.2f}% |"
        )
    dups = df.filter(pl.col("exact_dup_count") > 1).height
    scales = df.group_by("rating_scale").len().sort("rating_scale")
    lines += [
        "",
        "## Kept but flagged",
        "",
        f"- Rows identical to at least one other row in all raw columns: {dups:,} "
        f"({100 * dups / df.height:.2f}%). Kept (D-011); column `exact_dup_count`.",
        "- Raw label scale (`rating_scale`): "
        + ", ".join(f"{r['rating_scale']} {r['len']:,}" for r in scales.iter_rows(named=True)),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW_FILE)
    parser.add_argument("--out", type=Path, default=CLEAN_FILE)
    parser.add_argument("--config", type=Path, default=Path("configs/clean.yaml"))
    parser.add_argument("--split-config", type=Path, default=Path("configs/split.yaml"))
    parser.add_argument("--log", type=Path, default=Path("reports/01_cleaning_log.md"))
    args = parser.parse_args()

    raw = load_raw(args.raw)
    cleaned, log = clean(raw, load_clean_config(args.config))
    final = add_split_columns(cleaned, load_split_config(args.split_config))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    final.write_parquet(args.out)
    text = render_cleaning_log(log, raw.height, final.height) + render_outcome(final)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
