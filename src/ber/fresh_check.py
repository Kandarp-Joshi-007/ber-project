"""Score the served models on certificates newer than the pinned snapshot (D-025).

Usage:
    uv run python -m ber.fresh_check --register BERPublicsearch.txt --downloaded 2026-12-22

The input is SEAI's full register export ("Download All Data" on the BER Research Tool).
Models and calibration are used exactly as committed in models/; nothing is fitted here.
Only `recent_check`, the accuracy the API quotes, is updated.
Every certificate assessed after the last one used for calibration counts, including
those above 450 kWh/m2/yr, which ber.serving_check leaves out because their G label fits
both rating scales.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from ber.conformal import range_ends
from ber.features import to_model_frame
from ber.io import DATE_COLUMN, FLOOR_AREA, RAW_FILE, TARGET, parse_assessment_date
from ber.metrics import block_bootstrap_ci
from ber.split import FINGERPRINT_COLUMNS, fingerprint

TIERS = ("T0", "T1")
LEVEL = "0.9"
START = date(2026, 10, 1)  # the pin's last assessment date is 2026-09-30
MIN_DATE = date(2007, 1, 1)
# Fixed at the bounds Phase 1 found (reports/01_cleaning_log.md), not recomputed.
FLOOR_BOUNDS = (11.63, 839.9)
RATING_BOUNDS = (-51.7, 1989.41)
SCALE_LIMIT = 450.0
MIN_GROUP = 200
MAX_UNKNOWN = 0.01

Summary = dict[str, Any]


def read_register(path: Path, schema: dict[str, pl.DataType]) -> pl.DataFrame:
    """Read the named columns of SEAI's tab-separated export, with snake_case names."""
    with path.open(encoding="utf-8") as fh:
        header = fh.readline().rstrip("\r\n").split("\t")
    names = {c.strip().lower().replace(" ", "_"): c for c in header}
    wanted = {**schema, DATE_COLUMN: pl.String()}
    missing = [c for c in wanted if c not in names]
    if missing:
        raise ValueError(f"register export lacks columns: {', '.join(missing)}")
    return (
        pl.scan_csv(
            path,
            separator="\t",
            quote_char=None,
            schema_overrides={names[c]: t for c, t in wanted.items()},
            infer_schema=False,
            encoding="utf8-lossy",  # a few free-text fields are not UTF-8
        )
        .select(pl.col(names[c]).alias(c) for c in wanted)
        # SEAI pads text to a fixed width; the pinned file does not.
        .with_columns(pl.col(pl.String).str.strip_chars().replace("", None))
        .with_columns(assessment_date=parse_assessment_date(pl.col(DATE_COLUMN)))
        .collect(engine="streaming")
    )


def select_fresh(
    df: pl.DataFrame, start: date, end: date, pinned: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Cleaned certificates from `start` to `end` for homes not certified before `start`.

    SEAI drops some older certificates from the export over time, so homes in the `pinned`
    snapshot also count as certified before.
    """
    d = pl.col("assessment_date")
    kept = df.filter(
        d.is_between(MIN_DATE, end)
        & (pl.col("typeofrating") != "Provisional")
        & (pl.col("year_of_construction") <= d.dt.year() + 1)
        & pl.col(FLOOR_AREA).is_between(*FLOOR_BOUNDS)
        & pl.col(TARGET).is_between(*RATING_BOUNDS)
    ).with_columns(fingerprint())
    seen = kept.filter(d < start).select("fp_id")
    if pinned is not None:
        seen = pl.concat([seen, pinned.select(fingerprint())])
    seen = seen.unique()
    return kept.filter(d >= start).join(seen, on="fp_id", how="anti")


def apply_calibration(
    raw: np.ndarray, bins: list[dict[str, Any]], level: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Served estimate, range low and high end, and bin index for each raw prediction."""
    which = np.searchsorted([b["upper"] for b in bins[:-1]], raw, side="left")
    shift = np.array([b["shift"] for b in bins])
    ends = np.array([range_ends(bins[i], p, level) for i, p in zip(which, raw, strict=True)])
    return raw + shift[which], ends[:, 0], ends[:, 1], which


def summarise(
    y: np.ndarray, raw: np.ndarray, est: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> Summary:
    return {
        "n": int(y.size),
        "mae_raw": float(np.abs(y - raw).mean()),
        "mae_served": float(np.abs(y - est).mean()),
        "coverage": float(((y >= lo) & (y <= hi)).mean()),
        "width": float((hi - lo).mean()),
    }


def _of(d: pl.DataFrame) -> Summary:
    return summarise(*(d[c].to_numpy() for c in ("y", "raw", "est", "lo", "hi")))


def _groups(d: pl.DataFrame, key: str, min_n: int = 1) -> dict[str, Summary]:
    parts = d.partition_by(key, as_dict=True)
    return {str(k[0]): _of(p) for k, p in sorted(parts.items()) if p.height >= min_n}


def _stat(name: str) -> Callable[[pl.DataFrame], float]:
    return lambda d: float(_of(d)[name])


def _check_levels(df: pl.DataFrame, categories: dict[str, list[str]]) -> None:
    """Stop if a text column uses labels the model never saw: they would score as missing."""
    for c, levels in categories.items():
        unknown = float((~df[c].drop_nulls().is_in(levels)).sum()) / max(df.height, 1)
        if unknown > MAX_UNKNOWN:
            raise ValueError(f"{c}: {unknown:.1%} of values are not in the training categories")


def evaluate(fresh: pl.DataFrame, model_dir: Path, tier: str) -> dict[str, Any]:
    meta = json.loads((model_dir / f"{tier}_meta.json").read_text(encoding="utf-8"))
    raw = raw_predictions(fresh, model_dir, tier)
    est, lo, hi, which = apply_calibration(raw, meta["interval_new_scale"]["bins"], LEVEL)
    d = fresh.select(
        pl.col(TARGET).alias("y"),
        pl.Series("raw", raw),
        pl.Series("est", est),
        pl.Series("lo", lo),
        pl.Series("hi", hi),
        pl.Series("bin", which),
        pl.col("assessment_date").dt.strftime("%Y-%m").alias("month"),
        pl.col("assessment_date").dt.truncate("1w").alias("week"),
        pl.col("dwellingtypedescr").alias("type"),
        pl.col("countyname").alias("county"),
    )
    return {
        "all": _of(d)
        | {
            "mae_ci": block_bootstrap_ci(d, _stat("mae_served"), "week"),
            "coverage_ci": block_bootstrap_ci(d, _stat("coverage"), "week"),
        },
        "up_to_450": _of(d.filter(pl.col("y") <= SCALE_LIMIT)),
        "months": _groups(d, "month"),
        "bins": [_of(p) for p in d.sort("bin").partition_by("bin", maintain_order=True)],
        "types": _groups(d, "type", MIN_GROUP),
        "counties": _groups(d, "county", MIN_GROUP),
    }


def _row(label: str, s: Summary) -> str:
    return (
        f"| {label} | {s['n']:,} | {s['mae_raw']:.1f} | {s['mae_served']:.1f} "
        f"| {s['coverage']:.1%} | {s['width']:.0f} |"
    )


def _table(label: str, rows: dict[str, Summary]) -> list[str]:
    return [
        f"| {label} | n | MAE uncorrected | MAE served | 90% range held | Mean range width |",
        "|---|---|---|---|---|---|",
        *(_row(k, v) for k, v in rows.items()),
        "",
    ]


def render(res: dict[str, dict[str, Any]], source: dict[str, str]) -> str:
    lines = [
        "# Fresh-data check of the served models (D-025)",
        "",
        f"SEAI register export downloaded {source['downloaded']} (text file sha256 "
        f"`{source['sha256']}`). Certificates assessed {source['first']} to {source['last']}, "
        "for homes not certified before. Models and calibration are as committed in `models/`; "
        "nothing was fitted or chosen on these certificates. Generated by "
        "`uv run python -m ber.fresh_check`. Error is in kWh/m2/yr.",
        "",
        "`Up to 450` leaves out the worst-rated homes, as `05_serving.md` does, and is shown "
        "only for comparison with it. Confidence intervals resample whole weeks.",
        "",
    ]
    for t, r in res.items():
        a = r["all"]
        lines += [
            f"## {t}",
            "",
            f"Served MAE {a['mae_served']:.1f} (95% CI {a['mae_ci'][0]:.1f}-{a['mae_ci'][1]:.1f}); "
            f"90% ranges held {a['coverage']:.1%} "
            f"(95% CI {a['coverage_ci'][0]:.1%}-{a['coverage_ci'][1]:.1%}).",
            "",
            *_table("Certificates", {"All": a, "Up to 450": r["up_to_450"]}),
            *_table("Month", r["months"]),
            *_table("Bin of predicted rating", {str(i + 1): b for i, b in enumerate(r["bins"])}),
            *_table("Dwelling type", _worst_first(r["types"])),
            f"Counties with at least {MIN_GROUP} certificates, lowest coverage first:",
            "",
            *_table("County", _worst_first(r["counties"])),
        ]
    return "\n".join(lines).rstrip() + "\n"


def record(model_dir: Path, res: dict[str, dict[str, Any]]) -> None:
    """Put the result in each tier's meta, so the API quotes it (replaces serving_check's)."""
    for t, r in res.items():
        path = model_dir / f"{t}_meta.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        window = meta["interval_new_scale"]["window"]
        months = list(r["months"])
        meta["recent_check"] = {
            "calibrated_on": [window["first_month"][:7], window["last_month"][:7]],
            "evaluated_on": f"{months[0]} to {months[-1]}",
            "n": r["all"]["n"],
            "mae": r["all"]["mae_served"],
            "coverage_90": r["all"]["coverage"],
            "coverage_90_by_type": {k: v["coverage"] for k, v in r["types"].items()},
        }
        path.write_text(json.dumps(meta, indent=1), encoding="utf-8")


def _worst_first(rows: dict[str, Summary]) -> dict[str, Summary]:
    return dict(sorted(rows.items(), key=lambda kv: kv[1]["coverage"]))


def first_unseen_day(model_dir: Path, tiers: tuple[str, ...]) -> date:
    """The day after the last certificate used for calibration, so a check is never in-sample."""
    days = [START]
    for t in tiers:
        meta = json.loads((model_dir / f"{t}_meta.json").read_text(encoding="utf-8"))
        last = meta["interval_new_scale"]["window"].get("last_date")
        if last is not None:
            days.append(date.fromisoformat(last) + timedelta(days=1))
    return max(days)


def load_fresh(register: Path, model_dir: Path, start: date, end: date) -> pl.DataFrame:
    """Cleaned, unseen certificates from the export with every column the tiers need."""
    needed = {TARGET, "typeofrating", *FINGERPRINT_COLUMNS}
    for t in TIERS:
        needed |= set(json.loads((model_dir / f"{t}_meta.json").read_text())["columns"])
    # Column types come from the pinned file, so both files are read the same way.
    schema = pl.read_parquet_schema(RAW_FILE)
    df = read_register(register, {c: schema[c] for c in sorted(needed)})
    fresh = select_fresh(
        df, start, end, pl.read_parquet(RAW_FILE, columns=list(FINGERPRINT_COLUMNS))
    )
    if fresh.is_empty():
        raise ValueError(f"no new certificates from {start} to {end} in {register}")
    return fresh


def raw_predictions(df: pl.DataFrame, model_dir: Path, tier: str) -> np.ndarray:
    """Model output before the serving correction."""
    meta = json.loads((model_dir / f"{tier}_meta.json").read_text(encoding="utf-8"))
    _check_levels(df, meta["categories"])
    x, _ = to_model_frame(df, meta["columns"], meta["categories"])
    booster = lgb.Booster(model_file=str(model_dir / f"{tier}.txt"))
    return np.asarray(booster.predict(x))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", type=Path, required=True)
    parser.add_argument("--downloaded", type=date.fromisoformat, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("reports/06_fresh_check.md"))
    args = parser.parse_args()

    start = first_unseen_day(args.models, TIERS)
    fresh = load_fresh(args.register, args.models, start, args.downloaded)
    res = {t: evaluate(fresh, args.models, t) for t in TIERS}
    with args.register.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    source = {
        "sha256": digest,
        "downloaded": args.downloaded.isoformat(),
        "first": str(fresh["assessment_date"].min()),
        "last": str(fresh["assessment_date"].max()),
    }
    args.out.write_text(render(res, source), encoding="utf-8")
    record(args.models, res)
    print(args.out)


if __name__ == "__main__":
    main()
