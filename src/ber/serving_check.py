"""Check the serving calibration on held-out months (D-022). Writes reports/05_serving.md.

Usage:
    uv run python -m ber.serving_check

New-scale certificates of homes not seen before. For each check, calibrate on earlier
months and evaluate on the next month, comparing one global bias shift (D-020 as served
until now) with shifts and intervals binned by predicted rating (D-022).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from ber.conformal import binned_calibration, binned_lookup, conformal_quantile
from ber.features import to_model_frame
from ber.io import CLEAN_FILE, TARGET

LEVEL = 0.9
MIN_GROUP = 200  # smallest dwelling-type group reported
CHECKS = (((6, 7), 8), ((6, 7, 8), 9))  # (calibration months, evaluation month) in 2026


def evaluate(
    pred: np.ndarray,
    resid: np.ndarray,
    months: np.ndarray,
    cal_m: tuple[int, ...],
    ev_m: int,
    groups: np.ndarray | None = None,
) -> dict[str, Any]:
    cal = np.isin(months, cal_m)
    ev = months == ev_m
    pc, rc, pe, re = pred[cal], resid[cal], pred[ev], resid[ev]
    shift = float(np.median(rc))
    q = conformal_quantile(np.abs(rc - shift), LEVEL)
    bins = binned_calibration(pc, rc, (LEVEL,))
    s_b = np.array([binned_lookup(bins, p)["shift"] for p in pe])
    q_b = np.array([binned_lookup(bins, p)["q"][str(LEVEL)] for p in pe])
    hit_g = np.abs(re - shift) <= q
    hit_b = np.abs(re - s_b) <= q_b
    which = np.searchsorted([b["upper"] for b in bins[:-1]], pe, side="left")
    per_bin = [
        {
            "bin": i + 1,
            "upper": b["upper"],
            "n": int((which == i).sum()),
            "shift": b["shift"],
            "cov_global": float(hit_g[which == i].mean()),
            "cov_binned": float(hit_b[which == i].mean()),
            "width_binned": 2 * b["q"][str(LEVEL)],
        }
        for i, b in enumerate(bins)
    ]
    by_group: dict[str, dict[str, float]] = {}
    if groups is not None:
        ge = groups[ev]
        for g in np.unique(ge):
            m = ge == g
            if m.sum() >= MIN_GROUP:
                by_group[str(g)] = {"n": int(m.sum()), "coverage": float(hit_b[m].mean())}
    return {
        "cal": cal_m,
        "eval": ev_m,
        "n_cal": int(cal.sum()),
        "n_eval": int(ev.sum()),
        "mae_raw": float(np.abs(re).mean()),
        "mae_global": float(np.abs(re - shift).mean()),
        "mae_binned": float(np.abs(re - s_b).mean()),
        "cov_global": float(hit_g.mean()),
        "cov_binned": float(hit_b.mean()),
        "width_global": 2 * q,
        "width_binned": float((2 * q_b).mean()),
        "worst_bin_global": min(b["cov_global"] for b in per_bin),
        "worst_bin_binned": min(b["cov_binned"] for b in per_bin),
        "per_bin": per_bin,
        "by_dwelling_type": by_group,
    }


def run(clean: Path, model_dir: Path, tiers: tuple[str, ...]) -> dict[str, list[dict[str, Any]]]:
    metas = {t: json.loads((model_dir / f"{t}_meta.json").read_text()) for t in tiers}
    cols = sorted({c for m in metas.values() for c in m["columns"]})
    df = pl.read_parquet(
        clean,
        columns=list(
            dict.fromkeys(
                [
                    *cols,
                    TARGET,
                    "assessment_date",
                    "rating_scale",
                    "fp_seen_before",
                    "dwellingtypedescr",
                ]
            )
        ),
    ).filter(
        (pl.col("rating_scale") == "new")
        & (pl.col("assessment_date") >= pl.date(2026, 6, 1))
        & ~pl.col("fp_seen_before")
    )
    months = df["assessment_date"].dt.month().to_numpy()
    types = df["dwellingtypedescr"].to_numpy()
    out: dict[str, list[dict[str, Any]]] = {}
    for t, meta in metas.items():
        booster = lgb.Booster(model_file=str(model_dir / f"{t}.txt"))
        x, _ = to_model_frame(df, meta["columns"], meta["categories"])
        pred = np.asarray(booster.predict(x))
        resid = df[TARGET].to_numpy() - pred
        out[t] = [evaluate(pred, resid, months, c, e, types) for c, e in CHECKS]
    return out


def record(model_dir: Path, res: dict[str, list[dict[str, Any]]]) -> None:
    """Store the latest check in each tier's meta, for the API to quote (D-022)."""
    for t, rows in res.items():
        r = rows[-1]
        path = model_dir / f"{t}_meta.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["recent_check"] = {
            "calibrated_on": [f"2026-{m:02d}" for m in r["cal"]],
            "evaluated_on": f"2026-{r['eval']:02d}",
            "n": r["n_eval"],
            "mae": r["mae_binned"],
            "coverage_90": r["cov_binned"],
            "coverage_90_by_type": {k: v["coverage"] for k, v in r["by_dwelling_type"].items()},
        }
        path.write_text(json.dumps(meta, indent=1), encoding="utf-8")


def render(res: dict[str, list[dict[str, Any]]]) -> str:
    lines = [
        "# Serving calibration check (D-022)",
        "",
        "Regenerate with `uv run python -m ber.serving_check`. New-scale certificates (DEAP "
        "4.3, from June 2026) of homes not seen before. Each row calibrates on earlier "
        "months and evaluates on the next month only. 'Global' is one bias shift and one "
        "interval width for every home; 'binned' uses ten equal-count bins of the predicted "
        "rating, each with its own shift and width. Target coverage 90%.",
        "",
        "| Tier | Calibrate on | Evaluate | n | MAE raw | MAE global | MAE binned "
        "| Coverage global | Coverage binned | Worst bin global | Worst bin binned "
        "| Width global | Mean width binned |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t, rows in res.items():
        for r in rows:
            cal = " to ".join(f"2026-{m:02d}" for m in (r["cal"][0], r["cal"][-1]))
            lines.append(
                f"| {t} | {cal} | 2026-{r['eval']:02d} | {r['n_eval']:,} | {r['mae_raw']:.1f} "
                f"| {r['mae_global']:.1f} | {r['mae_binned']:.1f} | {r['cov_global']:.1%} "
                f"| {r['cov_binned']:.1%} | {r['worst_bin_global']:.1%} "
                f"| {r['worst_bin_binned']:.1%} | {r['width_global']:.0f} "
                f"| {r['width_binned']:.0f} |"
            )
    for t, rows in res.items():
        r = rows[-1]
        lines += [
            "",
            f"## {t} by predicted-rating bin (evaluate 2026-{r['eval']:02d})",
            "",
            "| Bin | Raw prediction up to | n | Shift | Coverage global | Coverage binned "
            "| Width binned |",
            "|---|---|---|---|---|---|---|",
        ]
        for b in r["per_bin"]:
            up = "max" if np.isinf(b["upper"]) else f"{b['upper']:.0f}"
            lines.append(
                f"| {b['bin']} | {up} | {b['n']:,} | {b['shift']:.1f} | {b['cov_global']:.1%} "
                f"| {b['cov_binned']:.1%} | {b['width_binned']:.0f} |"
            )
    for t, rows in res.items():
        r = rows[-1]
        if not r["by_dwelling_type"]:
            continue
        lines += [
            "",
            f"## {t} binned coverage by dwelling type (evaluate 2026-{r['eval']:02d})",
            "",
            "| Dwelling type | n | Coverage |",
            "|---|---|---|",
        ]
        for g, v in sorted(r["by_dwelling_type"].items(), key=lambda kv: kv[1]["coverage"]):
            lines.append(f"| {g} | {v['n']:,} | {v['coverage']:.1%} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, default=CLEAN_FILE)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("reports/05_serving.md"))
    args = parser.parse_args()
    res = run(args.clean, args.models, ("T0", "T1"))
    args.out.write_text(render(res), encoding="utf-8")
    record(args.models, res)
    print(args.out)


if __name__ == "__main__":
    main()
