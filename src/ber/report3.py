"""Render reports/03_models.md and the information-ladder chart from a ber.train run.

Usage:
    uv run python -m ber.report3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import polars as pl

LADDER = [
    ("T0", "global_median", "Global median"),
    ("T0", "median_type_decade", "Median by type and decade"),
    ("T0", "lightgbm", "T0 public (LightGBM)"),
    ("T1", "lightgbm", "T1 homeowner (LightGBM)"),
    ("T2", "lightgbm", "T2 surveyor (LightGBM)"),
]
BLUE = "#257de0"
GRAY = "#9c9c9c"
INK = "#191919"
INK2 = "#666666"


def ladder(results: pl.DataFrame) -> pl.DataFrame:
    test = results.filter(pl.col("eval_set") == "test")
    rows = []
    for tier, model, label in LADDER:
        r = test.filter((pl.col("tier") == tier) & (pl.col("model") == model))
        if r.height:
            rows.append({"label": label, "model": model, **r.row(0, named=True)})
    return pl.DataFrame(rows)


def draw_ladder(lad: pl.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=200)
    labels = lad["label"].to_list()[::-1]
    mae = lad["mae"].to_list()[::-1]
    lo = lad["mae_ci_lo"].to_list()[::-1]
    hi = lad["mae_ci_hi"].to_list()[::-1]
    colors = [BLUE if m == "lightgbm" else GRAY for m in lad["model"].to_list()[::-1]]
    y = range(len(labels))
    ax.barh(list(y), mae, color=colors, height=0.55)
    ax.errorbar(
        mae,
        list(y),
        xerr=[
            [m - a for m, a in zip(mae, lo, strict=True)],
            [b - m for m, b in zip(mae, hi, strict=True)],
        ],
        fmt="none",
        ecolor=INK,
        elinewidth=1,
        capsize=3,
    )
    for yi, m, b in zip(y, mae, hi, strict=True):
        ax.text(b + 1.5, yi, f"{m:.0f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(list(y), labels, fontsize=8, color=INK)
    ax.set_xlabel("Mean absolute error, kWh/m²/yr (lower is better)", fontsize=8, color=INK2)
    ax.set_title(
        "Test error by information available\n"
        "(2025-26 homes not seen before; bars: 95% block-bootstrap CI)",
        fontsize=9,
        color=INK,
        loc="left",
    )
    ax.tick_params(axis="x", labelsize=7, colors=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#d0d0d0")
    ax.spines["bottom"].set_color("#d0d0d0")
    ax.grid(axis="x", color="#eeeeee", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(hi) * 1.12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _md(df: pl.DataFrame) -> list[str]:
    def f(v: object) -> str:
        if isinstance(v, float):
            return f"{v:,.3f}" if abs(v) < 10 else f"{v:,.1f}"
        if isinstance(v, int):
            return f"{v:,}"
        return "" if v is None else str(v)

    out = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    return out + ["| " + " | ".join(f(v) for v in r) + " |" for r in df.iter_rows()]


def _worst(row: dict[str, Any] | None, key: str) -> str:
    return f"{row[key]} {row['coverage']:.1%}" if row else ""


def _rolling_section(t: dict[str, Any]) -> list[str]:
    """Static 2024 calibration against the rolling, scale-split recalibration (D-020)."""
    rows = []
    for tier, info in t.items():
        for lvl, c in info.get("conformal_rolling", {}).items():
            static = info["conformal"][lvl]
            worst = c["worst_month"]
            low_type = c["by_group"]["dwellingtypedescr"]
            rows.append(
                {
                    "tier": tier,
                    "target": f"{float(lvl):.0%}",
                    "static_coverage": static["coverage_test"],
                    "static_width": static["width"],
                    "rolling_coverage": c["coverage_test"],
                    "rolling_after_switch": c["coverage_after_switch"],
                    "rolling_width": c["mean_width"],
                    "worst_month": f"{worst['ym']} {worst['cov']:.1%}" if worst else "",
                    "worst_type": _worst(low_type[0], "dwellingtypedescr") if low_type else "",
                }
            )
    if not rows:
        return []
    return [
        "### Recalibrated intervals (D-020)",
        "",
        "Each test month is calibrated on the 3 months before it, separately for old-scale "
        "and new-scale certificates, after shifting by that group's median error. A month "
        "never sees its own or later labels. `after_switch` is June 2026 onward, when "
        "certificates use DEAP 4.3. Widths are full interval widths (kWh/m²/yr).",
        "",
        *_md(pl.DataFrame(rows)),
        "",
    ]


def render(results: pl.DataFrame, details: dict[str, Any]) -> str:
    lad = ladder(results)
    n = details["n"]
    main = lad.select(
        "label",
        "mae",
        pl.format("{}-{}", pl.col("mae_ci_lo").round(1), pl.col("mae_ci_hi").round(1)).alias(
            "mae_95ci"
        ),
        "rmse",
        "r2",
        "macro_f1",
        pl.format(
            "{}-{}", pl.col("macro_f1_ci_lo").round(3), pl.col("macro_f1_ci_hi").round(3)
        ).alias("macro_f1_95ci"),
        "balanced_accuracy",
        "within_one",
    )
    full = results.select(
        "tier",
        "model",
        "eval_set",
        "n",
        "mae",
        "rmse",
        "r2",
        "macro_f1",
        "balanced_accuracy",
        "exact",
        "within_one",
    )
    lines = [
        "# Phase 3: how much does each layer of information buy? (RQ1, RQ4, RQ5)",
        "",
        "Generated by `uv run python -m ber.train` then `uv run python -m ber.report3`. "
        f"Train {n['train']:,} certificates (to 2023), validation {n['val']:,} and test "
        f"{n['test']:,} homes not seen in an earlier period (2024; 2025 to Sept 2026). "
        "Bands are on the new scale (D-015). Confidence intervals resample whole "
        "assessment months (200 draws).",
        "",
        "![Information ladder](figures/03_information_ladder.png)",
        "",
        "## Headline: test set, homes not seen before",
        "",
        *_md(main),
        "",
    ]
    t = details["tiers"]
    lines += ["## Uncertainty (T3.3): split conformal intervals, calibrated on 2024", ""]
    rows = []
    for tier, info in t.items():
        for lvl, c in info["conformal"].items():
            worst = {
                g: (
                    min(c["by_group"][g], key=lambda r: r["coverage"]) if c["by_group"][g] else None
                )
                for g in c["by_group"]
            }
            rows.append(
                {
                    "tier": tier,
                    "target": f"{float(lvl):.0%}",
                    "half_width": c["q"],
                    "coverage_test": c["coverage_test"],
                    "coverage_recent_cal": c["coverage_test_recent"],
                    "worst_county": _worst(worst["countyname"], "countyname")
                    if worst["countyname"]
                    else "",
                    "worst_type": _worst(worst["dwellingtypedescr"], "dwellingtypedescr")
                    if worst["dwellingtypedescr"]
                    else "",
                }
            )
    lines += [
        "`half_width`: the interval is prediction ± this (kWh/m²/yr). "
        "`coverage_recent_cal` calibrates on Oct-Dec 2024 only. "
        "Worst groups have at least 200 test homes.",
        "",
        *_md(pl.DataFrame(rows)),
        "",
        *_rolling_section(t),
        "## Drift (T3.4): error and bias by half-year",
        "",
        "Bias is mean(predicted - actual); positive means the model rates homes worse "
        "than they are.",
        "",
    ]
    drift_rows = [{"tier": tier, **r} for tier, info in t.items() for r in info["drift"]]
    lines += [
        *_md(pl.DataFrame(drift_rows).select("tier", "half", "n", "mean_true", "mae", "bias")),
        "",
    ]
    scale_rows = [
        {"tier": tier, **r} for tier, info in t.items() for r in info.get("drift_by_scale", [])
    ]
    if scale_rows:
        lines += [
            "Test error by the scale of the certificate's own label "
            "(new = issued on the new scale, from late May 2026):",
            "",
            *_md(pl.DataFrame(scale_rows).select("tier", "rating_scale", "n", "mae", "bias")),
            "",
        ]
    lines += ["## Error by dwelling type and decade (test)", ""]
    for tier, info in t.items():
        lines += [
            f"**{tier}**: by type "
            + "; ".join(f"{r['dwellingtypedescr']} {r['mae']:.0f}" for r in info["mae_by_type"]),
            "",
        ]
        lines += [
            f"**{tier}**: by decade "
            + "; ".join(
                f"{r['decade']}s {r['mae']:.0f}" for r in info["mae_by_decade"] if r["n"] >= 200
            ),
            "",
        ]
    lines += ["## What drives each model (T3.6): mean |SHAP| on 5,000 test homes, top 10", ""]
    for tier, info in t.items():
        lines += [f"- **{tier}**: " + ", ".join(f"`{c}` {v:.1f}" for c, v in info["shap_top"])]
    lines += [
        "",
        "SHAP shows what the model uses, not what causes a rating (brief trap 8).",
        "",
        "## All results",
        "",
        "`test_all_rows` includes homes seen in an earlier period. "
        "`random_20pct` is a random 80/20 split over all years, "
        "only for comparison with prior work (brief section 6).",
        "",
        *_md(full),
        "",
        "## Model details",
        "",
        *[
            f"- {tier}: {info['n_features']} features, {info['rounds']} boosting rounds, "
            f"fitted in {info['fit_seconds']} s."
            for tier, info in t.items()
        ],
    ]
    return "\n".join(lines) + "\n"


def with_findings(text: str, findings: Path) -> str:
    """Put the hand-written findings (if any) right after the title."""
    if not findings.exists():
        return text
    head, _, rest = text.partition("\n")
    return f"{head}\n\n{findings.read_text(encoding='utf-8').strip()}\n{rest}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    results = pl.read_csv(args.dir / "03_results.csv")
    details = json.loads((args.dir / "03_details.json").read_text(encoding="utf-8"))
    draw_ladder(ladder(results), args.dir / "figures" / "03_information_ladder.png")
    text = with_findings(render(results, details), args.dir / "03_findings.md")
    (args.dir / "03_models.md").write_text(text, encoding="utf-8")
    print(f"wrote {args.dir / '03_models.md'}")


if __name__ == "__main__":
    main()
