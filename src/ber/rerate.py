"""New-scale thresholds, the A0 test and re-rating every certificate (PROJECT_BRIEF.md T2).

Usage:
    uv run python -m ber.rerate        # needs data/processed/ber_clean.parquet
                                       # writes reports/02_scales.md
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Any

import polars as pl

from ber.io import CLEAN_FILE
from ber.scales import NEW_BANDS, OLD_BANDS, fossil_free, new_band, old_band

NEW_ORDER = [b for b, _ in NEW_BANDS]
OLD_ORDER = [b for b, _ in OLD_BANDS]
GRANT_OLD = 125.0  # old grant target B2 upper bound
GRANT_NEW = 150.0  # new grant target B upper bound

COLUMNS = [
    "energyrating",
    "berrating",
    "rating_scale",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
    "hssupplheatfraction",
    "supplshfuel",
    "issystemapplicable",
    "overrideisfossilfuelusedonsite",
    "countyname",
    "typeofrating",
    "fp_id",
    "assessment_date",
]


def add_bands(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(fossil_free()).with_columns(old_band(), new_band())


def boundary_table(df: pl.DataFrame) -> pl.DataFrame:
    """For each pair of adjacent new labels (A/B to F/G), the edge the labels imply.

    `misfits` counts new-scale rows on the wrong side of the published threshold:
    lower-label rows above it plus upper-label rows at or below it (to 0.01).
    """
    new = df.filter(pl.col("rating_scale") == "new")
    rows = []
    for (lo, upper), (hi, _) in itertools.pairwise(NEW_BANDS[1:]):
        a = new.filter(pl.col("energyrating") == lo)["berrating"]
        b = new.filter(pl.col("energyrating") == hi)["berrating"]
        rows.append(
            {
                "boundary": f"{lo}/{hi}",
                "published": upper,
                "lower_label_max": a.max() if len(a) else None,
                "upper_label_min": b.min() if len(b) else None,
                "misfits": a.filter(a > upper + 0.011).len() + b.filter(b <= upper - 0.011).len(),
                "n_lower": len(a),
                "n_upper": len(b),
            }
        )
    return pl.DataFrame(rows)


def label_agreement(df: pl.DataFrame) -> pl.DataFrame:
    """How often the band computed from berrating equals the register's own label."""
    out = []
    for scale, col in (("old", "old_band"), ("new", "new_band")):
        sub = df.filter(pl.col("rating_scale") == scale)
        agree = int((sub["energyrating"] == sub[col]).sum())
        out.append(
            {
                "scale": scale,
                "rows": sub.height,
                "agree": agree,
                "agree_pct": round(100 * agree / sub.height, 3) if sub.height else 0.0,
            }
        )
    return pl.DataFrame(out)


def disagreements(df: pl.DataFrame) -> pl.DataFrame:
    new = df.filter(
        (pl.col("rating_scale") == "new") & (pl.col("energyrating") != pl.col("new_band"))
    )
    return new.group_by("energyrating", "new_band").len().sort("len", descending=True)


def a0_confusion(df: pl.DataFrame, use_new_scale_flags: bool = True) -> dict[str, int]:
    """Our fossil-free rule against the register, on new-scale rows at or below 42."""
    sub = df.filter((pl.col("rating_scale") == "new") & (pl.col("berrating") <= 42.0))
    pred = sub.select(fossil_free(use_new_scale_flags))["fossil_free"].fill_null(False)
    truth = sub["energyrating"] == "A0"
    return {
        "tp": int((pred & truth).sum()),
        "fp": int((pred & ~truth).sum()),
        "fn": int((~pred & truth).sum()),
        "tn": int((~pred & ~truth).sum()),
    }


def _dist(df: pl.DataFrame, col: str, order: list[str]) -> pl.DataFrame:
    d = df.group_by(col).len().rename({col: "band", "len": "n"})
    d = d.with_columns(pct=(100 * pl.col("n") / pl.col("n").sum()).round(2))
    return d.sort(pl.col("band").replace_strict(order, range(len(order)), default=99))


def rerate_summary(df: pl.DataFrame) -> dict[str, Any]:
    latest = df.sort("assessment_date").group_by("fp_id").last()
    return {
        "n_certificates": df.height,
        "n_latest_per_home": latest.height,
        "band_c": int((df["new_band"] == "C").sum()),
        "band_c_latest": int((latest["new_band"] == "C").sum()),
        "b2_to_b_gap": int(((df["berrating"] > GRANT_OLD) & (df["berrating"] <= GRANT_NEW)).sum()),
        "b2_to_b_gap_latest": int(
            ((latest["berrating"] > GRANT_OLD) & (latest["berrating"] <= GRANT_NEW)).sum()
        ),
        "at_or_better_b_old": int((df["berrating"] <= GRANT_OLD).sum()),
        "at_or_better_b_new": int((df["berrating"] <= GRANT_NEW).sum()),
        "a0": int((df["new_band"] == "A0").sum()),
    }


def county_table(df: pl.DataFrame) -> pl.DataFrame:
    t = (
        df.group_by("countyname")
        .agg(
            n=pl.len(),
            pct_b_or_better=(100 * (pl.col("berrating") <= GRANT_NEW).mean()).round(1),
            pct_c=(100 * (pl.col("new_band") == "C").mean()).round(1),
            pct_e_to_g=(100 * pl.col("new_band").is_in(["E", "F", "G"]).mean()).round(1),
            median_ber=pl.col("berrating").median().round(1),
        )
        .sort("pct_b_or_better", descending=True)
    )
    return t


def _md(df: pl.DataFrame) -> list[str]:
    def fmt(v: object) -> str:
        if v is None:
            return ""
        if isinstance(v, bool):
            return str(v)
        if isinstance(v, int):
            return f"{v:,}"
        if isinstance(v, float):
            return f"{v:,.2f}"
        return str(v)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.iter_rows()]
    return lines


def render(df: pl.DataFrame) -> str:
    bt = boundary_table(df)
    agr = label_agreement(df)
    dis = disagreements(df)
    conf = a0_confusion(df)
    conf_nf = a0_confusion(df, use_new_scale_flags=False)
    precision_nf = conf_nf["tp"] / max(conf_nf["tp"] + conf_nf["fp"], 1)
    a0_old = df.filter((pl.col("new_band") == "A0") & (pl.col("rating_scale") != "new")).height
    a0_new = df.filter((pl.col("new_band") == "A0") & (pl.col("rating_scale") == "new")).height
    s = rerate_summary(df)
    a0 = df.filter(pl.col("energyrating") == "A0")
    a0_min: object = a0["berrating"].min()
    a0_max: object = a0["berrating"].max()
    fossil_a0 = a0.filter(~pl.col("fossil_free").fill_null(False)).height
    n_low = conf["tp"] + conf["fp"] + conf["fn"] + conf["tn"]
    acc = (conf["tp"] + conf["tn"]) / n_low if n_low else 0.0
    old_d = _dist(df, "old_band", OLD_ORDER)
    new_d = _dist(df, "new_band", NEW_ORDER)
    lines = [
        "# Phase 2: the new BER scale (RQ2, RQ3)",
        "",
        "On the cleaned data (`data/processed/ber_clean.parquet`). Generated by "
        "`uv run python -m ber.rerate`. Bands from `berrating` use `ber.scales` "
        "(published thresholds, D-002).",
        "",
        "## T2.1 Thresholds implied by new-scale labels",
        "",
        "Edges between adjacent new labels, read from the register's own labels "
        f"({int((df['rating_scale'] == 'new').sum()):,} new-scale certificates).",
        "",
        *_md(bt),
        "",
        "Agreement between the band computed from `berrating` and the register's label:",
        "",
        *_md(agr),
        "",
        "New-scale disagreements (register label, computed band, rows):",
        "",
        *_md(dis.head(10)),
        "",
        "## T2.2 A0",
        "",
        f"- A0 certificates: {a0.height:,}; `berrating` {a0_min} to {a0_max}.",
        f"- A0 certificates our rule calls not fossil-free: {fossil_a0:,}.",
        f"- On new-scale certificates at or below 42 ({n_low:,}), the fossil-free rule "
        f"predicts A0 vs A with accuracy {acc:.1%}: "
        f"{conf['tp']:,} A0 found, {conf['fn']:,} A0 missed, {conf['fp']:,} A called A0, "
        f"{conf['tn']:,} A correctly not A0.",
        "- The two new-scale flags (`issystemapplicable`, `overrideisfossilfuelusedonsite`) "
        "do most of the work. Without them, the same rule calls "
        f"{conf_nf['fp']:,} A homes A0 (precision {precision_nf:.1%}). Older certificates "
        "do not have these flags.",
        "",
        "## T2.3 Re-rating every certificate on the new scale",
        "",
        f"- Certificates: {s['n_certificates']:,}. Latest certificate per building shell "
        f"(`fp_id`): {s['n_latest_per_home']:,}.",
        f"- At or better than the old grant target B2 (<= 125): {s['at_or_better_b_old']:,} "
        f"({100 * s['at_or_better_b_old'] / s['n_certificates']:.1f}%). At or better than "
        f"the new target B (<= 150): {s['at_or_better_b_new']:,} "
        f"({100 * s['at_or_better_b_new'] / s['n_certificates']:.1f}%).",
        f"- Between 125 and 150, i.e. missed the old target but meet the new one: "
        f"{s['b2_to_b_gap']:,} certificates ({s['b2_to_b_gap_latest']:,} on latest per shell).",
        f"- In band C, the band just below the new target B: {s['band_c']:,} certificates "
        f"({s['band_c_latest']:,} on latest per shell).",
        f"- A0 after re-rating: {s['a0']:,} ({a0_new:,} on new-scale certificates, "
        f"{a0_old:,} on older ones). Older certificates lack the new-scale flags, so their "
        f"count is an upper bound; at the {precision_nf:.0%} precision measured above, about "
        f"{round(a0_old * precision_nf, -2):,.0f} of them would be A0.",
        "",
        "Old scale, all certificates:",
        "",
        *_md(old_d),
        "",
        "New scale, all certificates:",
        "",
        *_md(new_d),
        "",
        "By county (new scale):",
        "",
        *_md(county_table(df)),
        "",
        "These counts are certificates in the register, not the national housing stock "
        "(brief trap 7: homes get a BER when sold, let, built or grant-funded).",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, default=CLEAN_FILE)
    parser.add_argument("--out", type=Path, default=Path("reports/02_scales.md"))
    args = parser.parse_args()
    df = add_bands(pl.read_parquet(args.clean, columns=COLUMNS))
    args.out.write_text(render(df), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
