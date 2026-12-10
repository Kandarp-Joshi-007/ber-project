"""Phase 3: baselines, LightGBM per information tier, conformal intervals, drift and SHAP.

Usage:
    uv run python -m ber.phase3        # needs data/processed/ber_clean.parquet (ber.phase1)

Writes reports/03_models.md, reports/03_results.csv, reports/03_coverage.csv,
reports/figures/03_information_ladder.png and models/phase3/*.txt (not committed).

Protocol (PROJECT_BRIEF.md section 6, D-017 to D-020):
- Fit on train (to 2023). Early stopping and conformal calibration use validation (2024).
  Test (2025 onward) is touched once, for reporting.
- Headline rows: validation and test rows whose building fingerprint was not seen in an
  earlier period (D-012). "test_all" keeps them.
- A second LightGBM per tier is refitted on train + validation with the same number of
  rounds and scored on test only, to measure what the newest data is worth under drift.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import yaml

from ber.baselines import GlobalMedian, GroupMedian, decade
from ber.conformal import fit_split_conformal
from ber.features import FeatureEncoder
from ber.io import CLEAN_FILE, TARGET
from ber.metrics import (
    band_metrics,
    block_bootstrap_ci,
    confusion,
    interval_metrics,
    regression_metrics,
)
from ber.report3 import ladder_chart, render
from ber.scales import FOSSIL_FUELS, fossil_free, new_band
from ber.tiers import TIERS, tier_features

EVAL_SETS = ("val", "test", "test_all")
MODEL_DIR = Path("models/phase3")


@dataclass
class Prediction:
    model: str
    tier: str
    trained_on: str
    preds: dict[str, np.ndarray]  # eval set -> predictions on that set


def load(path: Path) -> pl.DataFrame:
    cols = [*tier_features("T2"), TARGET, "assessment_date", "split", "fp_seen_before"]
    df = pl.read_parquet(path, columns=cols)
    return df.with_columns(
        fossil_free(),
        month=pl.col("assessment_date").dt.truncate("1mo"),
        decade=decade(df["year_of_construction"]),
    ).with_columns(new_band(TARGET).alias("true_band"))


def eval_frames(df: pl.DataFrame) -> dict[str, pl.DataFrame]:
    unseen = ~pl.col("fp_seen_before")
    return {
        "val": df.filter((pl.col("split") == "val") & unseen),
        "test": df.filter((pl.col("split") == "test") & unseen),
        "test_all": df.filter(pl.col("split") == "test"),
    }


def tier_fossil_free(tier: str | None) -> pl.Expr:
    """What each tier knows about the A0 fossil-free test.

    Public facts say nothing about fuel, so T0 (and the baselines) never predict A0. A
    homeowner knows the main heating and hot-water fuels. A surveyor knows the full test.
    """
    if tier == "T2":
        return fossil_free()
    if tier == "T1":
        return ~pl.col("mainspaceheatingfuel").is_in(FOSSIL_FUELS).fill_null(False) & ~pl.col(
            "mainwaterheatingfuel"
        ).is_in(FOSSIL_FUELS).fill_null(False)
    return pl.lit(False)


def predicted_band(frame: pl.DataFrame, pred: np.ndarray, tier: str | None) -> np.ndarray:
    out = frame.with_columns(p=pl.Series(pred), ff=tier_fossil_free(tier))
    return out.select(new_band("p", "ff"))["new_band"].to_numpy()


def _predict(booster: lgb.Booster, x: np.ndarray, **kw: Any) -> np.ndarray:
    return np.asarray(booster.predict(x, **kw), dtype=float)


def train_tier(
    tier: str, df: pl.DataFrame, frames: dict[str, pl.DataFrame], cfg: dict[str, Any]
) -> tuple[Prediction, Prediction, lgb.Booster, FeatureEncoder, dict[str, Any]]:
    cols = tier_features(tier)
    train = df.filter(pl.col("split") == "train")
    enc = FeatureEncoder.fit(train, cols)
    params = dict(cfg["lightgbm"])
    tr = cfg["training"]
    t0 = time.time()
    dtrain = lgb.Dataset(
        enc.transform(train),
        train[TARGET].to_numpy(),
        feature_name=cols,
        categorical_feature=enc.categorical,
        free_raw_data=True,
    )
    dval = lgb.Dataset(
        enc.transform(frames["val"]), frames["val"][TARGET].to_numpy(), reference=dtrain
    )
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=tr["max_rounds"],
        valid_sets=[dval],
        callbacks=[
            lgb.early_stopping(tr["early_stopping_rounds"], first_metric_only=True, verbose=False)
        ],
    )
    rounds = booster.best_iteration
    preds = {
        k: _predict(booster, enc.transform(f), num_iteration=rounds) for k, f in frames.items()
    }
    fit_secs = time.time() - t0
    del dtrain, dval

    trval = df.filter(pl.col("split").is_in(["train", "val"]))
    enc2 = FeatureEncoder.fit(trval, cols)
    d2 = lgb.Dataset(
        enc2.transform(trval),
        trval[TARGET].to_numpy(),
        feature_name=cols,
        categorical_feature=enc2.categorical,
        free_raw_data=True,
    )
    refit = lgb.train(params, d2, num_boost_round=rounds)
    refit_preds = {k: _predict(refit, enc2.transform(frames[k])) for k in ("test", "test_all")}
    del d2

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(MODEL_DIR / f"lgbm_{tier}.txt"), num_iteration=rounds)
    refit.save_model(str(MODEL_DIR / f"lgbm_{tier}_refit.txt"))
    info = {"tier": tier, "features": len(cols), "rounds": rounds, "fit_secs": fit_secs}
    print(f"{tier}: {len(cols)} features, {rounds} rounds, {fit_secs:.0f}s", flush=True)
    return (
        Prediction("lightgbm", tier, "train", preds),
        Prediction("lightgbm", tier, "train+val", refit_preds),
        booster,
        enc,
        info,
    )


def score(
    p: Prediction, frames: dict[str, pl.DataFrame], cfg: dict[str, Any]
) -> list[dict[str, Any]]:
    rows = []
    ev = cfg["evaluation"]
    tier = p.tier if p.tier in TIERS else None
    for name, pred in p.preds.items():
        f = frames[name]
        y = f[TARGET].to_numpy()
        tb = f["true_band"].to_numpy()
        pb = predicted_band(f, pred, tier)
        row: dict[str, Any] = {
            "model": p.model,
            "tier": p.tier,
            "trained_on": p.trained_on,
            "eval_set": name,
            "n": f.height,
            "mean_true": float(y.mean()),
            "mean_pred": float(pred.mean()),
            **regression_metrics(y, pred),
            **band_metrics(confusion(tb, pb)),
        }
        if name == "test":
            ci = block_bootstrap_ci(
                y,
                pred,
                f["month"].to_numpy(),
                n_boot=ev["bootstrap_reps"],
                seed=ev["bootstrap_seed"],
                true_band=tb,
                pred_band=pb,
            )
            for k, (lo, hi) in ci.items():
                row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
        rows.append(row)
    return rows


def coverage_tables(
    p: Prediction, frames: dict[str, pl.DataFrame], cfg: dict[str, Any]
) -> pl.DataFrame:
    """Calibrate on validation residuals, measure coverage on test overall and by group."""
    c = cfg["conformal"]
    levels = tuple(c["levels"])
    val, test = frames["val"], frames["test"]
    out = []
    for mode in c["modes"]:
        cp = fit_split_conformal(val[TARGET].to_numpy(), p.preds["val"], levels, mode)
        for level in levels:
            lo, hi = cp.interval(p.preds["test"], level)
            t = test.select("countyname", "dwellingtypedescr", TARGET).with_columns(
                lo=pl.Series(lo), hi=pl.Series(hi)
            )
            t = t.with_columns(
                inside=(pl.col(TARGET) >= pl.col("lo")) & (pl.col(TARGET) <= pl.col("hi")),
                width=pl.col("hi") - pl.col("lo"),
            )
            base = {"tier": p.tier, "mode": mode, "level": level}
            m = interval_metrics(t[TARGET].to_numpy(), lo, hi)
            out.append({**base, "group_by": "all", "group": "all", "n": t.height, **m})
            for g in ("countyname", "dwellingtypedescr"):
                agg = (
                    t.group_by(g)
                    .agg(
                        pl.len().alias("n"),
                        pl.col("inside").mean().alias("coverage"),
                        pl.col("width").mean().alias("mean_width"),
                    )
                    .filter(pl.col("n") >= cfg["evaluation"]["min_group_rows"])
                )
                for r in agg.iter_rows(named=True):
                    out.append(
                        {
                            **base,
                            "group_by": g,
                            "group": r[g],
                            "n": r["n"],
                            "coverage": r["coverage"],
                            "mean_width": r["mean_width"],
                        }
                    )
    return pl.DataFrame(out)


def group_mae(preds: list[Prediction], frame: pl.DataFrame, by: str) -> pl.DataFrame:
    t = frame.select(by, TARGET)
    cols = []
    for p in preds:
        name = p.tier if p.model == "lightgbm" else p.model
        t = t.with_columns(pl.Series(name, np.abs(frame[TARGET].to_numpy() - p.preds["test"])))
        cols.append(name)
    return (
        t.group_by(by)
        .agg(pl.len().alias("n"), *[pl.col(c).mean().round(1) for c in cols])
        .filter(pl.col("n") >= 500)
        .sort(by)
    )


def bias_table(p: Prediction, frames: dict[str, pl.DataFrame], by: str) -> pl.DataFrame:
    parts = []
    for name in ("val", "test"):
        f = frames[name].select(by, TARGET).with_columns(pred=pl.Series(p.preds[name]))
        parts.append(f.with_columns(eval_set=pl.lit(name)))
    return (
        pl.concat(parts)
        .group_by("eval_set", by)
        .agg(
            pl.len().alias("n"),
            pl.col(TARGET).mean().round(1).alias("mean_true"),
            (pl.col("pred") - pl.col(TARGET)).mean().round(1).alias("bias"),
            (pl.col("pred") - pl.col(TARGET)).abs().mean().round(1).alias("mae"),
        )
        .filter(pl.col("n") >= 500)
        .sort("eval_set", by)
    )


def shap_summary(
    booster: lgb.Booster, enc: FeatureEncoder, frame: pl.DataFrame, n: int, seed: int
) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    sample = frame.sample(n=min(n, frame.height), seed=seed)
    contrib = _predict(booster, enc.transform(sample), pred_contrib=True)
    feats, base = contrib[:, :-1], contrib[0, -1]
    glob = pl.DataFrame({"feature": enc.columns, "mean_abs_shap": np.abs(feats).mean(axis=0)}).sort(
        "mean_abs_shap", descending=True
    )
    y = sample[TARGET].to_numpy()
    local = []
    for label, q in (("low", 0.05), ("median", 0.5), ("high", 0.95)):
        i = int(np.argmin(np.abs(y - np.quantile(y, q))))
        top = np.argsort(-np.abs(feats[i]))[:5]
        local.append(
            {
                "label": label,
                "true": float(y[i]),
                "pred": float(base + feats[i].sum()),
                "base": float(base),
                "top": [
                    (enc.columns[j], _fmt_val(sample[enc.columns[j]][i]), float(feats[i, j]))
                    for j in top
                ],
            }
        )
    return glob, local


def _fmt_val(v: object) -> str:
    if v is None:
        return "missing"
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=CLEAN_FILE)
    ap.add_argument("--config", type=Path, default=Path("configs/model.yaml"))
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ev = cfg["evaluation"]

    df = load(args.data)
    frames = eval_frames(df)
    train = df.filter(pl.col("split") == "train")
    preds: list[Prediction] = [
        Prediction(
            "global_median",
            "-",
            "train",
            {k: GlobalMedian.fit(train).predict(f) for k, f in frames.items()},
        ),
        Prediction(
            "group_median",
            "T0",
            "train",
            {k: GroupMedian.fit(train).predict(f) for k, f in frames.items()},
        ),
    ]
    mean_train = float(train[TARGET].mean())  # type: ignore[arg-type]
    del train
    infos, shap, boosted = [], {}, {}
    for tier in TIERS:
        p, refit, booster, enc, info = train_tier(tier, df, frames, cfg)
        preds += [p, refit]
        boosted[tier] = p
        infos.append(info)
        shap[tier] = shap_summary(
            booster, enc, frames["test"], ev["shap_sample"], ev["bootstrap_seed"]
        )

    results = pl.DataFrame([r for p in preds for r in score(p, frames, cfg)])
    coverage = pl.concat([coverage_tables(boosted[t], frames, cfg) for t in TIERS])
    base_preds = [p for p in preds if p.trained_on == "train" and p.model != "global_median"]
    test = frames["test"].with_columns(year=pl.col("assessment_date").dt.year())
    extras = {
        "mean_train": mean_train,
        "bias_type": bias_table(boosted["T2"], frames, "typeofrating"),
        "bias_year": bias_table(
            boosted["T2"],
            {
                k: f.with_columns(year=pl.col("assessment_date").dt.year())
                for k, f in frames.items()
            },
            "year",
        ),
        "mae_type": group_mae(base_preds, test, "dwellingtypedescr"),
        "mae_decade": group_mae(base_preds, test, "decade"),
        "shap": shap,
    }
    args.reports.mkdir(parents=True, exist_ok=True)
    results.write_csv(args.reports / "03_results.csv", float_precision=4)
    coverage.write_csv(args.reports / "03_coverage.csv", float_precision=4)
    ladder_chart(results, args.reports / "figures" / "03_information_ladder.png")
    text = render(results, coverage, infos, extras)
    (args.reports / "03_models.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
