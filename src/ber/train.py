"""Phase 3: baselines and LightGBM per information tier, evaluated on the time split.

Usage:
    uv run python -m ber.train                 # all tiers, full data (~10 min on 4 CPUs)
    uv run python -m ber.train --sample 50000  # quick run on a random subset

Protocol (PROJECT_BRIEF.md section 6, D-012, D-017):
- Fit on train (<= 2023). Early stopping watches MAE on validation (2024), never test (D-019).
- Static conformal intervals are calibrated on validation (2024) and applied to test (2025+).
  Recalibrated intervals use a rolling 3-month window of earlier labelled certificates,
  split by rating scale (D-020); each month only sees labels from before it.
- Headline numbers use homes not seen in an earlier period (fp_seen_before is False).
- Test is used once, for reporting. Nothing is tuned on it.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from ber.baselines import GroupMedian, decade
from ber.conformal import binned_calibration, conformal_quantile, coverage, rolling_mondrian
from ber.features import TIERS, tier_columns, to_model_frame
from ber.io import CLEAN_FILE, TARGET
from ber.metrics import band_metrics, block_bootstrap_ci, regression_metrics
from ber.scales import fossil_free, new_band

PARAMS: dict[str, Any] = {
    "objective": "regression",
    "learning_rate": 0.05,
    "metric": "l1",
    "num_leaves": 127,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": 42,
    "num_threads": 4,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}
MAX_ROUNDS = 8000
EARLY_STOP = 100
LEVELS = (0.8, 0.9)
GROUPS = ("countyname", "dwellingtypedescr")
MIN_GROUP = 200  # smallest group reported in the coverage tables
ROLL_WINDOW = 3  # months of earlier certificates used to recalibrate intervals (D-020)
ROLL_MIN_ROWS = 500  # below this, a scale group borrows the whole window
SWITCH = "2026-06"  # first full month on the new scale and DEAP 4.3 (24 May 2026)
RESID_GRID = 201  # residual quantiles saved for serving (every 0.5 percentile)


def tier_fossil_free(tier: str) -> pl.Expr:
    """What each tier knows about fuels when placing a prediction in A0."""
    if tier == "T0":
        return pl.lit(False).alias("fossil_free")
    if tier == "T1":
        return fossil_free(main_fuels_only=True)
    return fossil_free()


def prepare(df: pl.DataFrame) -> pl.DataFrame:
    """Add the true new-scale band (D-015 rule on the real rating) and a month key."""
    return df.with_columns(fossil_free().alias("ff_true"), decade()).with_columns(
        new_band(TARGET, "ff_true").alias("band_true"),
        month=pl.col("assessment_date").dt.strftime("%Y-%m"),
    )


@dataclass
class Result:
    tier: str
    model: str
    eval_set: str
    n: int
    metrics: dict[str, float]
    ci: dict[str, tuple[float, float]] = field(default_factory=dict)


def evaluate(
    df: pl.DataFrame, pred: np.ndarray, tier: str, model: str, eval_set: str, boot: int
) -> tuple[Result, pl.DataFrame]:
    d = df.with_columns(pred=pl.Series(pred)).with_columns(tier_fossil_free(tier))
    d = d.with_columns(new_band("pred", "fossil_free").alias("band_pred"))
    slim = d.select(TARGET, "pred", "band_true", "band_pred", "month")
    m = regression_metrics(d[TARGET].to_numpy(), d["pred"].to_numpy())
    m.update(band_metrics(d["band_true"].to_list(), d["band_pred"].to_list()))
    res = Result(tier, model, eval_set, d.height, m)
    if boot:
        res.ci["mae"] = block_bootstrap_ci(
            slim,
            lambda x: float(np.abs(x["pred"].to_numpy() - x[TARGET].to_numpy()).mean()),
            "month",
            n=boot,
        )
        res.ci["macro_f1"] = block_bootstrap_ci(
            slim,
            lambda x: band_metrics(x["band_true"].to_list(), x["band_pred"].to_list())["macro_f1"],
            "month",
            n=boot,
        )
    keep = [
        TARGET,
        "pred",
        "band_true",
        "band_pred",
        "month",
        "assessment_date",
        *GROUPS,
        "decade",
        "rating_scale",
    ]
    return res, d.select([c for c in keep if c in d.columns])


def fit_lgbm(
    fit: pl.DataFrame, es: pl.DataFrame, cols: list[str]
) -> tuple[lgb.Booster, dict[str, list[str]]]:
    """Train on `fit`, stop when MAE on `es` has not improved for EARLY_STOP rounds."""
    x_fit, cats = to_model_frame(fit, cols)
    x_es, _ = to_model_frame(es, cols, cats)
    dfit = lgb.Dataset(x_fit, fit[TARGET].to_numpy(), free_raw_data=True)
    des = lgb.Dataset(x_es, es[TARGET].to_numpy(), reference=dfit)
    booster = lgb.train(
        PARAMS,
        dfit,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[des],
        callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)],
    )
    return booster, cats


def predict(
    booster: lgb.Booster, df: pl.DataFrame, cols: list[str], cats: dict[str, list[str]]
) -> np.ndarray:
    x, _ = to_model_frame(df, cols, cats)
    return np.asarray(booster.predict(x, num_iteration=booster.best_iteration))


def rolling_intervals(
    d_val: pl.DataFrame, d_test: pl.DataFrame
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Static vs rolling scale-split conformal on test (D-020), plus serving offsets.

    The calibration pool is every labelled validation and test certificate; each test month
    only draws on the ROLL_WINDOW months before it.
    """

    def stream(d: pl.DataFrame) -> pl.DataFrame:
        scale = pl.col("rating_scale") if "rating_scale" in d.columns else pl.lit("all")
        return d.select(
            month=pl.col("assessment_date").dt.truncate("1mo"),
            scale=scale.fill_null("unknown").replace({"unknown": "old"}),
            resid=pl.col(TARGET) - pl.col("pred"),
            pred=pl.col("pred"),
            **{g: pl.col(g) for g in GROUPS},
        )

    pool = pl.concat([stream(d_val), stream(d_test)])
    target = stream(d_test)
    out: dict[str, Any] = {}
    serving: dict[str, Any] = {}
    for lvl in LEVELS:
        r = rolling_mondrian(pool, target, lvl, ROLL_WINDOW, "scale", ROLL_MIN_ROWS)
        r = r.with_columns(
            hit=(pl.col("resid") >= pl.col("lo")) & (pl.col("resid") <= pl.col("hi")),
            width=pl.col("hi") - pl.col("lo"),
            ym=pl.col("month").dt.strftime("%Y-%m"),
        )
        finite = r.filter(pl.col("width").is_finite())
        monthly = finite.group_by("ym").agg(cov=pl.col("hit").mean()).sort("ym")
        post = finite.filter(pl.col("ym") >= SWITCH)
        out[str(lvl)] = {
            "coverage_test": float(finite["hit"].mean()),  # type: ignore[arg-type]
            "mean_width": float(finite["width"].mean()),  # type: ignore[arg-type]
            "coverage_after_switch": float(post["hit"].mean()) if post.height else None,  # type: ignore[arg-type]
            "worst_month": monthly.sort("cov").row(0, named=True) if monthly.height else None,
            "rows_without_history": r.height - finite.height,
            "by_group": {
                g: finite.group_by(g)
                .agg(n=pl.len(), coverage=pl.col("hit").mean())
                .filter(pl.col("n") >= MIN_GROUP)
                .sort("coverage")
                .to_dicts()
                for g in GROUPS
            },
        }
        # What an API serving today would use: the latest window, new-scale certificates.
        last = pool["month"].max()
        latest = pool.filter(pl.col("month") > pl.lit(last).dt.offset_by(f"-{ROLL_WINDOW}mo"))
        new = latest.filter(pl.col("scale") == "new")
        use = new if new.height >= ROLL_MIN_ROWS else latest
        res = use["resid"].to_numpy()
        if res.size:
            shift = float(np.median(res))
            q = conformal_quantile(np.abs(res - shift), lvl)
            serving[str(lvl)] = {"lo": shift - q, "hi": shift + q, "n": int(res.size)}
            # Residual quantiles for band probabilities in the API (D-021).
            serving["residual_quantiles"] = [
                float(v) for v in np.quantile(res, np.linspace(0, 1, RESID_GRID))
            ]
            # What the API uses: the same window, split by predicted rating (D-022).
            serving["bins"] = binned_calibration(use["pred"].to_numpy(), res, LEVELS)
            serving["window"] = {
                "first_month": str(use["month"].min()),
                "last_month": str(last),
                "scale": "new" if use is new else "all",
                "n": int(res.size),
            }
    return out, serving


def coverage_by_group(d: pl.DataFrame, q: float, group: str) -> pl.DataFrame:
    return (
        d.with_columns(hit=(pl.col("pred") - pl.col(TARGET)).abs() <= q)
        .group_by(group)
        .agg(n=pl.len(), coverage=pl.col("hit").mean())
        .filter(pl.col("n") >= MIN_GROUP)
        .sort("coverage")
    )


def shap_top(
    booster: lgb.Booster, df: pl.DataFrame, cols: list[str], cats: dict[str, list[str]], k: int = 10
) -> list[tuple[str, float]]:
    sample = df.sample(min(5000, df.height), seed=42)
    x, _ = to_model_frame(sample, cols, cats)
    contrib = np.asarray(booster.predict(x, pred_contrib=True))[:, :-1]
    imp = np.abs(contrib).mean(axis=0)
    order = np.argsort(-imp)[:k]
    return [(cols[i], float(imp[i])) for i in order]


def serving_meta(
    tier: str,
    cols: list[str],
    cats: dict[str, list[str]],
    conf: dict[str, Any],
    serving: dict[str, Any],
    info: dict[str, Any],
    r_test: Result,
    df: pl.DataFrame,
) -> dict[str, Any]:
    """Everything the API needs next to the booster (D-021)."""
    numeric = [c for c in cols if c not in cats]
    ranges = {
        c: [float(df[c].min()), float(df[c].max())]  # type: ignore[arg-type]
        for c in numeric
    }
    rolling90 = info["conformal_rolling"]["0.9"]
    return {
        "tier": tier,
        "columns": cols,
        "categories": cats,
        "numeric_ranges": ranges,
        "conformal_q": {k: v["q"] for k, v in conf.items()},
        "interval_new_scale": serving,
        "test": {
            "mae": r_test.metrics["mae"],
            "r2": r_test.metrics["r2"],
            "macro_f1": r_test.metrics["macro_f1"],
            "n": r_test.n,
            "coverage_90_rolling": rolling90["coverage_test"],
            "coverage_90_by_type": {
                g["dwellingtypedescr"]: g["coverage"]
                for g in rolling90["by_group"]["dwellingtypedescr"]
            },
        },
        "rounds": info["rounds"],
        "train_through": str(df.filter(pl.col("split") == "train")["assessment_date"].max()),
        "git_sha": git_sha(),
        "data_hash": data_hash(),
    }


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def data_hash() -> str:
    snap = Path("data/SNAPSHOT.md")
    if not snap.exists():
        return "unknown"
    for line in snap.read_text(encoding="utf-8").splitlines():
        if line.startswith("- sha256:"):
            return line.split(":", 1)[1].strip()[:12]
    return "unknown"


def run(
    clean: Path, tiers: list[str], sample: int | None, boot: int, out_dir: Path
) -> dict[str, Any]:
    meta = [
        TARGET,
        "assessment_date",
        "split",
        "fp_seen_before",
        "countyname",
        "dwellingtypedescr",
        "year_of_construction",
        "mainspaceheatingfuel",
        "mainwaterheatingfuel",
        "hssupplheatfraction",
        "supplshfuel",
        "issystemapplicable",
        "overrideisfossilfuelusedonsite",
        "rating_scale",
    ]
    wanted = list(dict.fromkeys(meta + [c for t in tiers for c in tier_columns(t)]))
    available = set(pl.read_parquet_schema(clean))
    df = prepare(pl.read_parquet(clean, columns=[c for c in wanted if c in available]))
    if sample:
        df = df.sample(sample, seed=42)
    train = df.filter(pl.col("split") == "train")
    val_all = df.filter(pl.col("split") == "val")
    test_all = df.filter(pl.col("split") == "test")
    val = val_all.filter(~pl.col("fp_seen_before"))
    test = test_all.filter(~pl.col("fp_seen_before"))

    results: list[Result] = []
    extra: dict[str, Any] = {
        "tiers": {},
        "n": {
            "train": train.height,
            "val": val.height,
            "test": test.height,
            "test_all": test_all.height,
        },
    }

    # T3.1 baselines (they use T0 information only)
    for name, by in (
        ("global_median", []),
        ("median_type_decade", ["dwellingtypedescr", "decade"]),
    ):
        bm = GroupMedian(by).fit(train)
        for set_name, part in (("val", val), ("test", test)):
            r, _ = evaluate(
                part,
                bm.predict(part).to_numpy(),
                "T0",
                name,
                set_name,
                boot if set_name == "test" else 0,
            )
            results.append(r)

    for tier in tiers:
        cols = tier_columns(tier)
        t0 = time.time()
        booster, cats = fit_lgbm(train, val, cols)
        info: dict[str, Any] = {
            "n_features": len(cols),
            "rounds": booster.best_iteration,
            "fit_seconds": round(time.time() - t0, 1),
        }
        p_val = predict(booster, val, cols, cats)
        p_test = predict(booster, test, cols, cats)
        r_val, d_val = evaluate(val, p_val, tier, "lightgbm", "val", 0)
        r_test, d_test = evaluate(test, p_test, tier, "lightgbm", "test", boot)
        r_all, _ = evaluate(
            test_all, predict(booster, test_all, cols, cats), tier, "lightgbm", "test_all_rows", 0
        )
        results += [r_val, r_test, r_all]

        # T3.3 conformal: calibrate on all of 2024, and on its last quarter (recent window)
        resid = np.abs(d_val["pred"].to_numpy() - d_val[TARGET].to_numpy())
        recent = d_val.filter(pl.col("assessment_date") >= pl.date(2024, 10, 1))
        resid_recent = np.abs(recent["pred"].to_numpy() - recent[TARGET].to_numpy())
        conf: dict[str, Any] = {}
        for lvl in LEVELS:
            q = conformal_quantile(resid, lvl)
            qr = conformal_quantile(resid_recent, lvl)
            conf[str(lvl)] = {
                "q": q,
                "width": 2 * q,
                "coverage_test": coverage(d_test["pred"], d_test[TARGET], q),
                "q_recent": qr,
                "coverage_test_recent": coverage(d_test["pred"], d_test[TARGET], qr),
                "by_group": {g: coverage_by_group(d_test, q, g).to_dicts() for g in GROUPS},
            }
        info["conformal"] = conf
        info["conformal_rolling"], serving = rolling_intervals(d_val, d_test)

        # MAE slices (brief section 6) and drift by half-year
        info["mae_by_type"] = (
            d_test.group_by("dwellingtypedescr")
            .agg(n=pl.len(), mae=(pl.col("pred") - pl.col(TARGET)).abs().mean())
            .sort("mae")
            .to_dicts()
        )
        info["mae_by_decade"] = (
            d_test.group_by("decade")
            .agg(n=pl.len(), mae=(pl.col("pred") - pl.col(TARGET)).abs().mean())
            .sort("decade")
            .to_dicts()
        )
        both = pl.concat([d_val, d_test], how="diagonal_relaxed")
        info["drift"] = (
            both.with_columns(
                half=pl.col("assessment_date").dt.strftime("%Y")
                + pl.when(pl.col("assessment_date").dt.month() <= 6)
                .then(pl.lit("-H1"))
                .otherwise(pl.lit("-H2"))
            )
            .group_by("half")
            .agg(
                n=pl.len(),
                mae=(pl.col("pred") - pl.col(TARGET)).abs().mean(),
                bias=(pl.col("pred") - pl.col(TARGET)).mean(),
                mean_true=pl.col(TARGET).mean(),
            )
            .sort("half")
            .to_dicts()
        )
        info["drift_by_scale"] = (
            []
            if "rating_scale" not in d_test.columns
            else d_test.group_by("rating_scale")
            .agg(
                n=pl.len(),
                mae=(pl.col("pred") - pl.col(TARGET)).abs().mean(),
                bias=(pl.col("pred") - pl.col(TARGET)).mean(),
            )
            .sort("rating_scale")
            .to_dicts()
        )
        info["shap_top"] = shap_top(booster, test, cols, cats)

        # Side comparison with prior work: random 80/20 over all periods (brief section 6)
        shuffled = df.sample(fraction=1.0, shuffle=True, seed=7)
        cut = int(shuffled.height * 0.8)
        stop = int(cut * 0.9)
        rb, rcats = fit_lgbm(shuffled[:stop], shuffled[stop:cut], cols)
        r_rand, _ = evaluate(
            shuffled[cut:],
            predict(rb, shuffled[cut:], cols, rcats),
            tier,
            "lightgbm",
            "random_20pct",
            0,
        )
        results.append(r_rand)

        model_dir = Path("data/processed/models")
        model_dir.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(model_dir / f"{tier}.txt"), num_iteration=booster.best_iteration)
        (model_dir / f"{tier}_meta.json").write_text(
            json.dumps(
                serving_meta(tier, cols, cats, conf, serving, info, r_test, df),
                indent=1,
            ),
            encoding="utf-8",
        )
        extra["tiers"][tier] = info
        print(
            f"{tier}: {len(cols)} features, {booster.best_iteration} rounds, "
            f"{info['fit_seconds']}s, test MAE {r_test.metrics['mae']:.1f}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "tier": r.tier,
            "model": r.model,
            "eval_set": r.eval_set,
            "n": r.n,
            **{k: round(v, 4) for k, v in r.metrics.items()},
            **{f"{k}_ci_lo": round(v[0], 4) for k, v in r.ci.items()},
            **{f"{k}_ci_hi": round(v[1], 4) for k, v in r.ci.items()},
        }
        for r in results
    ]
    pl.DataFrame(rows).write_csv(out_dir / "03_results.csv")
    (out_dir / "03_details.json").write_text(
        json.dumps(extra, indent=1, default=str), encoding="utf-8"
    )

    exp = out_dir / "experiments.csv"
    sha, dh, stamp = git_sha(), data_hash(), time.strftime("%Y%m%dT%H%M%S")
    exp_rows = [
        {
            "run_id": f"{stamp}-{r.tier}-{r.model}",
            "tier": r.tier,
            "model": r.model,
            "eval_set": r.eval_set,
            "params": json.dumps(PARAMS if r.model == "lightgbm" else {}),
            "mae": round(r.metrics["mae"], 3),
            "r2": round(r.metrics["r2"], 4),
            "macro_f1": round(r.metrics["macro_f1"], 4),
            "data_hash": dh,
            "git_sha": sha,
            "sample": sample or 0,
        }
        for r in results
    ]
    new = pl.DataFrame(exp_rows)
    (pl.concat([pl.read_csv(exp), new], how="diagonal_relaxed") if exp.exists() else new).write_csv(
        exp
    )
    return {"rows": rows, "extra": extra}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, default=CLEAN_FILE)
    parser.add_argument("--tiers", nargs="+", default=list(TIERS))
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    run(args.clean, args.tiers, args.sample, args.bootstrap, args.out_dir)


if __name__ == "__main__":
    main()
