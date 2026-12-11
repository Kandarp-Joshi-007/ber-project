"""End-to-end Phase 3 run on synthetic data (T0 only, so it is fast)."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ber.report3 import ladder, render
from ber.train import run, tier_fossil_free


def _synthetic(n: int = 3000) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    start = date(2015, 1, 1)
    days = rng.integers(0, 11 * 365, n)
    d = [start + timedelta(days=int(x)) for x in days]
    year = rng.integers(1900, 2020, n)
    area = rng.uniform(40, 250, n)
    ber = 500 - 0.2 * (year - 1900) * 1.0 - 0.3 * area + rng.normal(0, 20, n)
    split = ["train" if x <= date(2023, 12, 31) else "val" if x.year == 2024 else "test" for x in d]
    return pl.DataFrame(
        {
            "countyname": rng.choice(["Co. Cork", "Co. Mayo"], n),
            "dwellingtypedescr": rng.choice(["Detached house", "Mid-floor apartment"], n),
            "year_of_construction": year,
            "groundfloorarea(sq_m)": area,
            "nostoreys": rng.integers(1, 3, n),
            "typeofrating": rng.choice(["Existing", "Final"], n),
            "berrating": ber,
            "assessment_date": d,
            "split": split,
            "fp_seen_before": [False] * n,
            "mainspaceheatingfuel": rng.choice(["Electricity", "Mains Gas"], n),
            "mainwaterheatingfuel": ["Electricity"] * n,
            "hssupplheatfraction": [0.0] * n,
            "supplshfuel": [1.0] * n,
            "issystemapplicable": [None] * n,
            "overrideisfossilfuelusedonsite": [None] * n,
        },
        schema_overrides={
            "issystemapplicable": pl.Float64,
            "overrideisfossilfuelusedonsite": pl.Float64,
        },
    )


def test_run_and_report_on_synthetic_data(tmp_path: Path, monkeypatch: Any) -> None:
    clean = tmp_path / "clean.parquet"
    _synthetic().write_parquet(clean)
    monkeypatch.chdir(tmp_path)
    out = run(clean, ["T0"], sample=None, boot=5, out_dir=tmp_path / "reports")
    res = pl.read_csv(tmp_path / "reports" / "03_results.csv")
    t0 = res.filter((pl.col("model") == "lightgbm") & (pl.col("eval_set") == "test")).row(
        0, named=True
    )
    base = res.filter((pl.col("model") == "global_median") & (pl.col("eval_set") == "test")).row(
        0, named=True
    )
    assert t0["mae"] < base["mae"]  # the signal is learnable
    assert t0["mae_ci_lo"] <= t0["mae"] <= t0["mae_ci_hi"]
    assert (tmp_path / "data" / "processed" / "models" / "T0.txt").exists()
    assert (tmp_path / "reports" / "experiments.csv").exists()
    details = json.loads((tmp_path / "reports" / "03_details.json").read_text())
    assert 0.5 < details["tiers"]["T0"]["conformal"]["0.9"]["coverage_test"] <= 1.0
    roll = details["tiers"]["T0"]["conformal_rolling"]["0.9"]
    assert 0.7 < roll["coverage_test"] <= 1.0 and roll["mean_width"] > 0
    text = render(res, details)
    assert "Information ladder" in text and ladder(res).height == 3
    assert out["extra"]["n"]["test"] > 0


def test_t0_never_predicts_a0() -> None:
    df = pl.DataFrame({"x": [1]})
    assert df.select(tier_fossil_free("T0"))["fossil_free"][0] is False
