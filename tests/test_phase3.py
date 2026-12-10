"""End-to-end Phase 3 run on a small synthetic frame shaped like ber_clean.parquet."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

pytest.importorskip("lightgbm")

from ber import phase3
from ber.tiers import tier_features

STRINGS = {
    "countyname": ["Co. Cork", "Dublin 4", "Co. Kerry"],
    "dwellingtypedescr": ["Semi-detached house", "Mid-floor apartment"],
    "typeofrating": ["Existing", "Final"],
    "mainspaceheatingfuel": ["Mains Gas", "Electricity", "Heating Oil"],
    "mainwaterheatingfuel": ["Mains Gas", "Electricity"],
}
INTS = {"year_of_construction", "nostoreys", "issolarpvbatterypresent"}


def _frame(n: int, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    start = date(2019, 1, 1)
    days = rng.integers(0, (date(2026, 6, 30) - start).days, n)
    d = [start + timedelta(days=int(x)) for x in days]
    cols: dict[str, object] = {}
    for c in tier_features("T2"):
        if c in STRINGS:
            cols[c] = rng.choice(STRINGS[c], n)
        elif c in INTS:
            cols[c] = (
                rng.integers(1950, 2025, n)
                if c == "year_of_construction"
                else rng.integers(0, 3, n)
            )
        else:
            cols[c] = rng.normal(0, 1, n)
    df = pl.DataFrame(cols).with_columns(
        pl.col("*").exclude(list(STRINGS) + list(INTS)).cast(pl.Float64),
    )
    # Ratings fall with build year, as in the real data.
    y = 400 - 3 * (df["year_of_construction"].to_numpy() - 1950) + rng.normal(0, 20, n)
    split = ["train" if x.year <= 2023 else "val" if x.year == 2024 else "test" for x in d]
    return df.with_columns(
        berrating=pl.Series(np.clip(y, 10, 600)),
        assessment_date=pl.Series(d),
        split=pl.Series(split),
        fp_seen_before=pl.Series(rng.random(n) < 0.01),
    )


def test_phase3_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = tmp_path / "clean.parquet"
    _frame(6000).write_parquet(data)
    cfg = yaml.safe_load(Path("configs/model.yaml").read_text())
    cfg["training"]["max_rounds"] = 50
    cfg["lightgbm"]["num_leaves"] = 15
    cfg["evaluation"]["bootstrap_reps"] = 20
    cfg["evaluation"]["shap_sample"] = 200
    cfg["evaluation"]["min_group_rows"] = 10
    cfg_path = tmp_path / "model.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    reports = tmp_path / "reports"
    monkeypatch.setattr(phase3, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(
        "sys.argv",
        ["phase3", "--data", str(data), "--config", str(cfg_path), "--reports", str(reports)],
    )
    phase3.main()

    res = pl.read_csv(reports / "03_results.csv")
    test = res.filter(pl.col("eval_set") == "test")
    # 2 baselines + 3 tiers x (train, train+val)
    assert test.height == 8
    assert set(res["eval_set"]) == {"val", "test", "test_all"}
    lgbm = test.filter((pl.col("model") == "lightgbm") & (pl.col("trained_on") == "train"))
    base = test.filter(pl.col("model") == "global_median")["mae"][0]
    assert (lgbm["mae"] < base).all()
    assert (test["mae_lo"] <= test["mae"]).all() and (test["mae"] <= test["mae_hi"]).all()
    cov = pl.read_csv(reports / "03_coverage.csv")
    overall = cov.filter((pl.col("group_by") == "all") & (pl.col("level") == 0.9))
    assert overall.height == 6
    assert (overall["coverage"] > 0.8).all()
    assert (reports / "figures" / "03_information_ladder.png").stat().st_size > 1000
    text = (reports / "03_models.md").read_text()
    assert "Information ladder" in text and "nan" not in text.lower().split("## results")[0]
    assert (tmp_path / "models" / "lgbm_T2.txt").exists()


def test_t0_never_predicts_a0_but_t2_can() -> None:
    f = pl.DataFrame(
        {
            "mainspaceheatingfuel": ["Electricity"],
            "mainwaterheatingfuel": ["Electricity"],
            "hssupplheatfraction": [0.0],
            "supplshfuel": [None],
            "issystemapplicable": [None],
            "overrideisfossilfuelusedonsite": [None],
        },
        schema_overrides={
            "supplshfuel": pl.Float64,
            "issystemapplicable": pl.Float64,
            "overrideisfossilfuelusedonsite": pl.Float64,
        },
    )
    pred = np.array([30.0])
    assert phase3.predicted_band(f, pred, None)[0] == "A"
    assert phase3.predicted_band(f, pred, "T0")[0] == "A"
    assert phase3.predicted_band(f, pred, "T1")[0] == "A0"
    assert phase3.predicted_band(f, pred, "T2")[0] == "A0"
