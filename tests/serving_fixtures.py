"""A tiny synthetic model bundle with the real T0/T1 columns, for serving and API tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from ber.conformal import binned_calibration
from ber.features import tier_columns, to_model_frame

COUNTIES = ["Co. Cork", "Co. Dublin", "Dublin 15"]
TYPES = ["Detached house", "Semi-detached house", "Top-floor apartment"]
FUELS = ["Electricity", "Heating Oil", "Mains Gas"]


def synthetic_frame(n: int = 600, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    year = rng.integers(1900, 2026, n)
    fuel = rng.choice(FUELS, n)
    # Newer homes and electricity (heat pumps) rate lower, like the real data.
    rating = 400 - 2.8 * (year - 1900) - 60 * (fuel == "Electricity") + rng.normal(0, 25, n)
    return pl.DataFrame(
        {
            "countyname": rng.choice(COUNTIES, n),
            "dwellingtypedescr": rng.choice(TYPES, n),
            "year_of_construction": year,
            "typeofrating": rng.choice(["Existing", "Final"], n),
            "groundfloorarea(sq_m)": rng.uniform(40, 300, n),
            "nostoreys": rng.integers(1, 4, n),
            "mainspaceheatingfuel": fuel,
            "mainwaterheatingfuel": fuel,
            "noofchimneys": rng.integers(0, 3, n).astype(float),
            "noofopenflues": rng.integers(0, 2, n).astype(float),
            "ventilationmethod": rng.choice(["Natural vent.", "Whole house extract vent."], n),
            "structuretype": rng.choice(["Masonry", "Please select"], n),
            "undergroundheating": rng.choice(["NO", "YES"], n),
            "solarhotwaterheating": rng.choice(["NO", "YES"], n),
            "firstsolarpvnopanels": np.where(rng.random(n) < 0.8, np.nan, 10.0),
            "issolarpvbatterypresent": rng.integers(0, 2, n),
            "berrating": rating,
        }
    ).with_columns(pl.col("firstsolarpvnopanels").fill_nan(None))


def write_bundle(out: Path, tiers: tuple[str, ...] = ("T0", "T1"), whatif: bool = True) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    df = synthetic_frame()
    for tier in tiers:
        cols = tier_columns(tier)
        x, cats = to_model_frame(df, cols)
        params: dict[str, Any] = {"objective": "regression", "verbose": -1, "seed": 1}
        booster = lgb.train(params, lgb.Dataset(x, df["berrating"].to_numpy()), 30)
        booster.save_model(str(out / f"{tier}.txt"))
        pred = np.asarray(booster.predict(x))
        resid = df["berrating"].to_numpy() - pred
        numeric = [c for c in cols if c not in cats]
        meta = {
            "tier": tier,
            "columns": cols,
            "categories": cats,
            "numeric_ranges": {
                c: [float(df[c].min()), float(df[c].max())]  # type: ignore[arg-type]
                for c in numeric
            },
            "interval_new_scale": {
                "0.8": {"lo": -40.0, "hi": 40.0, "n": 600},
                "0.9": {"lo": -55.0, "hi": 50.0, "n": 600},
                "residual_quantiles": [
                    float(v) for v in np.quantile(resid, np.linspace(0, 1, 201))
                ],
                "bins": binned_calibration(pred, resid, (0.8, 0.9), n_bins=3, min_rows=150),
                "window": {
                    "first_month": "2026-09-01",
                    "last_month": "2026-12-01",
                    "scale": "new",
                    "n": 600,
                },
            },
            "test": {
                "mae": 50.0,
                "r2": 0.5,
                "macro_f1": 0.3,
                "n": 100,
                "coverage_90_rolling": 0.9,
                "coverage_90_by_type": {"Top-floor apartment": 0.86},
            },
            "recent_check": {
                "calibrated_on": ["2026-06", "2026-07", "2026-08"],
                "evaluated_on": "2026-09",
                "n": 100,
                "mae": 40.0,
                "coverage_90": 0.91,
                "coverage_90_by_type": {"Top-floor apartment": 0.86, "Detached house": 0.9},
            },
            "rounds": 30,
            "train_through": "2023-12-31",
            "git_sha": "test",
            "data_hash": "test",
        }
        (out / f"{tier}_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if whatif:
        (out / "whatif.json").write_text(json.dumps(WHATIF_TABLE), encoding="utf-8")
    return out


WHATIF_TABLE: dict[str, Any] = {
    "disclaimer": "These are associational estimates, not causal effects.",
    "basis": "test",
    "scenarios": {"wall": "Wall insulation", "heat_pump": "Heat pump"},
    "cells": [
        {
            "scenario": "wall",
            "type_group": "Semi-d / end terrace",
            "era": "1971-1990",
            "n": 900,
            "median_base": 250.0,
            "median_change": -40.0,
            "p10_change": -70.0,
            "p90_change": -15.0,
            "share_reaching_b2": 0.05,
            "support": 5000,
            "thin_support": False,
        },
        {
            "scenario": "heat_pump",
            "type_group": "Semi-d / end terrace",
            "era": "1971-1990",
            "n": 900,
            "median_base": 250.0,
            "median_change": -90.0,
            "p10_change": -130.0,
            "p90_change": -50.0,
            "share_reaching_b2": 0.2,
            "support": 150,
            "thin_support": True,
        },
    ],
}
