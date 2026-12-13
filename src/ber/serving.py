"""Load the exported tier models and score one home (PROJECT_BRIEF.md T5.1, D-021).

A bundle directory holds `<tier>.txt` (LightGBM) and `<tier>_meta.json` (columns,
training categories, numeric ranges and serving calibration). Calibration uses the latest
3 months of new-scale certificates (D-020), split into bins by predicted rating (D-022).
For the bin a home falls in: estimate = model output + the bin's median residual;
interval = estimate +/- the bin's conformal quantile; P(band) = share of the bin's
residuals that would put the true rating inside the band.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from ber.conformal import binned_lookup
from ber.scales import NEW_BANDS, is_fossil_free_main, new_band_of

LEVELS = ("0.8", "0.9")
BAND_NAMES = tuple(b for b, _ in NEW_BANDS)


class InputError(ValueError):
    """The home cannot be scored as given (unknown tier, category or out-of-range value)."""


@dataclass(frozen=True)
class Interval:
    level: float
    low: float
    high: float


@dataclass(frozen=True)
class Prediction:
    tier: str
    rating: float
    intervals: list[Interval]
    band_probabilities: dict[str, float]
    band: str
    band_of_estimate: str
    fossil_free: bool | None


@dataclass(frozen=True)
class ModelInfo:
    tier: str
    test_mae: float
    recent_mae: float | None
    recent_coverage_90: float | None
    recent_month: str | None
    coverage_90_for_type: float | None
    train_through: str
    calibration_window: dict[str, Any]
    git_sha: str
    data_hash: str


@dataclass(frozen=True)
class Options:
    categories: dict[str, list[str]]
    numeric_ranges: dict[str, tuple[float, float]]


@dataclass(frozen=True)
class TierModel:
    tier: str
    booster: lgb.Booster
    meta: dict[str, Any]

    @property
    def columns(self) -> list[str]:
        return list(self.meta["columns"])

    @property
    def categories(self) -> dict[str, list[str]]:
        return dict(self.meta["categories"])

    def frame(self, home: Mapping[str, Any]) -> pd.DataFrame:
        missing = [c for c in self.columns if c not in home]
        if missing:
            raise InputError(f"missing fields: {', '.join(missing)}")
        out: dict[str, Any] = {}
        for c in self.columns:
            v = home[c]
            if c in self.categories:
                levels = self.categories[c]
                if v is not None and v not in levels:
                    raise InputError(f"{c}: {v!r} is not a known value")
                out[c] = pd.Categorical([v], categories=levels)
            else:
                x = math.nan if v is None else float(v)
                lo, hi = self.meta["numeric_ranges"][c]
                if not math.isnan(x) and not lo <= x <= hi:
                    raise InputError(f"{c}: {x:g} is outside the training range {lo:g} to {hi:g}")
                out[c] = np.array([x], dtype=float)
        return pd.DataFrame(out)


def _band_probabilities(
    rating: float, resid_q: np.ndarray, fossil_free: bool | None
) -> dict[str, float]:
    """P(true rating in each band) from the empirical residual distribution.

    The CDF of the true rating is F(t) = share of residuals <= t - rating, interpolated
    between the stored quantiles. A0 needs fossil-free fuels; when they are unknown
    (fossil_free is None or False) the mass at or below 42 stays in A.
    """
    probs = np.linspace(0.0, 1.0, resid_q.size)

    def cdf(t: float) -> float:
        return float(np.interp(t - rating, resid_q, probs, left=0.0, right=1.0))

    out: dict[str, float] = {}
    lower = 0.0
    for name, upper in NEW_BANDS:
        if name == "A0" and not fossil_free:
            out[name] = 0.0
            continue
        cum = 1.0 if math.isinf(upper) else cdf(upper)
        out[name] = max(cum - lower, 0.0)
        lower = cum
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


class ModelBundle:
    def __init__(self, models: dict[str, TierModel]) -> None:
        self._models = models

    @classmethod
    def load(cls, directory: Path) -> ModelBundle:
        models: dict[str, TierModel] = {}
        for meta_path in sorted(Path(directory).glob("T*_meta.json")):
            tier = meta_path.name.removesuffix("_meta.json")
            booster_path = meta_path.with_name(f"{tier}.txt")
            if not booster_path.exists():
                raise FileNotFoundError(booster_path)
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            models[tier] = TierModel(tier, lgb.Booster(model_file=str(booster_path)), meta)
        if not models:
            raise FileNotFoundError(f"no models in {directory} (run python -m ber.export)")
        return cls(models)

    @property
    def tiers(self) -> tuple[str, ...]:
        return tuple(self._models)

    def _model(self, tier: str) -> TierModel:
        if tier not in self._models:
            raise InputError(f"tier {tier!r} is not served; available: {', '.join(self.tiers)}")
        return self._models[tier]

    def predict(self, tier: str, home: Mapping[str, Any]) -> Prediction:
        m = self._model(tier)
        x = m.frame(home)
        raw = float(np.asarray(m.booster.predict(x))[0])
        cal = binned_lookup(m.meta["interval_new_scale"]["bins"], raw)
        resid_q = np.asarray(cal["residual_quantiles"], dtype=float)
        # The model learned mostly old-method certificates; DEAP 4.3 certificates rate the
        # same home lower, by more for worse homes (D-018, D-022). The estimate is shifted
        # by the median residual of recent certificates with a similar raw prediction,
        # which is also the centre of the intervals.
        rating = raw + float(cal["shift"])
        intervals = [
            Interval(float(lvl), rating - cal["q"][lvl], rating + cal["q"][lvl])
            for lvl in LEVELS
            if lvl in cal["q"]
        ]
        fossil_free: bool | None = None
        if "mainspaceheatingfuel" in m.columns:
            fossil_free = is_fossil_free_main(
                home.get("mainspaceheatingfuel"), home.get("mainwaterheatingfuel")
            )
        probs = _band_probabilities(raw, resid_q, fossil_free)
        return Prediction(
            tier=tier,
            rating=rating,
            intervals=intervals,
            band_probabilities=probs,
            band=max(probs, key=probs.__getitem__),
            band_of_estimate=new_band_of(rating, bool(fossil_free)),
            fossil_free=fossil_free,
        )

    def info(self, tier: str, dwelling_type: str | None = None) -> ModelInfo:
        meta = self._model(tier).meta
        # `recent_check` is written by ber.serving_check: the served method on a later month.
        recent = meta.get("recent_check", {})
        by_type = recent.get("coverage_90_by_type", {})
        return ModelInfo(
            tier=tier,
            test_mae=float(meta["test"]["mae"]),
            recent_mae=recent.get("mae"),
            recent_coverage_90=recent.get("coverage_90"),
            recent_month=recent.get("evaluated_on"),
            coverage_90_for_type=by_type.get(dwelling_type) if dwelling_type else None,
            train_through=str(meta["train_through"]),
            calibration_window=dict(meta["interval_new_scale"]["window"]),
            git_sha=str(meta["git_sha"]),
            data_hash=str(meta["data_hash"]),
        )

    def options(self, tier: str) -> Options:
        meta = self._model(tier).meta
        return Options(
            categories={k: list(v) for k, v in meta["categories"].items()},
            numeric_ranges={k: (v[0], v[1]) for k, v in meta["numeric_ranges"].items()},
        )
