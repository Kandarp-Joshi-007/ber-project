"""Metrics from PROJECT_BRIEF.md section 6, plus a block bootstrap for CIs."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import polars as pl
from numpy.typing import ArrayLike
from sklearn.metrics import balanced_accuracy_score, f1_score

from ber.scales import NEW_BANDS

NEW_ORDER = {b: i for i, (b, _) in enumerate(NEW_BANDS)}


def regression_metrics(y: ArrayLike, pred: ArrayLike) -> dict[str, float]:
    ya = np.asarray(y, dtype=float)
    pa = np.asarray(pred, dtype=float)
    err = pa - ya
    sst = float(((ya - ya.mean()) ** 2).sum())
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "r2": 1.0 - float((err**2).sum()) / sst if sst > 0 else 0.0,
    }


def band_metrics(truth: Sequence[str], pred: Sequence[str]) -> dict[str, float]:
    t = pl.Series(list(truth), dtype=pl.String).replace_strict(NEW_ORDER).to_numpy()
    p = pl.Series(list(pred), dtype=pl.String).replace_strict(NEW_ORDER).to_numpy()
    return {
        "macro_f1": float(f1_score(t, p, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(t, p)),
        "exact": float((t == p).mean()),
        "within_one": float((np.abs(t - p) <= 1).mean()),
    }


def block_bootstrap_ci(
    df: pl.DataFrame,
    stat: Callable[[pl.DataFrame], float],
    block: str,
    n: int = 200,
    level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile CI from resampling whole blocks (e.g. assessment months) with
    replacement, which respects correlation within a block."""
    rng = np.random.default_rng(seed)
    parts = df.partition_by(block, maintain_order=True)
    stats = []
    for _ in range(n):
        idx = rng.integers(0, len(parts), len(parts))
        stats.append(stat(pl.concat([parts[i] for i in idx])))
    lo, hi = np.quantile(stats, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)
