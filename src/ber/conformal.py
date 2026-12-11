"""Split conformal prediction intervals (PROJECT_BRIEF.md T3.3).

Calibrate on validation residuals, apply to test. Coverage holds only if validation and
test are exchangeable; the time split tests exactly that (drift, RQ4).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import ArrayLike


def conformal_quantile(abs_residuals: ArrayLike, level: float) -> float:
    """The ceil((n+1)*level)-th smallest absolute residual; inf if n is too small."""
    r = np.sort(np.asarray(abs_residuals, dtype=float))
    n = len(r)
    k = math.ceil((n + 1) * level)
    return float("inf") if k > n else float(r[k - 1])


def coverage(pred: ArrayLike, y: ArrayLike, q: float) -> float:
    p = np.asarray(pred, dtype=float)
    ya = np.asarray(y, dtype=float)
    return float((np.abs(ya - p) <= q).mean())


def rolling_mondrian(
    cal: pl.DataFrame,
    target: pl.DataFrame,
    level: float,
    window_months: int,
    group: str,
    min_rows: int,
    bias_shift: bool = True,
) -> pl.DataFrame:
    """Recalibrated intervals for a stream of monthly certificates (D-019).

    Both frames have `month` (first of month, Date), `resid` (truth minus prediction) and
    `group` (here: old or new rating scale). For each month in `target`, calibration uses
    only `cal` rows from the `window_months` months before it, in the same group. If that
    group has fewer than `min_rows` rows in the window, the whole window is used and
    `fallback` is True. With `bias_shift`, the window's median residual is added to the
    prediction first and the quantile is taken of residuals around it, which narrows the
    interval when the model is biased. No month ever sees its own or later labels.

    Returns `target` with `shift`, `lo`, `hi` (bounds on the residual: the interval for the
    rating is prediction + lo to prediction + hi) and `fallback`.
    """
    parts = []
    for (month, grp), rows in target.group_by("month", group, maintain_order=True):
        start = pl.lit(month).dt.offset_by(f"-{window_months}mo")
        window = cal.filter((pl.col("month") < month) & (pl.col("month") >= start))
        same = window.filter(pl.col(group) == grp)
        fallback = same.height < min_rows
        use = window if fallback else same
        r = use["resid"].to_numpy()
        shift = float(np.median(r)) if (bias_shift and r.size) else 0.0
        q = conformal_quantile(np.abs(r - shift), level) if r.size else math.inf
        parts.append(
            rows.with_columns(
                shift=pl.lit(shift),
                lo=pl.lit(shift - q),
                hi=pl.lit(shift + q),
                fallback=pl.lit(fallback),
            )
        )
    return pl.concat(parts)


def binned_calibration(
    pred: ArrayLike,
    resid: ArrayLike,
    levels: tuple[float, ...],
    n_bins: int = 10,
    grid: int = 101,
    min_rows: int = 500,
) -> list[dict[str, Any]]:
    """Mondrian conformal by predicted rating, for serving (D-022).

    Calibration rows are split into equal-count bins of the prediction. Each bin keeps its
    median residual (`shift`, the bias correction), the conformal quantile of residuals
    around that median per level (`q`), and `grid` residual quantiles for band
    probabilities. The last bin's `upper` is inf. Fewer bins are used when a bin would
    hold fewer than `min_rows` rows.
    """
    p = np.asarray(pred, dtype=float)
    r = np.asarray(resid, dtype=float)
    k = max(1, min(n_bins, p.size // min_rows))
    edges = np.quantile(p, np.linspace(0, 1, k + 1))[1:-1]
    which = np.searchsorted(edges, p, side="left")
    bins: list[dict[str, Any]] = []
    for i in range(k):
        rb = r[which == i]
        shift = float(np.median(rb))
        bins.append(
            {
                "upper": float(edges[i]) if i < k - 1 else math.inf,
                "n": int(rb.size),
                "shift": shift,
                "q": {str(lvl): conformal_quantile(np.abs(rb - shift), lvl) for lvl in levels},
                "residual_quantiles": [float(v) for v in np.quantile(rb, np.linspace(0, 1, grid))],
            }
        )
    return bins


def binned_lookup(bins: list[dict[str, Any]], pred: float) -> dict[str, Any]:
    """The calibration bin a prediction falls in (bins are (lower, upper])."""
    for b in bins:
        if pred <= b["upper"]:
            return b
    return bins[-1]
