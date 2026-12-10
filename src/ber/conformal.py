"""Split conformal prediction intervals (brief T3.3).

The model is fitted on the training period; residuals on a later calibration period
(validation, 2024) set the interval width. Two score types:

- absolute: |y - p|. Same width for every home.
- scaled: |y - p| / max(p, FLOOR). Width grows with the predicted rating, which matches
  how errors behave here (a G-rated home is harder to pin down than an A-rated one).

Coverage is guaranteed only if calibration and test rows are exchangeable. With drift
between 2024 and 2025+ it is not, so test coverage is measured, not assumed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FLOOR = 25.0
MODES = ("absolute", "scaled")


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    """The ceil((n + 1) * level)-th smallest score; infinite if that exceeds n."""
    n = scores.size
    k = math.ceil((n + 1) * level)
    if k > n:
        return math.inf
    return float(np.partition(scores, k - 1)[k - 1])


def _scale(pred: np.ndarray, mode: str) -> np.ndarray:
    if mode == "absolute":
        return np.ones_like(pred, dtype=float)
    return np.asarray(np.maximum(pred, FLOOR), dtype=float)


@dataclass(frozen=True)
class SplitConformal:
    mode: str
    q: dict[float, float]

    def interval(self, pred: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
        half = self.q[level] * _scale(pred, self.mode)
        return pred - half, pred + half


def fit_split_conformal(
    y_cal: np.ndarray, pred_cal: np.ndarray, levels: tuple[float, ...], mode: str
) -> SplitConformal:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    scores = np.abs(y_cal - pred_cal) / _scale(pred_cal, mode)
    return SplitConformal(mode, {lv: conformal_quantile(scores, lv) for lv in levels})
