"""Split conformal prediction intervals (PROJECT_BRIEF.md T3.3).

Calibrate on validation residuals, apply to test. Coverage holds only if validation and
test are exchangeable; the time split tests exactly that (drift, RQ4).
"""

from __future__ import annotations

import math

import numpy as np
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
