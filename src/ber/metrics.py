"""Evaluation metrics from PROJECT_BRIEF.md section 6, with month-block bootstrap CIs.

Bootstrap: certificates from the same month share conditions (assessor workload, scheme
rule changes), so rows are not independent. We resample whole months with replacement.
Every metric is computed from per-month sufficient statistics, so each replicate is cheap.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ber.scales import NEW_BANDS

BAND_ORDER: list[str] = [b for b, _ in NEW_BANDS]
_IDX = {b: i for i, b in enumerate(BAND_ORDER)}


def regression_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    e = y - p
    sse = float(np.sum(e**2))
    sst = float(np.sum((y - y.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(sse / y.size)),
        "r2": 1 - sse / sst if sst > 0 else float("nan"),
    }


def confusion(true_band: np.ndarray, pred_band: np.ndarray) -> np.ndarray:
    """Rows = true band, columns = predicted band, in BAND_ORDER. Unknown labels dropped."""
    k = len(BAND_ORDER)
    t = np.array([_IDX.get(b, -1) for b in true_band])
    p = np.array([_IDX.get(b, -1) for b in pred_band])
    ok = (t >= 0) & (p >= 0)
    return np.bincount(t[ok] * k + p[ok], minlength=k * k).reshape(k, k)


def band_metrics(cm: np.ndarray) -> dict[str, float]:
    """Accuracy, macro-F1, balanced accuracy and within-one-band accuracy.

    Macro-F1 and balanced accuracy average over bands that occur (in truth or in
    predictions for F1; in truth for balanced accuracy), so bands absent from a period
    neither help nor hurt.
    """
    total = float(cm.sum())
    tp = np.diag(cm).astype(float)
    true_n = cm.sum(axis=1).astype(float)
    pred_n = cm.sum(axis=0).astype(float)
    present = (true_n + pred_n) > 0
    denom = true_n + pred_n
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    recall = np.divide(tp, true_n, out=np.zeros_like(tp), where=true_n > 0)
    i, j = np.indices(cm.shape)
    return {
        "accuracy": float(tp.sum() / total) if total else float("nan"),
        "macro_f1": float(f1[present].mean()) if present.any() else float("nan"),
        "balanced_accuracy": float(recall[true_n > 0].mean()) if (true_n > 0).any() else 0.0,
        "within_one": float(cm[np.abs(i - j) <= 1].sum() / total) if total else float("nan"),
    }


def interval_metrics(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict[str, float]:
    return {
        "coverage": float(np.mean((y >= lo) & (y <= hi))),
        "mean_width": float(np.mean(hi - lo)),
    }


def _month_stats(
    y: np.ndarray, p: np.ndarray, group: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    _, inv = np.unique(group, return_inverse=True)
    n = np.bincount(inv).astype(float)
    return (
        inv,
        n,
        np.bincount(inv, np.abs(y - p)),
        np.bincount(inv, (y - p) ** 2),
        np.bincount(inv, y),
        np.bincount(inv, y**2),
    )


def block_bootstrap_ci(
    y: np.ndarray,
    p: np.ndarray,
    month: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
    true_band: np.ndarray | None = None,
    pred_band: np.ndarray | None = None,
) -> dict[str, tuple[float, float]]:
    """Percentile CIs for MAE, RMSE, R2 and, if bands are given, the band metrics."""
    inv, n, sae, sse, sy, syy = _month_stats(y, p, month)
    m = n.size
    cms: Any = None
    if true_band is not None and pred_band is not None:
        cms = np.stack([confusion(true_band[inv == g], pred_band[inv == g]) for g in range(m)])
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {}
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, m, m), minlength=m).astype(float)
        nn = w @ n
        sst = w @ syy - (w @ sy) ** 2 / nn
        vals = {
            "mae": (w @ sae) / nn,
            "rmse": float(np.sqrt((w @ sse) / nn)),
            "r2": 1 - (w @ sse) / sst,
        }
        if cms is not None:
            vals.update(band_metrics(np.tensordot(w, cms, axes=1)))
        for k, v in vals.items():
            draws.setdefault(k, []).append(float(v))
    q = (100 * alpha / 2, 100 * (1 - alpha / 2))
    return {
        k: (float(np.percentile(v, q[0])), float(np.percentile(v, q[1]))) for k, v in draws.items()
    }
