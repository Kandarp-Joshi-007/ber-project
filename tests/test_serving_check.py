"""The serving check compares global and binned calibration on a later month."""

from __future__ import annotations

import numpy as np
import pytest

from ber.serving_check import evaluate, render


def test_binned_beats_global_when_bias_is_proportional() -> None:
    rng = np.random.default_rng(0)
    pred = rng.uniform(20, 400, 30000)
    resid = -0.25 * pred + rng.normal(0, 1, pred.size) * 0.1 * pred
    months = rng.choice([6, 7, 8], pred.size)
    types = rng.choice(["House", "Apartment"], pred.size)
    r = evaluate(pred, resid, months, (6, 7), 8, types)
    assert set(r["by_dwelling_type"]) == {"House", "Apartment"}
    assert r["mae_binned"] < r["mae_global"]
    assert r["cov_binned"] == pytest.approx(0.9, abs=0.03)
    assert r["worst_bin_binned"] > r["worst_bin_global"]
    text = render({"T0": [r]})
    assert "| T0 | 2026-06 to 2026-07 | 2026-08 |" in text
    assert "| Apartment |" in text
