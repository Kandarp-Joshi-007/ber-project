"""Recalibration replaces the serving bins and leaves the model alone (D-026)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import polars as pl
import pytest
from serving_fixtures import synthetic_frame, write_bundle

from ber.fresh_check import START, first_unseen_day
from ber.recalibrate import holdout, render, save
from ber.serving import ModelBundle


def _drifted() -> pl.DataFrame:
    """Certificates that rate 30% lower than the bundle was calibrated for."""
    df = synthetic_frame(6000, seed=3)
    days = [date(2026, 12 if i % 3 == 2 else 10, 5) for i in range(df.height)]
    return df.with_columns(
        pl.col("berrating") * 0.7, pl.Series("assessment_date", days, dtype=pl.Date)
    )


def test_holdout_compares_both_corrections_on_the_last_month(tmp_path: Path) -> None:
    r = holdout(_drifted(), write_bundle(tmp_path / "m"), "T0", date(2026, 12, 1))
    assert r["n_cal"] == 4000
    assert r["current"]["0.9"]["n"] == r["new"]["0.9"]["n"] == 2000
    assert r["new"]["0.9"]["mae_served"] < r["current"]["0.9"]["mae_served"]
    assert r["new"]["0.9"]["coverage"] == pytest.approx(0.9, abs=0.03)
    assert "Separate ends" in render({"T0": r}, date(2026, 12, 1), {"sha256": "ab"}, 6000)


def test_save_replaces_bins_and_the_bundle_still_serves(tmp_path: Path) -> None:
    models = write_bundle(tmp_path / "m", ("T0",))
    path = models / "T0_meta.json"
    before, booster = json.loads(path.read_text()), (models / "T0.txt").read_bytes()
    df = _drifted()
    save(df, models, "T0", holdout(df, models, "T0", date(2026, 12, 1)))
    after = json.loads(path.read_text())
    # The committed calibration has now seen December, so it is no longer compared.
    assert "current" not in holdout(df, models, "T0", date(2026, 12, 1))
    assert (models / "T0.txt").read_bytes() == booster
    assert after["interval_new_scale"]["window"]["n"] == df.height
    assert after["interval_new_scale"]["bins"] != before["interval_new_scale"]["bins"]
    assert after["recent_check"]["evaluated_on"] == "2026-12"
    for key in ("interval_new_scale", "recent_check"):
        before.pop(key), after.pop(key)
    assert after == before
    home = {c: df[c][0] for c in before["columns"]}
    assert ModelBundle.load(models).predict("T0", home).rating < 400


def test_next_check_starts_after_the_calibration_window(tmp_path: Path) -> None:
    models = write_bundle(tmp_path / "m", ("T0",))
    assert first_unseen_day(models, ("T0",)) == START
    df = _drifted()
    save(df, models, "T0", holdout(df, models, "T0", date(2026, 12, 1)))
    assert first_unseen_day(models, ("T0",)) == date(2026, 12, 6)
