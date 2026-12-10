"""End-to-end smoke test on the first 10k rows of the real snapshot (skips in CI)."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from ber.clean import clean, load_clean_config
from ber.config import load_split_config
from ber.split import add_split_columns

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw" / "building_energy_ratings.parquet"


@pytest.mark.skipif(not RAW.exists(), reason="raw snapshot not downloaded")
def test_clean_and_split_on_a_sample() -> None:
    raw = pl.read_parquet(RAW, n_rows=10_000)
    out, log = clean(raw, load_clean_config(REPO / "configs" / "clean.yaml"))
    final = add_split_columns(out, load_split_config(REPO / "configs" / "split.yaml"))
    assert 0 < final.height <= raw.height
    assert final["assessment_date"].null_count() == 0
    assert set(final["split"].unique()) <= {"train", "val", "test"}
    assert "Provisional" not in final["typeofrating"].to_list()
    assert sum(r.rows_removed for r in log) == raw.height - final.height
