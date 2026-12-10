"""docs/feature_tiers.csv: every column in exactly one tier with a reason (T1.4)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TIERS = {"T0", "T1", "T2", "Leaky", "Drop"}


def _rows() -> list[dict[str, str]]:
    with (REPO / "docs" / "feature_tiers.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _tier() -> dict[str, str]:
    return {r["column"]: r["tier"] for r in _rows()}


def test_each_column_once_with_a_valid_tier_and_reason() -> None:
    rows = _rows()
    names = [r["column"] for r in rows]
    assert len(names) == len(set(names))
    assert all(r["tier"] in TIERS for r in rows)
    assert all(r["reason"].strip() for r in rows)


def test_brief_leaky_columns_are_never_features() -> None:
    t = _tier()
    for c in ["berrating", "energyrating", "co2rating", "heatlossindicator"]:
        assert t[c] == "Leaky", c
    for c, tier in t.items():
        if "primaryenergy" in c or "deliveredenergy" in c:
            assert tier == "Leaky", c


def test_brief_t0_columns() -> None:
    t = _tier()
    for c in ["countyname", "dwellingtypedescr", "year_of_construction", "groundfloorarea(sq_m)"]:
        assert t[c] == "T0", c


def test_u_values_need_a_surveyor() -> None:
    t = _tier()
    assert all(t[c] == "T2" for c in t if c.startswith("uvalue"))


def test_matches_the_snapshot_columns_when_data_is_present() -> None:
    raw = REPO / "data" / "raw" / "building_energy_ratings.parquet"
    if not raw.exists():
        pytest.skip("raw snapshot not downloaded (CI never downloads it)")
    import pyarrow.parquet as pq

    cols = set(pq.ParquetFile(raw).schema_arrow.names)
    assert cols <= set(_tier())
