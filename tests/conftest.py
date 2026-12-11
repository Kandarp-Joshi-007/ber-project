"""Shared synthetic fixtures. CI never touches the real data."""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest

BASE_ROW: dict[str, Any] = {
    "countyname": "Co. Cork",
    "dwellingtypedescr": "Semi-detached house",
    "year_of_construction": 1990,
    "typeofrating": "Existing",
    "energyrating": "C1",
    "berrating": 160.0,
    "groundfloorarea(sq_m)": 100.0,
    "nostoreys": 2,
    "wallarea": 120.0,
    "windowarea": 20.0,
    "roofarea": 50.0,
    "uvaluewall": 0.5,
    "dateofassessment": "Apr  1 2015 12:00AM",
}


def make_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Build a raw-shaped frame: every row starts from BASE_ROW and overrides some fields."""
    return pl.DataFrame([{**BASE_ROW, **r} for r in rows], infer_schema_length=None)


@pytest.fixture
def frame_factory() -> Any:
    return make_frame


@pytest.fixture(scope="session")
def bundle_dir(tmp_path_factory: pytest.TempPathFactory) -> Any:
    from serving_fixtures import write_bundle

    return write_bundle(tmp_path_factory.mktemp("models"))
