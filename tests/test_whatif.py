"""What-if scenarios (PROJECT_BRIEF.md Phase 4, RQ6): edits, grouping, summaries, pairs.

Everything here runs on tiny synthetic frames; CI never touches the real data.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import polars as pl
import pytest

from ber.whatif import (
    DISCLAIMER,
    MIN_CELL,
    SCENARIOS,
    apply_scenario,
    donor_profile,
    eligible,
    era,
    lookup,
    retrofit_pairs,
    summarise,
    support_counts,
    type_group,
)

HOME: dict[str, Any] = {
    "dwellingtypedescr": "Semi-detached house",
    "year_of_construction": 1975,
    "uvaluewall": 1.6,
    "firstwalluvalue": 1.6,
    "secondwalluvalue": None,
    "thirdwalluvalue": None,
    "uvalueroof": 0.9,
    "uvaluewindow": 3.1,
    "hsmainsystemefficiency": 85.0,
    "mainspaceheatingfuel": "Heating Oil",
    "mainwaterheatingfuel": "Heating Oil",
    "whmainsystemeff": 85.0,
    "heatsystemcontrolcat": 2,
    "firstboilerfueltype": None,
}


def frame(*overrides: dict[str, Any]) -> pl.DataFrame:
    return pl.DataFrame([{**HOME, **o} for o in overrides], infer_schema_length=None)


def test_scenarios_are_the_brief_upgrades_plus_a_package() -> None:
    assert list(SCENARIOS) == ["wall", "attic", "windows", "heat_pump", "package"]
    assert "not causal" in DISCLAIMER.lower() or "not a causal" in DISCLAIMER.lower()


@pytest.mark.parametrize(
    ("descr", "group"),
    [
        ("Detached house", "Detached"),
        ("Semi-detached house", "Semi-d / end terrace"),
        ("End of terrace house", "Semi-d / end terrace"),
        ("Mid-terrace house", "Mid-terrace"),
        ("Top-floor apartment", "Apartment"),
        ("Maisonette", "Apartment"),
        ("Basement Dwelling", "Apartment"),
        ("House", "Other house"),
    ],
)
def test_type_group(descr: str, group: str) -> None:
    out = pl.DataFrame({"dwellingtypedescr": [descr]}).select(type_group())
    assert out.item() == group


@pytest.mark.parametrize(
    ("year", "label"),
    [
        (1850, "pre-1919"),
        (1919, "1919-1945"),
        (1945, "1919-1945"),
        (1946, "1946-1970"),
        (1990, "1971-1990"),
        (2005, "1991-2005"),
        (2006, "2006+"),
        (2025, "2006+"),
    ],
)
def test_era_edges(year: int, label: str) -> None:
    out = pl.DataFrame({"year_of_construction": [year]}).select(era())
    assert out.item() == label


def test_wall_edit_only_lowers_known_u_values_and_leaves_rest() -> None:
    df = frame({}, {"secondwalluvalue": 0.15})
    out = apply_scenario(df, SCENARIOS["wall"], donor={})
    target = SCENARIOS["wall"].caps["uvaluewall"]
    assert out["uvaluewall"].to_list() == [target, target]
    assert out["firstwalluvalue"].to_list() == [target, target]
    # a missing wall stays missing; an already better wall is not made worse
    assert out["secondwalluvalue"].to_list() == [None, 0.15]
    assert out["uvalueroof"].to_list() == df["uvalueroof"].to_list()
    assert out.columns == df.columns


def test_eligibility_skips_homes_already_upgraded_and_group_heating() -> None:
    df = frame(
        {},
        {
            "uvaluewall": 0.3,
            "uvalueroof": 0.15,
            "uvaluewindow": 1.2,
            "hsmainsystemefficiency": 320.0,
        },
        {"firstboilerfueltype": 2.0},
    )
    got = {k: df.select(eligible(s)).to_series().to_list() for k, s in SCENARIOS.items()}
    assert got["wall"] == [True, False, True]
    assert got["attic"] == [True, False, True]
    assert got["windows"] == [True, False, True]
    assert got["heat_pump"] == [True, False, False]
    assert got["package"] == [True, False, False]


def test_missing_u_value_is_not_eligible() -> None:
    df = frame({"uvaluewall": None})
    assert df.select(eligible(SCENARIOS["wall"])).item() is False


def test_donor_profile_takes_median_and_mode_from_real_heat_pump_homes() -> None:
    train = pl.DataFrame(
        {
            "hsmainsystemefficiency": [300.0, 400.0, 500.0, 90.0],
            "year_of_construction": [1970, 1980, 1990, 1980],
            "mainspaceheatingfuel": ["Electricity", "Electricity", "Mains Gas", "Mains Gas"],
            "firstboilerfueltype": [None, None, None, None],
        }
    )
    donor = donor_profile(train, ["hsmainsystemefficiency", "mainspaceheatingfuel"])
    assert donor == {"hsmainsystemefficiency": 400.0, "mainspaceheatingfuel": "Electricity"}


def test_heat_pump_edit_copies_donor_values() -> None:
    donor = {"hsmainsystemefficiency": 380.0, "mainspaceheatingfuel": "Electricity"}
    out = apply_scenario(frame({}), SCENARIOS["heat_pump"], donor=donor)
    assert out["hsmainsystemefficiency"].item() == 380.0
    assert out["mainspaceheatingfuel"].item() == "Electricity"
    assert out["uvaluewall"].item() == HOME["uvaluewall"]


def test_package_applies_fabric_caps_and_heat_pump() -> None:
    donor = {"hsmainsystemefficiency": 380.0}
    out = apply_scenario(frame({}), SCENARIOS["package"], donor=donor)
    assert out["uvaluewall"].item() == SCENARIOS["wall"].caps["uvaluewall"]
    assert out["uvalueroof"].item() == SCENARIOS["attic"].caps["uvalueroof"]
    assert out["uvaluewindow"].item() == SCENARIOS["windows"].caps["uvaluewindow"]
    assert out["hsmainsystemefficiency"].item() == 380.0


def test_summarise_quantiles_and_hides_small_cells() -> None:
    n = MIN_CELL + 10
    d = pl.DataFrame(
        {
            "scenario": ["wall"] * n + ["wall"] * 3,
            "type_group": ["Detached"] * n + ["Apartment"] * 3,
            "era": ["1971-1990"] * (n + 3),
            "base": [300.0] * (n + 3),
            "after": list(np.linspace(150, 250, n)) + [100.0] * 3,
            "support": [5000] * (n + 3),
        }
    )
    s = summarise(d, ["scenario", "type_group", "era"])
    assert s.height == 1  # the 3-home apartment cell is hidden
    row = s.row(0, named=True)
    assert row["n"] == n
    assert row["median_change"] == pytest.approx(-100.0)
    assert row["p10_change"] < row["median_change"] < row["p90_change"]
    assert row["share_reaching_b2"] == 0.0
    assert row["thin_support"] is False


def test_support_counts_training_homes_in_the_target_state() -> None:
    train = frame(
        {"uvaluewall": 0.2},
        {"uvaluewall": 0.25},
        {"uvaluewall": 1.0},
        {"uvaluewall": 0.2, "dwellingtypedescr": "Detached house"},
    )
    s = support_counts(train, SCENARIOS["wall"])
    got = {(r["type_group"], r["era"]): r["support"] for r in s.to_dicts()}
    assert got == {("Semi-d / end terrace", "1971-1990"): 2, ("Detached", "1971-1990"): 1}


def test_retrofit_pairs_link_consecutive_certificates_of_one_shell_on_one_scale() -> None:
    df = pl.DataFrame(
        {
            "fp_id": [1, 1, 1, 2, 3, 3],
            "assessment_date": [
                date(2015, 1, 1),
                date(2020, 1, 1),
                date(2024, 6, 1),
                date(2020, 1, 1),
                date(2025, 1, 1),
                date(2026, 7, 1),
            ],
            "rating_scale": ["old", "old", "old", "old", "old", "new"],
            "berrating": [300.0, 250.0, 120.0, 200.0, 180.0, 150.0],
        }
    )
    p = retrofit_pairs(df)
    assert p.select("berrating", "berrating_after").rows() == [(300.0, 250.0), (250.0, 120.0)]


def test_retrofit_pairs_skip_shells_with_many_certificates() -> None:
    # more than 3 certificates for one shell usually means an estate of identical homes
    df = pl.DataFrame(
        {
            "fp_id": [7] * 4,
            "assessment_date": [date(2010 + i, 1, 1) for i in range(4)],
            "rating_scale": ["old"] * 4,
            "berrating": [1.0, 2.0, 3.0, 4.0],
        }
    )
    assert retrofit_pairs(df).height == 0


TABLE: dict[str, Any] = {
    "disclaimer": DISCLAIMER,
    "cells": [
        {
            "scenario": "wall",
            "type_group": "Semi-d / end terrace",
            "era": "1971-1990",
            "n": 500,
            "median_change": -40.0,
        },
        {
            "scenario": "wall",
            "type_group": "Detached",
            "era": "1971-1990",
            "n": 500,
            "median_change": -45.0,
        },
    ],
}


def test_lookup_returns_cells_for_the_home() -> None:
    cells = lookup(TABLE, "End of terrace house", 1980)
    assert [c["type_group"] for c in cells] == ["Semi-d / end terrace"]


def test_lookup_unknown_type_is_empty() -> None:
    assert lookup(TABLE, "Castle", 1980) == []
