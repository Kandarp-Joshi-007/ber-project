"""Serving logic: one home in, rating, intervals and new-scale band probabilities out."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from ber.scales import NEW_BANDS, new_band, new_band_of
from ber.serving import InputError, ModelBundle

HOME_T0: dict[str, Any] = {
    "countyname": "Co. Cork",
    "dwellingtypedescr": "Semi-detached house",
    "year_of_construction": 1975,
    "typeofrating": "Existing",
    "groundfloorarea(sq_m)": 110.0,
    "nostoreys": 2,
}
HOME_T1: dict[str, Any] = {
    **HOME_T0,
    "mainspaceheatingfuel": "Electricity",
    "mainwaterheatingfuel": "Electricity",
    "noofchimneys": 0.0,
    "noofopenflues": 0.0,
    "ventilationmethod": "Natural vent.",
    "structuretype": "Masonry",
    "undergroundheating": "NO",
    "solarhotwaterheating": "NO",
    "firstsolarpvnopanels": None,
    "issolarpvbatterypresent": 0,
}
BANDS = [b for b, _ in NEW_BANDS]


@pytest.fixture(scope="module")
def bundle(bundle_dir: Path) -> ModelBundle:
    return ModelBundle.load(bundle_dir)


@pytest.mark.parametrize("fossil_free", [True, False])
def test_new_band_of_matches_polars_rule(fossil_free: bool) -> None:
    grid = [-50.0, 0.0, 41.9, 42.0, 42.1, 75.0, 75.1, 150.0, 225.0, 275.0, 325.0, 375.0, 900.0]
    df = pl.DataFrame({"v": grid, "ff": [fossil_free] * len(grid)})
    expected = df.select(new_band("v", "ff"))["new_band"].to_list()
    assert [new_band_of(v, fossil_free) for v in grid] == expected


def test_loads_only_the_tiers_present(bundle: ModelBundle) -> None:
    assert bundle.tiers == ("T0", "T1")


def test_load_fails_loudly_without_models(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ModelBundle.load(tmp_path)


def test_prediction_shape(bundle: ModelBundle) -> None:
    p = bundle.predict("T0", HOME_T0)
    assert np.isfinite(p.rating)
    assert set(p.band_probabilities) == set(BANDS)
    assert sum(p.band_probabilities.values()) == pytest.approx(1.0, abs=1e-9)
    assert all(0.0 <= v <= 1.0 for v in p.band_probabilities.values())
    assert p.band == max(p.band_probabilities, key=p.band_probabilities.__getitem__)
    assert p.band_of_estimate == new_band_of(p.rating, False)


def test_ranges_contain_the_estimate_and_nest(bundle: ModelBundle) -> None:
    for tier, home in (("T0", HOME_T0), ("T1", HOME_T1)):
        p = bundle.predict(tier, home)
        assert [i.level for i in p.intervals] == [0.8, 0.9]
        i80, i90 = p.intervals
        assert i90.low <= i80.low <= p.rating <= i80.high <= i90.high


def test_t0_never_claims_a0(bundle: ModelBundle) -> None:
    p = bundle.predict("T0", {**HOME_T0, "year_of_construction": 2025})
    assert p.fossil_free is None
    assert p.band_probabilities["A0"] == 0.0


def test_t1_a0_needs_fossil_free_fuels(bundle: ModelBundle) -> None:
    new_home = {**HOME_T1, "year_of_construction": 2025, "typeofrating": "Final"}
    electric = bundle.predict("T1", new_home)
    assert electric.fossil_free is True
    assert electric.band_probabilities["A0"] > 0.0
    gas = bundle.predict(
        "T1", {**new_home, "mainspaceheatingfuel": "Mains Gas", "mainwaterheatingfuel": "Mains Gas"}
    )
    assert gas.fossil_free is False
    assert gas.band_probabilities["A0"] == 0.0


def test_probabilities_follow_the_estimate(bundle: ModelBundle) -> None:
    old = bundle.predict("T0", {**HOME_T0, "year_of_construction": 1905})
    new = bundle.predict("T0", {**HOME_T0, "year_of_construction": 2024})
    assert old.rating > new.rating
    good = ("A0", "A", "B")
    assert sum(new.band_probabilities[b] for b in good) > sum(
        old.band_probabilities[b] for b in good
    )


def test_unknown_category_is_rejected(bundle: ModelBundle) -> None:
    with pytest.raises(InputError, match="countyname"):
        bundle.predict("T0", {**HOME_T0, "countyname": "Atlantis"})


def test_out_of_range_number_is_rejected(bundle: ModelBundle) -> None:
    with pytest.raises(InputError, match="groundfloorarea"):
        bundle.predict("T0", {**HOME_T0, "groundfloorarea(sq_m)": 5000.0})


def test_missing_column_is_rejected(bundle: ModelBundle) -> None:
    home = dict(HOME_T0)
    del home["nostoreys"]
    with pytest.raises(InputError, match="nostoreys"):
        bundle.predict("T0", home)


def test_unknown_tier_is_rejected(bundle: ModelBundle) -> None:
    with pytest.raises(InputError, match="T2"):
        bundle.predict("T2", HOME_T0)


def test_null_numeric_is_allowed_where_training_had_nulls(bundle: ModelBundle) -> None:
    p = bundle.predict("T1", {**HOME_T1, "firstsolarpvnopanels": None})
    assert np.isfinite(p.rating)


def test_coverage_note_for_dwelling_type(bundle: ModelBundle) -> None:
    info = bundle.info("T0", "Top-floor apartment")
    assert info.coverage_90_for_type == pytest.approx(0.86)
    assert bundle.info("T0", "Maisonette").coverage_90_for_type is None
    assert bundle.info("T0").recent_mae == 40.0


def test_options_list_categories_and_ranges(bundle: ModelBundle) -> None:
    opts = bundle.options("T1")
    assert "Co. Cork" in opts.categories["countyname"]
    assert "mainspaceheatingfuel" in opts.categories
    lo, hi = opts.numeric_ranges["groundfloorarea(sq_m)"]
    assert lo < 110.0 < hi


def test_estimate_is_shifted_by_its_bins_median_residual(tmp_path: Path) -> None:
    import json
    import shutil

    from serving_fixtures import write_bundle

    src = write_bundle(tmp_path / "a", tiers=("T0",))
    shifted = tmp_path / "b"
    shutil.copytree(src, shifted)
    meta_path = shifted / "T0_meta.json"
    meta = json.loads(meta_path.read_text())
    for b in meta["interval_new_scale"]["bins"]:
        b["shift"] -= 30.0
        b["residual_quantiles"] = [q - 30.0 for q in b["residual_quantiles"]]
    meta_path.write_text(json.dumps(meta))
    base = ModelBundle.load(src).predict("T0", HOME_T0)
    moved = ModelBundle.load(shifted).predict("T0", HOME_T0)
    assert moved.rating == pytest.approx(base.rating - 30.0)
    # The range has its own ends (D-027), so the shift does not move it.
    assert moved.intervals == base.intervals
