"""Which scale a raw energyrating label belongs to (brief trap 2)."""

import polars as pl
import pytest

from ber.scales import NEW_BANDS, OLD_BANDS, label_scale


def _scale(label: str, ber: float) -> str:
    df = pl.DataFrame({"energyrating": [label], "berrating": [ber]})
    return str(df.select(label_scale())["rating_scale"][0])


@pytest.mark.parametrize("label", ["A1", "A2", "A3", "B1", "B2", "B3", "C1", "D2", "E1", "E2"])
def test_numbered_labels_are_old_scale(label: str) -> None:
    assert _scale(label, 100.0) == "old"


@pytest.mark.parametrize("label", ["A0", "A", "B", "C", "D", "E"])
def test_unnumbered_labels_below_f_are_new_scale(label: str) -> None:
    assert _scale(label, 100.0) == "new"


def test_f_is_new_at_or_below_375_and_old_from_380() -> None:
    assert _scale("F", 360.0) == "new"
    assert _scale("F", 400.0) == "old"


def test_g_up_to_450_must_be_new_scale() -> None:
    assert _scale("G", 400.0) == "new"


def test_g_above_450_is_ambiguous() -> None:
    assert _scale("G", 600.0) == "unknown"


def test_band_tables_are_increasing_and_end_open() -> None:
    for bands in (OLD_BANDS, NEW_BANDS):
        uppers = [u for _, u in bands[:-1]]
        assert uppers == sorted(uppers)
        assert bands[-1][1] == float("inf")


def test_published_thresholds() -> None:
    assert dict(OLD_BANDS)["B2"] == 125 and dict(OLD_BANDS)["F"] == 450
    assert dict(NEW_BANDS)["A0"] == 42 and dict(NEW_BANDS)["B"] == 150


# --- Phase 2: band functions -------------------------------------------------

from ber.scales import fossil_free, new_band, old_band  # noqa: E402


@pytest.mark.parametrize(
    ("x", "band"),
    [
        (-30.0, "A1"),
        (25.0, "A1"),
        (25.01, "A2"),
        (125.0, "B2"),
        (125.01, "B3"),
        (450.0, "F"),
        (450.01, "G"),
        (2000.0, "G"),
    ],
)
def test_old_band_edges(x: float, band: str) -> None:
    df = pl.DataFrame({"berrating": [x]})
    assert df.select(old_band())["old_band"][0] == band


@pytest.mark.parametrize(
    ("x", "ff", "band"),
    [
        (10.0, True, "A0"),
        (42.0, True, "A0"),
        (10.0, False, "A"),
        (42.01, True, "A"),
        (75.0, False, "A"),
        (150.0, False, "B"),
        (150.01, False, "C"),
        (375.0, False, "F"),
        (375.01, False, "G"),
    ],
)
def test_new_band_edges(x: float, ff: bool, band: str) -> None:
    df = pl.DataFrame({"berrating": [x], "ff": [ff]})
    assert df.select(new_band(fossil_free_col="ff"))["new_band"][0] == band


def test_new_band_treats_unknown_fossil_status_as_not_a0() -> None:
    df = pl.DataFrame(
        {"berrating": [10.0], "ff": [None]}, schema={"berrating": pl.Float64, "ff": pl.Boolean}
    )
    assert df.select(new_band(fossil_free_col="ff"))["new_band"][0] == "A"


def _ff(**cols: object) -> list[bool | None]:
    base: dict[str, object] = {
        "mainspaceheatingfuel": "Electricity",
        "mainwaterheatingfuel": "Electricity",
        "hssupplheatfraction": 0.0,
        "supplshfuel": 1.0,
        "issystemapplicable": None,
        "overrideisfossilfuelusedonsite": None,
    }
    base.update(cols)
    df = pl.DataFrame(
        [base],
        schema_overrides={
            "issystemapplicable": pl.Float64,
            "overrideisfossilfuelusedonsite": pl.Float64,
        },
    )
    return df.select(fossil_free())["fossil_free"].to_list()


def test_fossil_free_electric_home() -> None:
    assert _ff() == [True]


def test_fossil_main_fuel_is_not_fossil_free() -> None:
    assert _ff(mainspaceheatingfuel="Mains Gas") == [False]
    assert _ff(mainwaterheatingfuel="Heating Oil") == [False]


def test_fossil_secondary_heater_is_not_fossil_free() -> None:
    assert _ff(hssupplheatfraction=0.1, supplshfuel=15.0) == [False]
    assert _ff(hssupplheatfraction=0.1, supplshfuel=28.0) == [True]


def test_missing_main_fuel_does_not_disqualify() -> None:
    # Mostly group heating schemes: 184 of 226 such rows at or below 42 are A0.
    assert _ff(mainspaceheatingfuel=None, mainwaterheatingfuel=None) == [True]


def test_new_scale_flags_disqualify_when_present() -> None:
    assert _ff(issystemapplicable=0.0) == [False]
    assert _ff(overrideisfossilfuelusedonsite=1.0) == [False]
    assert _ff(issystemapplicable=1.0, overrideisfossilfuelusedonsite=0.0) == [True]


def test_fossil_free_can_ignore_new_scale_flags() -> None:
    df = pl.DataFrame(
        {
            "mainspaceheatingfuel": ["Electricity"],
            "mainwaterheatingfuel": ["Electricity"],
            "hssupplheatfraction": [0.0],
            "supplshfuel": [1.0],
            "issystemapplicable": [0.0],
            "overrideisfossilfuelusedonsite": [0.0],
        }
    )
    assert df.select(fossil_free(use_new_scale_flags=False))["fossil_free"][0] is True
    assert df.select(fossil_free())["fossil_free"][0] is False
