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
