"""The fresh-data check scores frozen models on certificates issued after the pin."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from serving_fixtures import synthetic_frame, write_bundle

from ber.fresh_check import (
    apply_calibration,
    evaluate,
    read_register,
    record,
    render,
    select_fresh,
    summarise,
)

START = date(2026, 10, 1)


def _home(**kw: object) -> dict[str, object]:
    row: dict[str, object] = {
        "countyname": "Co. Cork",
        "dwellingtypedescr": "Detached house",
        "year_of_construction": 1980,
        "typeofrating": "Existing",
        "berrating": 200.0,
        "groundfloorarea(sq_m)": 100.0,
        "nostoreys": 2,
        "wallarea": 90.0,
        "windowarea": 20.0,
        "roofarea": 60.0,
        "assessment_date": date(2026, 10, 5),
    }
    return row | kw


def _select(*rows: dict[str, object]) -> pl.DataFrame:
    return select_fresh(pl.DataFrame(list(rows)), START, date(2026, 12, 22))


def test_only_final_ratings_after_the_pin_are_kept() -> None:
    out = _select(
        _home(),
        _home(wallarea=1.0, assessment_date=date(2026, 9, 30)),
        _home(wallarea=2.0, assessment_date=date(2027, 5, 1)),
        _home(wallarea=3.0, typeofrating="Provisional"),
        _home(wallarea=4.0, berrating=5000.0),
        _home(wallarea=5.0, **{"groundfloorarea(sq_m)": 2.0}),
        _home(wallarea=6.0, year_of_construction=2099),
    )
    assert out["wallarea"].to_list() == [90.0]


def test_homes_certified_before_the_pin_are_left_out() -> None:
    out = _select(_home(), _home(assessment_date=date(2015, 1, 1)), _home(wallarea=50.0))
    assert out["wallarea"].to_list() == [50.0]


def test_homes_only_in_the_pinned_file_count_as_seen() -> None:
    new = pl.DataFrame([_home(), _home(wallarea=50.0)])
    out = select_fresh(new, START, date(2026, 12, 22), pl.DataFrame([_home()]))
    assert out["wallarea"].to_list() == [50.0]


def test_evaluate_scores_a_bundle_and_refuses_unknown_labels(tmp_path: Path) -> None:
    models = write_bundle(tmp_path / "m")
    df = synthetic_frame().with_columns(assessment_date=pl.lit(date(2026, 10, 5)))
    r = evaluate(df, models, "T1")
    assert r["all"]["n"] == df.height
    assert r["all"]["coverage"] == pytest.approx(0.9, abs=0.05)
    padded = df.with_columns(pl.col("mainspaceheatingfuel") + "  ")
    with pytest.raises(ValueError, match="mainspaceheatingfuel"):
        evaluate(padded, models, "T1")


def test_record_changes_only_the_quoted_accuracy(tmp_path: Path) -> None:
    models = write_bundle(tmp_path / "m", ("T0",))
    path = models / "T0_meta.json"
    meta = json.loads(path.read_text())
    meta["interval_new_scale"]["window"] = {
        "first_month": "2026-07-01",
        "last_month": "2026-09-01",
    }
    path.write_text(json.dumps(meta))
    df = synthetic_frame().with_columns(assessment_date=pl.lit(date(2026, 10, 5)))
    record(models, {"T0": evaluate(df, models, "T0")})
    after = json.loads(path.read_text())
    assert after.pop("recent_check")["evaluated_on"] == "2026-10 to 2026-10"
    meta.pop("recent_check")
    assert after == meta


def test_worst_homes_are_kept() -> None:
    # G above 450 has an ambiguous label, and the serving check dropped it.
    assert _select(_home(berrating=700.0)).height == 1


def test_apply_calibration_uses_each_bins_shift_and_width() -> None:
    bins = [
        {"upper": 100.0, "shift": -5.0, "q": {"0.9": 10.0}},
        {"upper": math.inf, "shift": -50.0, "q": {"0.9": 80.0}},
    ]
    est, lo, hi, which = apply_calibration(np.array([100.0, 101.0]), bins, "0.9")
    assert est.tolist() == [95.0, 51.0]
    assert lo.tolist() == [85.0, -29.0]
    assert hi.tolist() == [105.0, 131.0]
    assert which.tolist() == [0, 1]


def test_summarise_reports_error_and_coverage() -> None:
    y = np.array([100.0, 100.0, 100.0, 500.0])
    s = summarise(y, np.full(4, 120.0), np.full(4, 110.0), np.full(4, 100.0), np.full(4, 120.0))
    assert s["n"] == 4
    assert s["mae_raw"] == pytest.approx((20 * 3 + 380) / 4)
    assert s["mae_served"] == pytest.approx((10 * 3 + 390) / 4)
    assert s["coverage"] == 0.75
    assert s["width"] == 20.0


def test_read_register_normalises_names_and_dates(tmp_path: Path) -> None:
    f = tmp_path / "r.txt"
    f.write_text(
        "CountyName\tGroundFloorArea(sq m)\tBerRating\tDateOfAssessment\n"
        "Co. Cork   \t100.5\t200\tOct  5 2026 12:00AM\n",
        encoding="utf-8",
    )
    schema = {"countyname": pl.String(), "groundfloorarea(sq_m)": pl.Float64()}
    df = read_register(f, {**schema, "berrating": pl.Float64()})
    assert df["assessment_date"].to_list() == [date(2026, 10, 5)]
    assert df["countyname"].to_list() == ["Co. Cork"]  # SEAI pads text with spaces
    assert df["groundfloorarea(sq_m)"].to_list() == [100.5]
    with pytest.raises(ValueError, match="nostoreys"):
        read_register(f, {"nostoreys": pl.Float64()})


def test_render_shows_both_populations() -> None:
    row = {"n": 10, "mae_raw": 60.0, "mae_served": 45.0, "coverage": 0.9, "width": 180.0}
    res = {
        "T0": {
            "all": row | {"mae_ci": (44.0, 46.0), "coverage_ci": (0.89, 0.91)},
            "up_to_450": row,
            "months": {"2026-10": row},
            "bins": [row],
            "types": {"House": row},
            "counties": {"Co. Cork": row},
        }
    }
    text = render(res, {"sha256": "ab", "downloaded": "2026-12-22", "first": "a", "last": "b"})
    assert "44.0-46.0" in text
    assert "Up to 450" in text
