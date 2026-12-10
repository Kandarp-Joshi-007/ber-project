"""Rating-scale audit (T1.3)."""

from datetime import date

import polars as pl

from ber.scale_audit import label_ranges, threshold_violations


def _df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "energyrating": ["B2", "B2", "B", "C1", "G"],
            "berrating": [101.0, 124.0, 140.0, 140.0, 900.0],
            "assessment_date": [date(2020, 1, 1)] * 4 + [date(2026, 6, 1)],
        }
    )


def test_label_ranges() -> None:
    r = label_ranges(_df()).filter(pl.col("energyrating") == "B2").row(0, named=True)
    assert r["n"] == 2 and r["min"] == 101.0 and r["max"] == 124.0


def test_threshold_violations_counts_rows_outside_their_label_band() -> None:
    v = threshold_violations(_df())
    # C1 is 150 < x <= 175 on the old scale; 140 is a violation. Others are inside.
    assert v.filter(pl.col("energyrating") == "C1")["violations"][0] == 1
    assert v["violations"].sum() == 1


def test_a_at_or_below_42_is_not_a_violation() -> None:
    # A0 also needs the ZEB criteria, so homes <= 42 that fail them are labelled A.
    df = pl.DataFrame(
        {"energyrating": ["A", "A"], "berrating": [10.0, 80.0], "assessment_date": [None, None]}
    )
    assert threshold_violations(df)["violations"].to_list() == [1]


def test_render_has_all_sections() -> None:
    from ber.scale_audit import render_scale_audit

    df = _df().with_columns(rating_scale=pl.lit("old"))
    text = render_scale_audit(df)
    for heading in ("berrating range per label", "outside their label", "by assessment year"):
        assert heading in text


def test_yearly_table_column_order_is_fixed() -> None:
    # polars pivot orders columns by first appearance; the report must not depend on it.
    from ber.scale_audit import render_scale_audit

    df = _df().with_columns(rating_scale=pl.Series(["new", "old", "unknown", "old", "new"]))
    text = render_scale_audit(df)
    assert "| year | unknown | old | new |" in text
