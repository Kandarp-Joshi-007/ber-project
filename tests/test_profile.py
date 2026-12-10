"""Column profile (T1.2)."""

import polars as pl

from ber.profile import profile_columns, render_profile


def test_profile_reports_missing_cardinality_and_range() -> None:
    df = pl.DataFrame({"a": [1.0, None, 3.0, 3.0], "b": ["x", "y", "x", None]})
    prof = profile_columns(df).sort("column")
    a = prof.row(0, named=True)
    assert a["column"] == "a" and a["pct_missing"] == 25.0 and a["n_unique"] == 2
    assert a["min"] == "1" and a["max"] == "3"
    b = prof.row(1, named=True)
    assert b["top_values"].startswith("x (2)")


def test_render_has_one_row_per_column() -> None:
    df = pl.DataFrame({"a": [1], "b": ["x"], "c(sq_m)": [2.0]})
    text = render_profile(profile_columns(df), n_rows=1)
    assert text.count("\n| `") == 3
