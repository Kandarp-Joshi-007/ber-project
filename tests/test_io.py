"""Assessment dates arrive as text such as 'Apr  1 2008 12:00AM' (D-007)."""

from datetime import date

import polars as pl

from ber.io import parse_assessment_date


def _parse(values: list[str | None]) -> list[date | None]:
    df = pl.DataFrame({"d": values}, schema={"d": pl.String})
    return df.select(parse_assessment_date(pl.col("d")))["d"].to_list()


def test_parses_double_space_day() -> None:
    assert _parse(["Apr  1 2008 12:00AM"]) == [date(2008, 4, 1)]


def test_parses_two_digit_day_and_pm() -> None:
    assert _parse(["Dec 31 2025 01:30PM"]) == [date(2025, 12, 31)]


def test_unparseable_and_missing_become_null() -> None:
    assert _parse(["not a date", None, ""]) == [None, None, None]


def test_keeps_absurd_but_valid_years_for_the_rules_to_count() -> None:
    assert _parse(["Apr  4 2703 12:00AM"]) == [date(2703, 4, 4)]
