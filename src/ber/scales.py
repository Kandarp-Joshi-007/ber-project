"""BER band tables and scale detection for raw labels.

Thresholds are upper bounds in kWh/m2/yr. Sources: PROJECT_BRIEF.md 1.2 (old scale) and
docs/DECISIONS.md D-002 (new scale, CSO). Phase 1 checked both against the labels in the
data (reports/01_scale_audit.md and reports/02_scales.md).
"""

from __future__ import annotations

import polars as pl

INF = float("inf")

OLD_BANDS: list[tuple[str, float]] = [
    ("A1", 25),
    ("A2", 50),
    ("A3", 75),
    ("B1", 100),
    ("B2", 125),
    ("B3", 150),
    ("C1", 175),
    ("C2", 200),
    ("C3", 225),
    ("D1", 260),
    ("D2", 300),
    ("E1", 340),
    ("E2", 380),
    ("F", 450),
    ("G", INF),
]

# A0 also needs the EU Zero Emission Building criteria (D-002).
NEW_BANDS: list[tuple[str, float]] = [
    ("A0", 42),
    ("A", 75),
    ("B", 150),
    ("C", 225),
    ("D", 275),
    ("E", 325),
    ("F", 375),
    ("G", INF),
]

OLD_ONLY = [b for b, _ in OLD_BANDS if b not in {"F", "G"}]
NEW_ONLY = [b for b, _ in NEW_BANDS if b not in {"F", "G"}]


def band_limits(bands: list[tuple[str, float]]) -> dict[str, tuple[float, float]]:
    """Map each band to its (lower, upper] range."""
    out: dict[str, tuple[float, float]] = {}
    lower = -INF
    for name, upper in bands:
        out[name] = (lower, upper)
        lower = upper
    return out


def label_scale(label: str = "energyrating", value: str = "berrating") -> pl.Expr:
    """'old', 'new' or 'unknown' for each raw label.

    F and G exist on both scales. F at or below 375 can only be new-scale F (old F starts
    above 380); G at or below 450 can only be new-scale G (old G starts above 450). G above
    450 fits both and is left 'unknown'.
    """
    lab = pl.col(label)
    ber = pl.col(value)
    return (
        pl.when(lab.is_in(OLD_ONLY))
        .then(pl.lit("old"))
        .when(lab.is_in(NEW_ONLY))
        .then(pl.lit("new"))
        .when((lab == "F") & (ber <= 375.01))
        .then(pl.lit("new"))
        .when((lab == "F") & (ber > 379.99))
        .then(pl.lit("old"))
        .when((lab == "G") & (ber <= 450.01))
        .then(pl.lit("new"))
        .otherwise(pl.lit("unknown"))
        .alias("rating_scale")
    )


# --- Phase 2: band functions (PROJECT_BRIEF.md T2) ------------------------------------

# Main fuels that burn fossil fuel on site. Everything else in the snapshot (electricity,
# wood, biofuels) is treated as non-fossil.
FOSSIL_FUELS = (
    "Mains Gas",
    "Heating Oil",
    "Bulk LPG (propane or butane)",
    "Bottled LPG",
    "Solid Multi-Fuel",
    "Manufactured Smokeless Fuel",
    "House Coal",
    "Anthracite",
    "Sod Peat",
    "Peat Briquettes",
)

# `supplshfuel` is a numeric fuel code with no published key. ASSUMPTION (D-015): these
# codes are non-fossil, inferred from the snapshot. They are the only secondary-heater
# codes that appear on A0 certificates (28 is also the most common A0-compatible code,
# likely electric heaters). Every other code is treated as fossil.
NON_FOSSIL_SECONDARY_CODES = (28.0, 11.0, 12.0, 28030.0)


def _band_expr(bands: list[tuple[str, float]], value: pl.Expr) -> pl.Expr:
    expr: pl.Expr = pl.lit(bands[-1][0])
    for name, upper in reversed(bands[:-1]):
        expr = pl.when(value <= upper).then(pl.lit(name)).otherwise(expr)
    return expr


def old_band(value: str = "berrating") -> pl.Expr:
    """Old 15-band label from a numeric rating; bands are (lower, upper]."""
    v = pl.col(value)
    return (
        pl.when(v.is_null())
        .then(pl.lit(None))
        .otherwise(_band_expr(OLD_BANDS, v))
        .alias("old_band")
    )


def new_band(value: str = "berrating", fossil_free_col: str = "fossil_free") -> pl.Expr:
    """New 8-band label. A0 needs <= 42 and fossil-free; unknown fossil status is not A0."""
    v = pl.col(value)
    a0 = (v <= NEW_BANDS[0][1]) & pl.col(fossil_free_col).fill_null(False)
    return (
        pl.when(v.is_null())
        .then(pl.lit(None))
        .when(a0)
        .then(pl.lit("A0"))
        .otherwise(_band_expr(NEW_BANDS[1:], v))
        .alias("new_band")
    )


def fossil_free(use_new_scale_flags: bool = True, main_fuels_only: bool = False) -> pl.Expr:
    """Best available proxy for the A0 Zero Emission Building test (D-015).

    No fossil main space or water heating fuel (missing counts as no: mostly group
    heating), no fossil secondary space heater, and, where the new-scale fields exist,
    `issystemapplicable` is not 0 and `overrideisfossilfuelusedonsite` is not 1.
    """
    main_ok = ~pl.col("mainspaceheatingfuel").is_in(FOSSIL_FUELS).fill_null(False) & ~pl.col(
        "mainwaterheatingfuel"
    ).is_in(FOSSIL_FUELS).fill_null(False)
    if main_fuels_only:
        return main_ok.alias("fossil_free")
    secondary_ok = (pl.col("hssupplheatfraction").fill_null(0.0) == 0.0) | pl.col(
        "supplshfuel"
    ).is_in(NON_FOSSIL_SECONDARY_CODES).fill_null(False)
    if not use_new_scale_flags:
        return (main_ok & secondary_ok).alias("fossil_free")
    flags_ok = (pl.col("issystemapplicable").fill_null(1.0) != 0.0) & (
        pl.col("overrideisfossilfuelusedonsite").fill_null(0.0) != 1.0
    )
    return (main_ok & secondary_ok & flags_ok).alias("fossil_free")


def new_band_of(value: float, fossil_free: bool) -> str:
    """Plain-Python twin of `new_band` for one rating (used by the API)."""
    if value <= NEW_BANDS[0][1] and fossil_free:
        return "A0"
    for name, upper in NEW_BANDS[1:]:
        if value <= upper:
            return name
    return NEW_BANDS[-1][0]


def is_fossil_free_main(space_fuel: str | None, water_fuel: str | None) -> bool:
    """Plain-Python twin of `fossil_free(main_fuels_only=True)`; missing counts as no fossil."""
    return space_fuel not in FOSSIL_FUELS and water_fuel not in FOSSIL_FUELS
