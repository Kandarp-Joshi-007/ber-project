"""BER band tables and scale detection for raw labels.

Thresholds are upper bounds in kWh/m2/yr. Sources: PROJECT_BRIEF.md 1.2 (old scale) and
docs/DECISIONS.md D-002 (new scale, CSO). Phase 1 checked both against the labels in the
data (reports/01_scale_audit.md). Phase 2 adds old_band() and new_band().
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
