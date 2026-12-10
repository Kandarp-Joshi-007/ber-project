"""Feature lists per information tier, read from the approved docs/feature_tiers.csv (D-013).

Tiers are cumulative: a homeowner (T1) also knows the public facts (T0), and a surveyor
(T2) knows both.
"""

from __future__ import annotations

import csv
from pathlib import Path

TIERS: tuple[str, ...] = ("T0", "T1", "T2")
TIER_NAMES = {"T0": "public", "T1": "homeowner", "T2": "surveyor"}
TIERS_FILE = Path(__file__).resolve().parents[2] / "docs" / "feature_tiers.csv"


def tier_features(tier: str, path: Path = TIERS_FILE) -> list[str]:
    """Columns usable at `tier`, in CSV order."""
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {TIERS}")
    allowed = set(TIERS[: TIERS.index(tier) + 1])
    with path.open(encoding="utf-8") as fh:
        return [r["column"] for r in csv.DictReader(fh) if r["tier"] in allowed]
