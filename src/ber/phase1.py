"""Regenerate every Phase 1 output with one command.

Usage:
    uv run python -m ber.phase1

Needs data/raw/building_energy_ratings.parquet (uv run python -m ber.pull --revision <sha>).
Writes data/processed/ber_clean.parquet and reports/01_*.md.
"""

from __future__ import annotations

import sys

from ber import clean, leakage, profile, scale_audit


def main() -> None:
    for step in (clean, profile, scale_audit, leakage):
        sys.argv = [step.__name__]
        step.main()


if __name__ == "__main__":
    main()
