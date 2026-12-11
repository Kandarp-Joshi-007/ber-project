"""Copy the trained serving models into models/ for the API and Docker image (D-021).

Usage:
    uv run python -m ber.train --tiers T0 T1   # writes data/processed/models/
    uv run python -m ber.export                # copies T0 and T1 to models/

Only T0 and T1 are served: the API takes public or homeowner facts (PROJECT_BRIEF.md
T5.1). A surveyor (T2) has the full DEAP inputs and can compute the rating itself.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from ber.serving import ModelBundle

SERVED = ("T0", "T1")
REQUIRED_META = ("columns", "categories", "numeric_ranges", "interval_new_scale", "test")


def export(src: Path, dst: Path, tiers: tuple[str, ...] = SERVED) -> list[Path]:
    dst.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for tier in tiers:
        meta = json.loads((src / f"{tier}_meta.json").read_text(encoding="utf-8"))
        missing = [k for k in REQUIRED_META if k not in meta]
        if missing or "bins" not in meta["interval_new_scale"]:
            raise ValueError(f"{tier}: meta lacks {missing or ['bins']}; retrain")
        for name in (f"{tier}.txt", f"{tier}_meta.json"):
            shutil.copyfile(src / name, dst / name)
            written.append(dst / name)
    ModelBundle.load(dst)  # the copy must load
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=Path("data/processed/models"))
    parser.add_argument("--dst", type=Path, default=Path("models"))
    args = parser.parse_args()
    for p in export(args.src, args.dst):
        print(p)


if __name__ == "__main__":
    main()
