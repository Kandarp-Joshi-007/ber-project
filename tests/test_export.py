"""Export copies served tiers, refuses incomplete metadata, and the shipped bundle works."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from ber.export import export
from ber.serving import ModelBundle

SHIPPED = Path(__file__).resolve().parents[1] / "models"


def test_export_copies_and_loads(bundle_dir: Path, tmp_path: Path) -> None:
    written = export(bundle_dir, tmp_path / "out")
    assert sorted(p.name for p in written) == ["T0.txt", "T0_meta.json", "T1.txt", "T1_meta.json"]
    assert ModelBundle.load(tmp_path / "out").tiers == ("T0", "T1")


def test_export_refuses_old_metadata(bundle_dir: Path, tmp_path: Path) -> None:
    src = tmp_path / "src"
    shutil.copytree(bundle_dir, src)
    meta = json.loads((src / "T0_meta.json").read_text())
    del meta["interval_new_scale"]["bins"]
    (src / "T0_meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="bins"):
        export(src, tmp_path / "out", tiers=("T0",))


def test_shipped_bundle_gives_plausible_answers() -> None:
    if not (SHIPPED / "T0_meta.json").exists():
        pytest.skip("no shipped models")
    b = ModelBundle.load(SHIPPED)
    assert b.tiers == ("T0", "T1")
    home = {
        "countyname": "Co. Dublin",
        "dwellingtypedescr": "Semi-detached house",
        "year_of_construction": 1975,
        "typeofrating": "Existing",
        "groundfloorarea(sq_m)": 110.0,
        "nostoreys": 2,
    }
    old = b.predict("T0", home)
    new = b.predict("T0", {**home, "year_of_construction": 2024, "typeofrating": "Final"})
    assert 100 < old.rating < 400
    assert new.rating < old.rating
    assert new.band in {"A", "B"}
