"""data/SNAPSHOT.md pins the raw data; its fields must parse and be complete."""

from pathlib import Path

import pytest

from ber.snapshot import Snapshot, parse_snapshot, render_snapshot

REPO = Path(__file__).resolve().parents[1]

SAMPLE = Snapshot(
    source="https://huggingface.co/datasets/FionnHughes/irish-building-energy-ratings",
    revision="0123456789abcdef0123456789abcdef01234567",
    file="building_energy_ratings.parquet",
    size_bytes=251_658_240,
    sha256="a" * 64,
    rows=1_450_161,
    columns=254,
    downloaded_at="2026-12-09T21:30:00Z",
)


def test_round_trip() -> None:
    assert parse_snapshot(render_snapshot(SAMPLE)) == SAMPLE


def test_missing_field_is_an_error() -> None:
    text = render_snapshot(SAMPLE).replace("- sha256:", "- shaXXX:")
    with pytest.raises(ValueError, match="sha256"):
        parse_snapshot(text)


def test_bad_hash_is_an_error() -> None:
    text = render_snapshot(SAMPLE).replace("a" * 64, "not-a-hash")
    with pytest.raises(ValueError, match="sha256"):
        parse_snapshot(text)


def test_real_snapshot_if_present() -> None:
    path = REPO / "data" / "SNAPSHOT.md"
    if not path.exists():
        pytest.skip("no data snapshot yet (expected in CI)")
    snap = parse_snapshot(path.read_text(encoding="utf-8"))
    assert snap.rows > 0 and snap.columns > 0
