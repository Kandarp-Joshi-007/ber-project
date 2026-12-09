"""Data and credentials must never be tracked by git (brief 2.3 and 8.4)."""

import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FORBIDDEN_NAMES = {"kaggle.json", ".env"}
ALLOWED_UNDER_DATA = {".gitkeep", "SNAPSHOT.md"}


def tracked_files() -> list[str]:
    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [line for line in out.stdout.splitlines() if line]


def test_no_data_files_tracked() -> None:
    bad = [
        f
        for f in tracked_files()
        if f.startswith("data/") and Path(f).name not in ALLOWED_UNDER_DATA
    ]
    assert bad == []


def test_no_credentials_tracked() -> None:
    bad = [f for f in tracked_files() if Path(f).name in FORBIDDEN_NAMES]
    assert bad == []


def test_gitignore_blocks_data_and_credentials() -> None:
    probes = ["data/raw/x.parquet", "data/processed/x.parquet", "kaggle.json", ".env"]
    out = subprocess.run(
        ["git", "check-ignore", "--no-index", *probes],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert sorted(out.stdout.split()) == sorted(probes)
