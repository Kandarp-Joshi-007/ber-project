"""Download the raw BER parquet at a pinned revision and write data/SNAPSHOT.md.

Usage:
    python -m ber.pull                      # pin the mirror's current revision
    python -m ber.pull --revision <sha>     # re-download an exact revision

data/raw/ is read-only after download (PROJECT_BRIEF.md section 2.3).
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import UTC, datetime
from pathlib import Path

from ber.snapshot import Snapshot, render_snapshot

REPO_ID = "FionnHughes/irish-building-energy-ratings"
FILENAME = "building_energy_ratings.parquet"
SOURCE_URL = f"https://huggingface.co/datasets/{REPO_ID}"


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def describe_parquet(path: Path) -> tuple[int, int]:
    """Row and column count from parquet metadata, without reading the data."""
    import pyarrow.parquet as pq

    meta = pq.ParquetFile(path).metadata
    return int(meta.num_rows), int(meta.num_columns)


def pull(repo_root: Path, revision: str | None = None) -> Snapshot:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    pinned = revision or api.dataset_info(REPO_ID).sha
    if pinned is None:
        raise RuntimeError("could not resolve a revision for the dataset")
    raw_dir = repo_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    local = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=FILENAME,
            revision=pinned,
            local_dir=raw_dir,
        )
    )
    rows, cols = describe_parquet(local)
    snap = Snapshot(
        source=SOURCE_URL,
        revision=pinned,
        file=FILENAME,
        size_bytes=local.stat().st_size,
        sha256=sha256_of(local),
        rows=rows,
        columns=cols,
        downloaded_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    (repo_root / "data" / "SNAPSHOT.md").write_text(render_snapshot(snap), encoding="utf-8")
    return snap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=None, help="dataset commit sha to pin")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    snap = pull(args.repo_root, args.revision)
    print(render_snapshot(snap))


if __name__ == "__main__":
    main()
