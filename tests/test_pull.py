"""Hashing and metadata used to pin the raw parquet (no network needed)."""

from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from ber.pull import describe_parquet, sha256_of  # noqa: E402


def test_sha256_of_known_bytes(tmp_path: Path) -> None:
    p = tmp_path / "x.bin"
    p.write_bytes(b"abc")
    assert sha256_of(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_describe_parquet_reads_shape_without_loading(tmp_path: Path) -> None:
    p = tmp_path / "t.parquet"
    pq.write_table(pa.table({"a": [1, 2, 3], "b": ["x", "y", "z"]}), p)
    rows, cols = describe_parquet(p)
    assert (rows, cols) == (3, 2)


def test_pull_pins_revision_and_writes_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pull() resolves the revision, downloads at that revision and records it."""
    import sys
    import types

    from ber.pull import pull
    from ber.snapshot import parse_snapshot

    calls: dict[str, object] = {}

    class FakeApi:
        def dataset_info(self, repo_id: str) -> types.SimpleNamespace:
            return types.SimpleNamespace(sha="f" * 40)

    def fake_download(**kwargs: object) -> str:
        calls.update(kwargs)
        out = Path(str(kwargs["local_dir"])) / str(kwargs["filename"])
        pq.write_table(pa.table({"a": [1, 2]}), out)
        return str(out)

    fake = types.ModuleType("huggingface_hub")
    fake.HfApi = FakeApi  # type: ignore[attr-defined]
    fake.hf_hub_download = fake_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)

    snap = pull(tmp_path)

    assert calls["revision"] == "f" * 40
    assert calls["repo_type"] == "dataset"
    assert (snap.rows, snap.columns) == (2, 1)
    written = parse_snapshot((tmp_path / "data" / "SNAPSHOT.md").read_text())
    assert written == snap
