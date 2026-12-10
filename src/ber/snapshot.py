"""Read and write data/SNAPSHOT.md, the record that pins the raw data."""

from __future__ import annotations

import re
from dataclasses import dataclass, fields

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_LINE = re.compile(r"^- (\w+): (.+)$")


@dataclass(frozen=True)
class Snapshot:
    source: str
    revision: str
    file: str
    size_bytes: int
    sha256: str
    rows: int
    columns: int
    downloaded_at: str

    def __post_init__(self) -> None:
        if not _HEX64.match(self.sha256):
            raise ValueError(f"sha256 is not a 64-character hex digest: {self.sha256!r}")
        if self.rows <= 0 or self.columns <= 0 or self.size_bytes <= 0:
            raise ValueError("rows, columns and size_bytes must be positive")


_INT_FIELDS = {"size_bytes", "rows", "columns"}


def render_snapshot(s: Snapshot) -> str:
    lines = [
        "# Data snapshot",
        "",
        "Every result in this repository is computed from exactly this file.",
        "Do not edit by hand; regenerate with `uv run python -m ber.pull --revision <revision>`.",
        "",
    ]
    lines += [f"- {f.name}: {getattr(s, f.name)}" for f in fields(Snapshot)]
    return "\n".join(lines) + "\n"


def parse_snapshot(text: str) -> Snapshot:
    found: dict[str, str] = {}
    for line in text.splitlines():
        m = _LINE.match(line.strip())
        if m:
            found[m.group(1)] = m.group(2).strip()
    values: dict[str, str | int] = {}
    for f in fields(Snapshot):
        if f.name not in found:
            raise ValueError(f"SNAPSHOT.md is missing field: {f.name}")
        values[f.name] = int(found[f.name]) if f.name in _INT_FIELDS else found[f.name]
    return Snapshot(**values)  # type: ignore[arg-type]
