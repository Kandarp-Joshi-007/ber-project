# How much does a BER survey actually tell you?

This project asks how well an Irish home's Building Energy Rating (BER) can be predicted from information that is cheaper to get than a paid BER survey: first from public facts such as a property listing, then from what a homeowner knows, then from a full survey. It measures what each extra layer of information is worth, tests whether predictions hold up on recent certificates, and puts honest uncertainty ranges on every estimate, including on the new A0 to G scale introduced on 24 May 2026.

Status: Phase 0 (setup). See `PROJECT_BRIEF.md` for scope and `docs/DECISIONS.md` for decisions.

## Quick start

```bash
uv sync
uv run pytest
```

## Data and attribution

Data: SEAI National BER Research Tool, via the `FionnHughes/irish-building-energy-ratings` mirror, licensed CC BY 4.0. Contains data from the Sustainable Energy Authority of Ireland (SEAI). Data files are not stored in this repository; `data/SNAPSHOT.md` records the exact revision and file hash used.
