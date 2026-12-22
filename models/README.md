# Served models

The API (`api/main.py`) loads these files at start-up. They are small trained models, not
data: no certificate rows are stored here.

| File | What |
|---|---|
| `T0.txt` | LightGBM, public facts (6 features) |
| `T1.txt` | LightGBM, public facts + homeowner details (16 features) |
| `whatif.json` | what-if table (Phase 4): typical change per upgrade by dwelling type and era, from the surveyor model (T2); summary numbers only. Optional: the API runs without it |
| `<tier>_meta.json` | columns, training categories and numeric ranges (inputs outside them are refused), serving calibration bins, Phase 3 test metrics, and `recent_check` |

Trained on certificates up to 31 Dec 2023, early-stopped on 2024 (D-017, D-019); test MAE on
2025-26 certificates of unseen homes: T0 66.3, T1 52.2 kWh/m2/yr (`reports/03_models.md`).
The surveyor tier (T2) is not served: a surveyor has the full DEAP inputs.

Calibration (D-020, D-022): the latest 3 months of new-scale certificates, split into ten bins
by predicted rating. Each bin shifts the estimate by its median residual (new DEAP 4.3
certificates rate the same home lower, by more for worse homes; D-018) and sets its own
interval width. `reports/06_fresh_check.md` tests this on October to December 2026 (T0 MAE 47.9,
T1 40.4), and that is the accuracy the API quotes. `05_serving.md` is the earlier check, which
left out homes above 450 (D-025).

## Rebuild

```bash
uv run python -m ber.pull --revision 33a9fb690a749b9ae4a46ea0eb42cf6d3d06e342
uv run python -m ber.clean
uv run python -m ber.train --tiers T0 T1 --bootstrap 0 --out-dir /tmp/reports  # ~3 min
uv run python -m ber.export          # copies T0/T1 here
uv run python -m ber.serving_check   # writes reports/05_serving.md and recent_check
# SEAI export: "Download All Data" at https://ndber.seai.ie/BERResearchTool/ber/search.aspx
uv run python -m ber.fresh_check --register BERPublicsearch.txt --downloaded 2026-12-22  # writes recent_check; run after serving_check
uv run python -m ber.whatif          # trains T2 if needed (~20 min), writes whatif.json + reports/04_whatif.md
```

Contains data from the Sustainable Energy Authority of Ireland (SEAI), CC BY 4.0, via the
`FionnHughes/irish-building-energy-ratings` mirror (revision in `data/SNAPSHOT.md`).
