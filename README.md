# How much does a BER survey actually tell you?

This project asks how well an Irish home's Building Energy Rating (BER) can be predicted from information that is cheaper to get than a paid BER survey: first from public facts such as a property listing, then from what a homeowner knows, then from a full survey. It measures what each extra layer of information is worth, tests whether predictions hold up on recent certificates, and puts honest uncertainty ranges on every estimate, including on the new A0 to G scale introduced on 24 May 2026.

## What we found

| What you know about the home | Average error on 2025-26 certificates (kWh/m2/yr) | Within one band on the new A0-G scale |
|---|---|---|
| Typical rating for its type and decade | 70.5 | 76% |
| Public facts (type, year built, size, county) | 66.3 | 78% |
| Public facts plus a short homeowner form | 52.2 | 85% |
| Full survey inputs | 16.4 | 99% |

Public facts barely beat looking up the typical rating for that kind of home. The homeowner form helps, but most of the information in a BER only comes from the survey. For scale, bands B and C are each 75 kWh/m2/yr wide.

The web app corrects its estimates for SEAI's May 2026 method change. On 50,581 certificates from October to December 2026, which played no part in building it, its average error was 48 with public facts and 40 with the homeowner form, and its 90% ranges held 90% of the time. Its correction has since been refitted on those certificates.

- Full write-up: [`reports/FINAL.md`](reports/FINAL.md)
- 300-word version: [`reports/SUMMARY.md`](reports/SUMMARY.md)
- Scope and decisions: [`PROJECT_BRIEF.md`](PROJECT_BRIEF.md), [`docs/DECISIONS.md`](docs/DECISIONS.md)

## Quick start

Try the estimator (needs Docker):

```bash
docker compose up --build
# open http://localhost:8000 for the form, http://localhost:8000/docs for the API
```

Or without Docker:

```bash
uv sync
uv run uvicorn api.main:app --port 8000
uv run pytest
```

Example request:

```bash
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"tier":"T0","county":"Co. Cork","dwelling_type":"Semi-detached house","year_built":1975,"floor_area_m2":110,"storeys":2}'
```

The answer gives the estimated rating in kWh/m2/yr, 80% and 90% ranges, the probability of each band on the new A0-G scale, notes on what the estimate cannot tell, and how accurate the model was on recent certificates. `GET /options` lists accepted values; `GET /health` reports the loaded models. It is an estimate, not a BER certificate.

What could upgrades do? `GET /whatif?dwelling_type=Semi-detached%20house&year_built=1975` returns the typical change the surveyor-level model estimates for wall insulation, attic insulation, new windows, a heat pump and all four together, for homes of that type and era (`reports/04_whatif.md`). These are associational estimates, not causal effects or a quote.

## Data and attribution

Data: SEAI National BER Research Tool, via the `FionnHughes/irish-building-energy-ratings` mirror, licensed CC BY 4.0. Contains data from the Sustainable Energy Authority of Ireland (SEAI). Data files are not stored in this repository; `data/SNAPSHOT.md` records the exact revision and file hash used.
