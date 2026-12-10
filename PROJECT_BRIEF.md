# PROJECT BRIEF: How much does a BER survey actually tell you?

> Read this whole file before writing code. It is the single source of truth for scope, facts, constraints and "done".
> If something here conflicts with what you find in the data, **the data wins**. Record the conflict in `docs/DECISIONS.md` and flag it to the human.

---

## 0. TL;DR for agents

- **Domain:** Irish home energy ratings (BER), from SEAI's national register. About 1.45M certificates, ~250 columns.
- **Open question:** How accurately can a home's energy rating be predicted from information cheaper than a paid BER survey, and what is each extra layer of information worth?
- **Why it matters:** Ireland's retrofit programme needs cheap screening of homes. Under the new BER scale (from 24 May 2026), the grant target moved from **B2 to B**.
- **Deliverables:** reproducible pipeline, research write-up, FastAPI service in Docker, and a small demo UI.
- **Owner:** Kandarp Joshi (human). Agents propose, the human decides. Ask before changing scope.

---

## 1. Background (verified 9 Dec 2026, re-verify if in doubt)

### 1.1 What a BER is
- A Building Energy Rating is an *asset rating*: standardised energy demand in **kWh/m²/yr** (primary energy), calculated by SEAI's DEAP software from a surveyor's inputs (U-values, heating system, ventilation, etc.). It is **not** measured household consumption.
- Because DEAP is deterministic, the numeric rating is close to a **pure function of the survey fields**. A model given all survey fields will score near-perfect, and that score is meaningless. This is the central trap of the project (see section 4).

### 1.2 Scale change on 24 May 2026
- **Old scale (15 bands):** A1, A2, A3, B1, B2, B3, C1, C2, C3, D1, D2, E1, E2, F, G.
  Commonly cited old thresholds (kWh/m²/yr, upper bound): A1 ≤25, A2 ≤50, A3 ≤75, B1 ≤100, B2 ≤125, B3 ≤150, C1 ≤175, C2 ≤200, C3 ≤225, D1 ≤260, D2 ≤300, E1 ≤340, E2 ≤380, F ≤450, G >450. **Verify these against the data before relying on them** (Task T1.3).
- **New scale (8 bands):** A0, A, B, C, D, E, F, G. **A0** = very high performance **and no fossil fuels**.
- SEAI's public page does **not** publish the new numeric thresholds. Inferring them from the data is part of the problem (Task T2).
- Existing certificates stay valid for 10 years, so the register now contains **both scales**.
- Grant schemes (One Stop Shop, Community Energy Grant): the post-works target moved from **B2 to B**.

### 1.3 Prior work: do NOT just reproduce this

| Work | Approach | Reported result | Gap we exploit |
|---|---|---|---|
| Ali et al., UCD (2019) | Deep learning, ~650k buildings, 199 inputs | 88% accuracy with 82 variables | Uses surveyor-only inputs; random split |
| Laxminarayan Bhat, DBS MSc (2024) | Random forest, 211 to 35/42 features | 88.9% on a class-balanced set | Same |
| Raiyan & Khadar, UCD ACM40960 (2026) | HistGB + SHAP + Streamlit, binary label "worse than B2" | 96% acc, balanced acc 0.86, ROC-AUC 0.97 | 22 features include wall/roof/floor/window U-values; random split; old scale only; no uncertainty |

**What none of them did:** tiered information value, time-based validation, calibrated uncertainty, handling of the new scale.

---

## 2. Data

### 2.1 Primary dataset
- Kaggle: `fionnhughes/irish-building-energy-ratings` (CC BY 4.0, attribute SEAI). Refreshed monthly by the uploader.
  - `building_energy_ratings.parquet` (~240 MB) **use this**
  - `building_energy_ratings.csv` (~1.3 GB)
- Mirror: Hugging Face `FionnHughes/irish-building-energy-ratings`.
- Original source: SEAI National BER Research Tool, https://ndber.seai.ie/BERResearchTool/ber/search.aspx (no API, form download only).
- Known snapshot stats (from the uploader's notebook): **1,450,161 rows, 254 columns**. `energyrating` contains **both** old (A1…G) and new (A0, A, B, C, D, E) labels.

```bash
# download (needs ~/.kaggle/kaggle.json)
kaggle datasets download -d fionnhughes/irish-building-energy-ratings -p data/raw --unzip
```

### 2.2 Columns known to exist (confirm names, they may have trailing spaces)
`countyname`, `dwellingtypedescr`, `year_of_construction`, `typeofrating`, `energyrating`, `berrating`, `co2rating`, `groundfloorarea(sq_m)`, `nostoreys`, `uvaluewall`, `uvalueroof`, `uvaluefloor`, `mainspaceheatingfuel`, `mainwaterheatingfuel`, `dateofassessment`, `structuretype`, `ventilationmethod`, `totalprimaryenergyfact`, `totalco2emissions`, plus many `*primaryenergy*`, U-value, area, boiler and renewables fields.

### 2.3 Rules for raw data
- `data/raw/` is **read-only**. Never edit or overwrite it. All cleaning happens in code and writes to `data/interim/` or `data/processed/`.
- Pin the snapshot: record the download date, file hash (sha256) and row count in `data/SNAPSHOT.md`. The Kaggle file changes monthly, and results must be reproducible against a fixed snapshot.
- Data files are **never committed to git** (`.gitignore` covers `data/`).

---

## 3. The open problem

### 3.1 Main research question
**RQ0:** For an Irish dwelling, how much predictive accuracy for its BER (numeric kWh/m²/yr and band) is achievable at each level of information cost, and where are the diminishing returns?

### 3.2 Sub-questions (open: answer with evidence, not assumptions)
- **RQ1 (information tiers):** What is the accuracy at Tier 0 / 1 / 2 (section 3.3)? Which individual features give the biggest gain per tier?
- **RQ2 (new scale):** What are the numeric thresholds of the new A0–G bands as applied in practice? How cleanly do post-May-2026 certificates separate? How does the A0 "no fossil fuels" condition show up in the data?
- **RQ3 (re-rating):** If every existing certificate were re-rated on the new scale, how does the national distribution change? How many homes sit just below the new grant target **B**?
- **RQ4 (drift):** Does a model trained on older certificates hold up on recent ones (2024–2026)? What drives any degradation (heat pumps, new-build mix, retrofits, the methodology change)?
- **RQ5 (uncertainty):** Can we give calibrated intervals ("90% interval: 180–240 kWh/m²/yr") and band probabilities, and do they hold their coverage per county and per dwelling type?
- **RQ6 (what-if, stretch):** Using the Tier 2 model, what is the estimated rating change from common upgrades (wall insulation, heat pump, windows, attic)? How do these compare with SEAI's published guidance? **This is associational, not causal. Say so everywhere it appears.**

### 3.3 Information tiers (starting proposal, refine in T1.4)

| Tier | Who knows it | Candidate features |
|---|---|---|
| **T0: public** | Anyone, e.g. a property listing | county, dwelling type, year of construction, floor area, number of storeys |
| **T1: homeowner** | Owner, in a 2-minute form | T0 + main space/water heating fuel, glazing type, structure/wall type, ventilation method, presence of solar PV / solar thermal / heat pump |
| **T2: surveyor** | Only after a BER survey | T1 + U-values, boiler efficiency, airtightness, element areas, etc. |
| **Leaky: never a feature** | Derived from the target | `berrating`, `energyrating`, `co2rating`, `totalprimaryenergyfact`, `totalco2emissions`, every `*primaryenergy*`, `*deliveredenergy*`, `*co2*` output column, and anything computed by DEAP after the inputs |

Every column must be assigned to exactly one of T0 / T1 / T2 / Leaky / Drop, with a one-line reason, in `docs/feature_tiers.csv`. **When unsure whether a homeowner would know a field, put it in T2.**

---

## 4. Known traps (read twice)

1. **Target leakage.** Any output column of DEAP used as a feature. Test for it: if one feature alone gives R² > 0.9, treat it as leakage until proven otherwise.
2. **Mixed rating scales** in `energyrating`. Never train a classifier on the raw column. Derive bands from `berrating` using one documented mapping, and keep `scale` (`old`/`new`) as metadata.
3. **Provisional vs final ratings.** `typeofrating` includes values such as Existing / New / Provisional. Provisional = design-stage new builds. Decide whether to keep them and justify the decision.
4. **Repeat assessments.** The same home can be re-assessed (after works or at resale). Data is anonymised, so there is no reliable dwelling ID. **Do not use random splits as the headline result.** Use a time-based split (section 6), and report a random split only for comparison with prior work.
5. **Dirty values.** Zero or absurd floor areas, years like 1700 or 2099, U-values of 0, fuel labels with trailing spaces and long tails, `berrating` outliers (e.g. above 2000). Rules must be explicit, counted and logged, never silent.
6. **Class imbalance.** A0/A1 and G are rare. Report macro-F1 and balanced accuracy, never accuracy alone.
7. **Selection bias.** Homes get BERs when they are sold, let, built or grant-funded. The register is not a random sample of the housing stock. State this in the limitations, and optionally compare the county/type mix against the CSO Census.
8. **Causal overreach.** Feature importance and what-if outputs are not causal effects.

---

## 5. Phases, tasks and acceptance criteria

Work in order. Each phase ends with a short markdown report in `reports/` and a check-in with the human.

### Phase 1: Data audit (no modelling)
- **T1.1** Download, pin the snapshot (`data/SNAPSHOT.md`) and load the parquet with explicit dtypes.
- **T1.2** Profile every column: dtype, % missing, cardinality, min/max, top values. Output: `reports/01_profile.html` or `.md`.
- **T1.3** Rating-scale audit: counts of each `energyrating` label by assessment month; the `berrating` range per label; the date the new labels first appear; confirm or correct the old thresholds in section 1.2.
- **T1.4** Fill in `docs/feature_tiers.csv` (column, tier, reason). Run a single-feature leakage screen (R² of each feature alone against `berrating`).
- **T1.5** Cleaning rules in `src/ber/clean.py`, each one logging the rows affected. Output: `reports/01_cleaning_log.md`.
- **Done when:** a clean `data/processed/ber_clean.parquet` exists; every column is tiered; scale timeline and leakage screen are in the report; the human has approved the tier assignment.

### Phase 2: Scale mapping (RQ2, RQ3)
- **T2.1** On post-24-May-2026 certificates, estimate new band thresholds on `berrating` (e.g. the boundary between adjacent labels; check for overlaps or misfits). Report the confidence and the number of violations.
- **T2.2** Characterise A0: share of non-fossil main fuels, `berrating` range.
- **T2.3** Re-rate all certificates on the new scale and produce national and county distributions, plus the count of homes in the band just below B.
- **Done when:** `src/ber/scales.py` has `old_band(x)` and `new_band(x, fossil_free)` with unit tests; a thresholds table and a re-rating summary are in `reports/02_scales.md`.

### Phase 3: Tiered models (RQ1, RQ4, RQ5)
- **T3.1** Baselines per tier: global median, and median by (dwelling type × construction decade).
- **T3.2** Gradient boosting (LightGBM) regression on `berrating` for T0, T1 and T2. Derive bands from predictions with the Phase 2 mapping.
- **T3.3** Conformal prediction intervals (split or CQR) at 80/90%. Check coverage overall and per county and dwelling type.
- **T3.4** Time-based evaluation (section 6). Report the drift between the validation and test periods.
- **T3.5** Optional: one neural model (an MLP with entity embeddings, or a Tabular transformer) for comparison. Keep it only if it beats LightGBM or teaches something.
- **T3.6** SHAP per tier (global plus a few local examples).
- **Done when:** a single results table (tiers × models × metrics) with confidence intervals; the "information ladder" chart; coverage tables; everything regenerates with one command.

### Phase 4: What-if simulator (RQ6, stretch)
- **T4.1** For the T2 model, define upgrade scenarios as feature edits (e.g. wall U-value → 0.21, main fuel → heat pump).
- **T4.2** Estimate the distribution of predicted change by dwelling type and era, and compare with SEAI guidance.
- **Done when:** `reports/04_whatif.md` with a clear "associational, not causal" disclaimer.

### Phase 5: Ship
- **T5.1** FastAPI service: `POST /predict` (input = T0 or T1 fields, output = kWh/m²/yr, interval, band probabilities on the new scale); `GET /health`; Pydantic schemas; input validation.
- **T5.2** Dockerfile (multi-stage, slim, non-root) and `docker compose up` that runs API + UI.
- **T5.3** Minimal UI (Streamlit or a single HTML page) with a "Tell us 5 things about your home" form.
- **T5.4** CI with GitHub Actions: lint, tests, Docker build.
- **T5.5** Write-ups: `README.md` (non-technical first paragraph), `reports/FINAL.md` (method, results, limitations), and a 300-word plain-English summary for LinkedIn and the portfolio.
- **Done when:** a fresh clone with `docker compose up` works and the README quick-start works.

---

## 6. Evaluation protocol (fixed, do not change without approval)

- **Split by `dateofassessment`:** train = up to 31 Dec 2023; validation = 2024; test = 1 Jan 2025 onward. Never tune on test.
- Report a random 80/20 split **only** as a side comparison with prior work.
- **Regression metrics:** MAE, RMSE, R² on `berrating`, plus MAE per dwelling type and per decade.
- **Band metrics (new scale):** macro-F1, balanced accuracy, ±1-band accuracy, confusion matrix.
- **Uncertainty:** empirical coverage and mean interval width.
- **Statistical honesty:** bootstrap 95% CIs on headline metrics; fixed seeds; at least 3 seeds for the neural models.

---

## 7. Engineering conventions

```
ber-project/
├── PROJECT_BRIEF.md        ← this file
├── README.md
├── pyproject.toml          ← uv or poetry; pin versions
├── configs/                ← YAML: paths, tiers, split dates, model params
├── data/{raw,interim,processed}/   (git-ignored)
├── docs/{DECISIONS.md, feature_tiers.csv, data_dictionary.md}
├── notebooks/              ← exploration only, numbered, never imported
├── src/ber/{io.py, clean.py, scales.py, features.py, train.py, evaluate.py, conformal.py, whatif.py}
├── api/{main.py, schemas.py}
├── app/                    ← demo UI
├── tests/
├── reports/
├── Dockerfile, docker-compose.yml
└── .github/workflows/ci.yml
```

- Python 3.11+, pandas or polars, LightGBM, scikit-learn, MAPIE (or hand-written conformal), SHAP, FastAPI, pytest, ruff.
- Logic lives in `src/`, not notebooks. Notebooks only call `src/`.
- Every pipeline step can be run from the CLI: `python -m ber.train --config configs/t1.yaml`.
- Track experiments in MLflow (local) or at least a CSV in `reports/experiments.csv`: run id, tier, model, params, metrics, data hash, git sha.
- Tests: unit tests for `scales.py`, the cleaning rules and the API schemas; one end-to-end smoke test on a 10k-row sample.
- Small, focused commits with clear messages. One task per branch/PR where possible.

---

## 8. Rules for agents

1. **Do not invent facts.** If a number isn't from the data or a cited source, don't write it. Mark guesses as `ASSUMPTION:` in `docs/DECISIONS.md`.
2. **Log every non-trivial decision** (what, why, alternatives considered) in `docs/DECISIONS.md`.
3. **Stop and ask the human** before: changing the evaluation protocol, dropping more than 2% of rows in one rule, moving a column between tiers after approval, adding paid services, or publishing anything.
4. **Never** commit data, credentials or `kaggle.json`.
5. **Prefer simple first.** A baseline goes in before any model; LightGBM goes in before any neural net.
6. **Report negative results.** If T1 barely beats T0, that is a finding. Do not tune until it looks good.
7. Attribute SEAI (CC BY 4.0) in the README and any published output.
8. Write reports for a smart non-specialist: lead with the finding, then the method.

---

## 9. Open questions for the human (answer before Phase 3)

- [ ] Primary audience: research study first (recommended), or homeowner tool first?
- [ ] Keep provisional (design-stage) ratings or drop them?
- [ ] Domestic only, or include non-domestic if present?
- [ ] Compute budget: laptop CPU only, or the GPU server too?
- [ ] Target timeline (suggested: 5–6 weeks).

---

## 10. Sources
- Kaggle dataset: https://www.kaggle.com/datasets/fionnhughes/irish-building-energy-ratings
- Uploader's analysis notebook: https://www.kaggle.com/code/fionnhughes/irish-building-energy-ratings-analysis
- SEAI BER Research Tool: https://ndber.seai.ie/BERResearchTool/ber/search.aspx
- SEAI new BER scale: https://www.seai.ie/ber/new-simplified-scale
- Ali et al. (UCD, 2019): https://researchrepository.ucd.ie/server/api/core/bitstreams/b6a28036-6f33-40a9-82cf-7d5284c5435b/content
- Laxminarayan Bhat (DBS, 2024): https://esource.dbs.ie/items/a40c825c-4c3f-4863-b17f-b595e611f514
- Raiyan & Khadar (UCD ACM40960, 2026): https://github.com/ACM40960/Explainable-Machine-Learning-for-Irish-Residential-Energy-Retrofit-Prioritisation-Using-BER-Data
