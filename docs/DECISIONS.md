# Decisions

Every non-trivial decision: what, why, and the alternatives considered (PROJECT_BRIEF.md section 8).
Guesses are marked `ASSUMPTION:`. Newest last.

## D-001 Pin the raw data to a Hugging Face revision (2026-12-09)
- **What:** Download `building_energy_ratings.parquet` from the `FionnHughes/irish-building-energy-ratings` mirror at a fixed commit, recorded in `data/SNAPSHOT.md` with its sha256.
- **Why:** The Kaggle copy is overwritten monthly. A hash proves which file was used but cannot restore it; a pinned revision can be downloaded again. It also needs no credentials.
- **Alternatives:** Kaggle download plus hash (not recoverable, needs a token); private copy of the file only (recoverable but not shareable).
- **Owner approval:** 2026-12-09 ("go with recommendations").

## D-002 New-scale thresholds come from a published source (2026-12-09)
- **What:** Use the CSO table: A0 <= 42 and meets EU Zero Emission Building criteria, A <= 75, B <= 150, C <= 225, D <= 275, E <= 325, F <= 375, G > 375 (kWh/m2/yr). Old thresholds in brief section 1.2 confirmed by the same source.
- **Why:** The brief says SEAI does not publish them; the CSO does. RQ2 becomes validating the register against these numbers, not inferring them.
- **Source:** https://www.cso.ie/en/releasesandpublications/ep/p-dber/domesticbuildingenergyratingsquarter22026/backgroundnotes/ ; band widths and G > 375 also in https://deapguide.seai.ie/en/general/deap-methodology/ber-certificate
- **Consequence:** The grant target moved from B2 (<= 125) to B (<= 150), which is looser in numbers. RQ3 counts homes between 125 and 150.
- **Open:** The exact Zero Emission Building test for A0 is not on the pages checked. ASSUMPTION: main space and water heating fuel being non-fossil is necessary but may not be sufficient. To check in Phase 2.

## D-003 Drop provisional ratings from training and evaluation (2026-12-09)
- **What:** Rows with a provisional `typeofrating` are excluded from modelling and counted in the cleaning log.
- **Why:** They describe design-stage homes not yet built, which does not match the screening use case.
- **Owner approval:** 2026-12-09.

## D-004 Domestic dwellings only (2026-12-09)
- **Why:** The source is the domestic register. Phase 1 confirms no non-domestic rows are present.

## D-005 Compute: CPU only, cloud workspace (2026-12-09)
- **Why:** LightGBM on ~1.45M rows trains in minutes on CPU. A GPU would only help the stretch neural model.

## D-006 Research study first, homeowner tool second; 6-week timeline (2026-12-09)
- **What:** T3.5 (neural model) and Phase 4 (what-if) are stretch goals that start only after Phase 3 passes review.

## D-007 Snapshot differs from the brief's stated shape (2026-12-10)
- **What:** The pinned file (HF revision `33a9fb6`, see `data/SNAPSHOT.md`) has 1,450,161 rows, matching the brief, but 252 columns, not 254, and is about 182 MB, not ~240 MB.
- **Why it matters:** The brief's figures came from the Kaggle uploader's notebook. The mirror may drop or rename two columns, or use different compression.
- **Finding:** The two missing columns are `totalprimaryenergyfact` and `totalco2emissions`. Both are on the brief's Leaky list, so no feature tier is affected.
- **Also seen at download (for Phase 1 cleaning rules):** `dateofassessment` is text such as "Apr  1 2008 12:00AM", with parsed years up to 2703. `berrating` ranges from -473 to 32,135.
- **Action:** Data wins (brief, top note). T1.2 confirms the full column set; T1.5 adds explicit, counted rules for impossible dates and `berrating` outliers. Owner to be told in the Phase 1 report.

## D-008 Assessment-date rules (2026-12-10)
- **What:** Drop rows whose `dateofassessment` cannot be parsed (0), falls after the snapshot date 2026-12-10 (3 rows: years 2109, 2408, 2703), or falls before 1 Jan 2007 (7 rows: 2002 to 2006).
- **Why:** BER certificates became mandatory for new dwellings on 1 Jan 2007 (existing homes from 1 Jan 2009), per Oireachtas answers, e.g. https://www.oireachtas.ie/en/debates/question/2008-05-20/503/. Earlier dates and far-future dates are entry errors. The latest real date in the snapshot is 2026-09-30.
- **Alternatives:** Repair the years (e.g. 2703 to 2023): rejected, it is guessing.
- **Owner approval:** 2026-12-10 ("go" on the proposed date rule).

## D-009 Provisional drop removes 2.89% of rows (2026-12-10)
- **What:** D-003 removes 41,902 rows (2.89%), above the brief's 2% per-rule limit (rule 8.3).
- **Why it is allowed:** The owner approved dropping provisional ratings on 2026-12-09 (D-003). The code still enforces the 2% limit for every other rule: a rule above it stops the run unless it is named in `approved_large_drops` in `configs/clean.yaml`.
- **Owner to note:** The approval was given before the size was known. Flagged in the Phase 1 report.

## D-010 Percentile cuts for floor area and berrating (2026-12-10)
- **What:** After the date, type and build-year rules, drop rows outside the 0.01% to 99.99% percentiles of total floor area (kept 11.63 to 839.9 m2; 282 rows dropped) and then of `berrating` (kept -51.7 to 1,989.41 kWh/m2/yr; 282 rows dropped). Floor area goes first because tiny areas inflate a per-m2 rating.
- **Why:** The upper berrating cut lands near the brief's "above 2000" example. Negative ratings are real: every negative row carries an A1, A0 or A label (net solar PV export), so a cut at 0 would remove about 5,300 genuine high-performance homes.
- **Why on all periods, not train only:** Recent homes have more PV, so the low tail moves down over time (train p0.01 is -28.3; all-period is -51.7). Train-only cuts would remove genuine recent A-rated homes from test, biasing the drift result (RQ4). These are validity rules, not fitted features.
- **Alternatives:** Fixed physical limits (no published source found); 0.1%/99.9% (removes about 5 times more rows, including plausible G-rated homes up to about 1,400).
- **Owner approval:** 2026-12-10 ("go" on a percentile-based range). The exact percentiles are an agent choice: ASSUMPTION that 1 in 10,000 rows per tail is the error rate. Easy to change in `configs/clean.yaml`.

## D-011 Exact duplicate rows are kept and flagged (2026-12-10)
- **What:** 38,037 cleaned rows (2.70%) are identical to another row in all 252 columns. They are kept, with `exact_dup_count`.
- **Why:** In the raw file they are mostly semi-detached houses, mid-floor flats and mid-terraces, about half of them new builds, typically assessed on the same day. Identical flats in one block are distinct homes with identical inputs, and there is no certificate ID to tell a true duplicate apart. Dropping them would also exceed the 2% rule limit. They share an assessment date, so they never straddle train and test: checked on the snapshot, 0 of 14,890 duplicate groups span two splits (and a unit test pins this).
- **Alternatives:** Keep one per group (needs owner approval, over 2%); down-weight in training (Phase 3 option).

## D-012 Repeat-assessment fingerprint and the headline evaluation set (2026-12-10)
- **What:** `fp_id` hashes the building shell: county, dwelling type, construction year, floor area (1 dp), storeys, and wall, window and roof area (0 dp). A validation or test row whose fingerprint appears in an earlier period gets `fp_seen_before = True`: 1,741 val rows (1.31%) and 1,906 test rows (0.64%). Headline metrics use rows where it is False; metrics on all rows are reported beside them.
- **Why:** There is no dwelling ID. Shell geometry survives insulation and heating upgrades, so a re-rating after works keeps its fingerprint. Tested on the snapshot: a coarser key (county, type, year, floor area) matched 12% of test rows to train, but the matched pairs differed by a median 56 kWh/m2/yr, so it mostly links different homes of the same design. The chosen key matched 0.3% with a median difference of 24; adding door area matched 0.1% with a median of 9.
- **Limitation:** If assessors re-measure areas differently, real repeats are missed, so 0.6% to 1.3% is a lower bound on repeats. Phase 3 will rerun the headline numbers with the coarse key as a sensitivity check. `sa_code` (small area) is empty in this snapshot, so it cannot help.
- **Owner approval:** fingerprinting approved in the plan (2026-12-09); exact key is an agent choice.

## D-013 Feature tiers (2026-12-10, approved)
- **What:** `docs/feature_tiers.csv` assigns all 252 raw columns plus 6 pipeline columns: T0 6, T1 10, T2 140, Leaky 41, Drop 61. Leaky includes every DEAP output (primary energy, delivered energy, CO2, EPC/CPC, heat loss indicator, MPCDER, renewable ratios) and DEAP lookup factors.
- **Agent choices to confirm:** T1 adds chimneys, open flues, underfloor heating and PV panel count to the brief's list; `firstwalltype_description` stays T2 (a coarse cavity/solid/timber version could be T1); `purposeofrating` is dropped because "Grant Support" marks post-works homes.
- **Leakage screen:** only `energyrating` passes R2 0.9 on its own. `epc` (0.86) and `co2rating` (0.86) come close and are Leaky anyway.
- **Owner approval:** 2026-12-10 ("tiers ok"), including the three agent choices above.

## D-014 New-scale thresholds as applied match the published ones (2026-12-10)
- **What:** Reading edges from the 80,598 new-scale labels gives A/B 75, B/C 150.01, C/D 225.01, D/E 275.01, E/F 325, F/G 375. No label sits more than 0.01 on the wrong side. `ber.scales.new_band` uses the published values (D-002), which agree with 99.54% of new-scale labels. Of the 369 disagreements, 364 are A homes at or below 42 that our fossil-free rule calls A0 (D-015). The other 5 sit 0.01 above an edge (rounding).
- **Why:** RQ2 asked for thresholds "as applied in practice". The labels show the published table is what SEAI applies, so no threshold needs estimating.

## D-015 A0 needs more than a rating of 42 or less (2026-12-10)
- **What:** `fossil_free()` calls a home fossil-free when: no fossil main space or water heating fuel (a missing fuel, mostly group heating, does not disqualify); no fossil secondary space heater; and, where the new-scale fields exist, `issystemapplicable` is not 0 and `overrideisfossilfuelusedonsite` is not 1. `new_band` gives A0 when the rating is at most 42 and the home is fossil-free. On new-scale certificates at or below 42 this matches the register for 97.7% of homes: all 11,995 A0 are found, and 364 A homes are wrongly called A0.
- **ASSUMPTION:** `supplshfuel` codes 28, 11, 12 and 28030 are non-fossil. The codes have no published key (search found none), so these were inferred from the snapshot. They are the only secondary-heater codes that appear on A0 certificates.
- **Limitation for re-rating (RQ3):** Older certificates lack the two new-scale flags. Without them the rule's precision drops to 84.7%, so the 99,725 older certificates re-rated A0 are an upper bound (about 84,500 at that precision).

## D-016 Re-rating counts certificates, with a per-home sensitivity check (2026-12-10)
- **What:** `reports/02_scales.md` re-rates all 1,406,804 cleaned certificates. It also re-rates the latest certificate per building shell (`fp_id`, 1,239,045), which stands in for homes.
- **Results:** 37.4% meet the new grant target B (at most 150), against 28.1% for the old B2 (at most 125). 130,376 certificates (121,972 per shell) sit between 125 and 150: they missed the old target and meet the new one. 425,668 (402,972 per shell) are in C, the band just below B.
- **Caveat:** These are counts from the register, not the national housing stock (brief trap 7).

## D-017 Phase 3 modelling protocol (2026-12-10; learning rate and early stopping amended by D-019, intervals by D-020)
- **What:** One LightGBM regression per tier on `berrating`, with fixed parameters (`ber.train.PARAMS`; squared-error loss, learning rate 0.1, 127 leaves) and no tuning. Early stopping uses the last 10% of the training period by date (late 2023), never validation or test. Conformal intervals are calibrated on 2024 and applied to 2025-26. Headline numbers use test homes not seen in an earlier period (D-012). Bands come from predictions through `new_band`. T0 never predicts A0 (it knows no fuels), T1 uses main fuels only, and T2 uses the full fossil-free rule.
- **Why:** The brief says simple first, no tuning on test, and report negative results. Squared error predicts the mean, which R2 and RMSE need. Its MAE is slightly worse than a median-based loss would give.
- **Alternatives:** L1/Huber loss (better MAE, worse RMSE); tuning on validation (deferred: fixed defaults keep the tier comparison fair).

## D-018 Ratings dropped when SEAI changed the method on 24 May 2026 (2026-12-10, finding; verified 2026-12-11)
- **What:** Models trained on certificates up to 2023 overpredict later ones. T2's mean error is about +6 kWh/m2/yr on old-scale test certificates and +26 on new-scale ones, steady month to month after the switch (`reports/03_models.md`). Among 2026 test certificates, a new-scale one rates about 15 to 18 kWh/m2/yr lower than the model expects for the same surveyed inputs: about 15 for electrically heated homes (roughly 21% of their mean rating) and 18 for the rest (roughly 10%).
- **Verified:** SEAI's DEAP page, Notice of Changes, "Recast EPBD (May 2026)": "The updated primary energy, CO2eq factors, and methodology will be implemented in DEAP and NEAP on 24th May 2026. From the implementation date, BERs will be published using the updated assessment procedures only." (https://www.seai.ie/ber/support-for-ber-assessors/deap, read 2026-12-11). The DEAP 4.3 workbook (valid from 17 June 2026) also fixed the fossil fuel check for group heating, which touches the A0 rule (D-015).
- **Not verified:** the new electricity primary energy factor. A third-party article gives 1.75 to 1.5; SEAI's public pages checked do not state it. The larger relative drop for electric homes fits a lower electricity factor, but fossil-heated homes drop too, so the change is wider than that one factor.
- **Consequence:** A model trained before 24 May 2026 is biased on every later certificate, so its intervals must be recalibrated on recent certificates (D-020), and RQ4 drift results must separate the method change from changes in the homes.

## D-019 Early stopping on 2024 MAE, learning rate 0.05 (2026-12-11, amends D-017)
- **What:** LightGBM now uses learning rate 0.05, reports MAE (`metric: l1`) and stops when validation (2024) MAE has not improved for 100 rounds, up to 8,000 rounds. Everything else in D-017 stands. The random 80/20 side comparison stops on the last 10% of its own training part.
- **Why:** D-017 stopped on squared error over late 2023. For T0 that halted after 30 rounds and left the model level with the median baseline (test MAE 70.9 against 70.5). On T0: switching the stopping metric to MAE gives 68.9; stopping on 2024 gives 66.3. Final rounds: T0 211, T1 389, T2 6,961. Test MAE: T0 66.3, T1 52.2, T2 16.4 (were 70.9, 55.0, 18.8).
- **Trade-off:** Validation now chooses one setting (the number of rounds), as the brief allows; test is still untouched. The 2024 residuals that calibrate static intervals come from data that chose the stopping point, a slight optimism; the recalibrated intervals (D-020) are unaffected after their first three months.

## D-020 Intervals are recalibrated monthly, separately by rating scale (2026-12-11)
- **What:** `ber.conformal.rolling_mondrian`. For each test month, calibration uses only certificates from the 3 months before it, in the same rating scale (old or new). A scale with fewer than 500 rows in the window borrows the whole window. Each group's median residual is added to the prediction first, and the conformal quantile is taken around it. The model artefact stores the latest new-scale offsets for serving (`interval_new_scale`).
- **Results (test, 90% target):** coverage 90.0% (T0), 89.8% (T1), 89.4% (T2), against 89.9%, 89.4% and 80.0% when calibrated once on 2024. T2 covers 89.3% after the switch; its worst month is 86.2%. The T2 interval widens from 50 to 64 kWh/m2/yr, which is the honest price of the shift.
- **Alternatives tried (independent model, same data):** a rolling window without the scale split covered only 82.5% after the switch, because old-scale certificates kept arriving and diluted it. Without the median shift, coverage was the same but intervals were about 14% wider.
- **Limitation:** Needs labelled certificates from recent months, which the register supplies monthly. T2 still under-covers top-floor apartments (78% at 90%); a Mondrian split by dwelling type would be the next step.

## D-021 The API serves T0 and T1 from small model files committed to the repo (2026-12-11, approved by the owner 2026-12-13)
- **What:** `POST /predict` takes public facts (T0) or public facts plus homeowner details (T1), as the brief's T5.1 says. T2 is not served: a surveyor has the full DEAP inputs, and its form would have about 70 fields. The two LightGBM models and their metadata live in `models/` (6.6 MB), so `docker compose up` works from a fresh clone without the 180 MB data download or a training run. `ber.export` copies them from `data/processed/models/`, and `ber.train` now also saves training categories, numeric ranges and serving calibration. The API refuses unknown categories and numbers outside the training range instead of extrapolating.
- **Why committed, not built in Docker:** training needs the Hugging Face download and about 3 minutes of CPU per build, and CI never downloads data (brief 2.3). The files are trained models, not certificate rows; attribution is in `models/README.md`.
- **Alternatives:** a GitHub release asset or Hugging Face model repo (cleaner history once models change often; needs a download step in the Dockerfile); serving T2 too.
- **A0:** T0 knows no fuels, so it never places a home in A0; the response says so and counts that mass as A. T1 checks main fuels only (as in D-017).

## D-022 Served estimates and ranges are calibrated by predicted rating (2026-12-11, approved by the owner 2026-12-13; amends D-020 for serving)
- **What:** `ber.conformal.binned_calibration`. The serving window (latest 3 months of new-scale certificates, D-020) is split into ten equal-count bins of the raw prediction. For each bin: the estimate is shifted by the bin's median residual, the 80/90% ranges use the bin's own conformal quantile around it, and band probabilities come from the bin's residual quantiles.
- **Why:** D-020 serves one shift and one width for every home. The shift is about -36 kWh/m2/yr (T0), but the DEAP 4.3 drop grows with the rating: about -4 for homes predicted below 40 and -135 for the worst tenth. With one global shift a 2024 new build came out at 1 kWh/m2/yr, and the worst tenth of homes was covered only 55% of the time (new builds 100%).
- **Check (`reports/05_serving.md`, calibrate on June-August 2026, evaluate September, 18,632 new-scale certificates):** T0 MAE 52.7 -> 42.7, coverage 90.1% -> 91.2%, worst bin 55% -> 89%, mean width 241 -> 188. T1 MAE 44.7 -> 38.0, coverage 89.8% -> 90.7%, worst bin 55% -> 88%, width 195 -> 161. A second check (June-July -> August) agrees. Every dwelling type is at 88% or above.
- **Update 2026-12-22:** the clean test has been run, see D-025.
- **Caveat:** these months are inside the Phase 3 test period and were looked at to choose this method; the August and September checks are not untouched holdouts. The next month of SEAI data is the clean test. Band probabilities treat a home's error as typical of its bin; they are approximate.

## D-023 What-if simulator design (2026-12-13, approved by the owner 2026-12-22)
- **What:** `ber.whatif` (brief Phase 4, RQ6). Upgrades are edits to the surveyor (T2) inputs: wall U-values to 0.27 (TGD L 2019 upgrade value; the brief's 0.21 example is run as a sensitivity), roof to 0.16, windows to 1.4, and a heat pump that copies 29 heating-system inputs from real heat-pump homes built before 2006 (median or most common value: space heating 387%, water 222%). U-values are only ever lowered. Each edit is applied to old-scale 2025-26 certificates that could take it (wall U > 0.6, roof > 0.4, windows > 2.0, heating efficiency < 200% and no group heating). The output is the spread of the predicted change across homes, by dwelling type and era, with a `thin_support` flag where fewer than 200 training homes are already in the upgraded state (9 of 105 cells, all apartments or pre-1946 terraces).
- **Why T2 only:** a BER is computed by DEAP from the surveyed inputs, so T2 (R2 0.95) is an approximate DEAP emulator, which makes input edits far more meaningful than for a typical observational model. T0/T1 do not see U-values or efficiencies; a heat pump flag in T1 mostly marks new builds, so a T1 what-if would mix up the heat pump with the fabric of new homes.
- **Validation:** consecutive certificates of the same building shell (`ber.split.fingerprint`, at most 3 per shell, both old method). On 48,987 pairs the emulator's predicted change tracks the actual change (correlation 0.98; 0.98 on pairs whose rating moved by more than 10). Heat pump pairs: predicted -84 vs actual -83 kWh/m2/yr (after 2024, n = 29). Wall: -79 vs -106 (n = 12). Attic and windows alone understate real pairs (-13 vs -49, -11 vs -35) because about 70% of those jobs also replaced the boiler; with all recorded changes the emulator matches (-36 vs -35 for windows).
- **Results (medians, kWh/m2/yr):** heat pump -103, wall -58, attic -28, windows -10, all four -131; all four on homes starting in D2: 278 -> 72 (SEAI One Stop Shop Jan-Jun 2026: D2 -> A2, with solar PV and ventilation included).
- **Not done:** no per-home interval on a change (conformal intervals cover levels, not differences); no solar PV or ventilation scenario; no new-method (DEAP 4.3) version, since T2 was trained before 24 May 2026 (D-018).
- **Owner approval:** 2026-12-22, by merging PR 9 after being told that merging approves D-023 and D-024. The retrofit targets stand, and the attic and window rows stay as "measure alone".

## D-024 The API serves a precomputed what-if table, not a live T2 model (2026-12-13, approved by the owner 2026-12-22)
- **What:** `GET /whatif?dwelling_type=&year_built=` returns the D-023 cells for that home's type group and era from `models/whatif.json` (40 KB, summary numbers only), with the disclaimer. The page shows them under the estimate. If the file is missing, the endpoint returns 404 and the rest of the API is unaffected.
- **Why:** a homeowner does not know their U-values, and serving T2 would need its 79 MB model and a ~70-field form (D-021). Typical changes for similar homes are honest about what can be said without a survey.
- **Alternatives:** serve T2 with a short form that fills the rest from typical values for the type and era (more personal, but mostly made-up inputs); apply the change to the user's own estimate (rejected: the change is on the old DEAP method while the estimate is calibrated to the new one).


## D-025 Clean test of the served models on October to December 2026 (2026-12-22)
- **What:** `ber.fresh_check` scores the committed T0 and T1 models and their D-022 calibration on 50,581 certificates assessed 1 October to 21 December 2026, for homes not certified before. Nothing was refitted. The data is SEAI's own register export, downloaded 2026-12-22, because the mirror has not been updated since 1 October. All research results stay on the pinned snapshot.
- **Result (`reports/06_fresh_check.md`):** T0 MAE 47.9 and 90% coverage 89.8%; T1 MAE 40.4 and coverage 90.1%. The D-022 calibration holds on data it was not chosen on.
- **Error found in the earlier check:** `ber.serving_check` keeps `rating_scale == "new"`. A G label above 450 fits both scales and is marked `unknown`, so the check, and the calibration window, left out the worst 2% or so of homes. That made the September MAE look better than it was (42.7 for T0). On the same restricted population the new months also give 42.7. From June 2026 every certificate uses the new scale, so the fresh check goes by assessment date and keeps them.
- **Changed:** `recent_check` in `models/*_meta.json`, so the API and page quote the new figures. Estimates and ranges are the same as before.
- **Weak spots:** the tenth of homes with the highest predicted ratings has 83.7% (T0) and 85.5% (T1) coverage. Detached houses have 87.1% (T0), so the API now warns about their range.
- **Data handling:** the export pads text with spaces, which would turn fuel types into missing values; `read_register` strips them, and the check stops if over 1% of a column's labels are unknown to the model. SEAI also drops some older certificates, so "certified before" looks at the pinned file as well.
- **Next step, for the owner to decide:** recalibrate on October to December with the homes above 450 included. It should lift coverage for the worst homes, and would need a later month to test.

## D-026 Served correction refitted on October to December 2026, worst homes included (2026-12-23, approved by the owner 2026-12-23)
- **What:** `ber.recalibrate` refits the D-022 correction (same method, ten bins) on all 50,581 certificates from the D-025 test. The LightGBM models are unchanged. Homes above 450 are now part of the calibration.
- **Check before refitting (`reports/07_recalibration.md`):** fitted on October and November, scored on 12,136 December certificates against the correction it replaces. 90% coverage for the top tenth of predicted ratings goes from 83.7% to 89.4% (T0) and from 86.0% to 90.7% (T1). MAE hardly moves (44.8 to 44.5, and 37.9 to 37.8). Ranges are 6% (T0) and 3% (T1) wider on average.
- **What the API quotes:** the December check of the refitted method, T0 44.5 and T1 37.8. These are lower than D-025's 47.9 and 40.4 because December was an easier month: the old correction scored 44.8 and 37.9 on it. D-025 is still the headline accuracy.
- **Consequence:** October to December is no longer unseen data. `ber.fresh_check` now starts the day after the calibration window (22 December 2026), so January's certificates are the next clean test. The `06_fresh_check.md` figures belong to the models at commit 5fc370e.
- **Known limitation:** ranges are symmetric around the estimate, but errors for the worst homes are not. A 1935 semi-detached house in Cork gets a 90% range of -68 to 461 (it was -3 to 397), and the low end is not realistic. Separate lower and upper quantiles would fix this. That changes the method; see D-027.

## D-027 Ranges get separate low and high ends that scale with the prediction (2026-12-23, proposed)
- **What:** each bin's range now has its own low and high end, set so that an equal share of calibration certificates falls outside on each side. In bins where every raw prediction is at least 50, the ends are fractions of the prediction. Below 50 they stay fixed offsets, because dividing by a value near zero is unstable. Estimates, models and band probabilities are unchanged.
- **Why:** D-026's symmetric ranges gave 9.9% (T0) and 5.0% (T1) of pre-2000 homes a 90% range that starts below 0.
- **Check (`reports/08_ranges.md`):** fitted on October and November, scored on December. Pre-2000 homes with a low end below 0: 0.0% (T0) and 1.1% (T1). 90% coverage 90.9% and 90.8% (symmetric: 91.2% for both), and average width about the same (203 against 200, and 168 against 170). The 1935 house in D-026 goes from -68 to 461, to 56 to 482.
- **Cost:** 90% coverage of the top bin is 1.5 points lower, 87.9% (T0) and 89.3% (T1). It is spread more evenly: for T0, the lower and upper half of that bin had 96% and 83% with fixed offsets, and have 89% and 86% now.
- **Alternatives tried:** separate ends with fixed offsets (4.7% of pre-2000 T0 homes still start below 0); cutting the range off at 0 (hides the problem and leaves the ranges as uneven as before).
- **Not changed:** new homes can still get a low end slightly below 0. Homes with enough solar panels do have negative ratings.
- **Caveat:** the scaling was added after seeing December's results for fixed offsets, so December is not a clean test of it. January's certificates will be.
- **Older report:** `07_recalibration.md` comes from the version of `ber.recalibrate` in PR 11; the command now writes `08_ranges.md`.
