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

## D-017 Phase 3 modelling protocol (2026-12-10)
- **What:** One LightGBM regression per tier on `berrating`, with fixed parameters (`ber.train.PARAMS`; squared-error loss, learning rate 0.1, 127 leaves) and no tuning. Early stopping uses the last 10% of the training period by date (late 2023), never validation or test. Conformal intervals are calibrated on 2024 and applied to 2025-26. Headline numbers use test homes not seen in an earlier period (D-012). Bands come from predictions through `new_band`. T0 never predicts A0 (it knows no fuels), T1 uses main fuels only, and T2 uses the full fossil-free rule.
- **Why:** The brief says simple first, no tuning on test, and report negative results. Squared error predicts the mean, which R2 and RMSE need. Its MAE is slightly worse than a median-based loss would give.
- **Alternatives:** L1/Huber loss (better MAE, worse RMSE); tuning on validation (deferred: fixed defaults keep the tier comparison fair).

## D-018 Calibrated intervals break where the rating method changed (2026-12-10, finding)
- **What:** Models trained on certificates up to 2023 overpredict later ones. T2's mean error is about +10 kWh/m2/yr on old-scale test certificates and about +29 on new-scale ones, steady from month to month after the switch (`reports/03_models.md`). With the same surveyed inputs, a certificate issued on the new scale has a `berrating` about 20 lower than an old-scale one.
- **ASSUMPTION:** This reflects the DEAP methodology update that came with the new scale (e.g. changed primary energy factors), not a change in homes. Not verified against SEAI documentation yet.
- **Consequence:** 90% conformal intervals calibrated on 2024 cover 90% of test homes for T0 and 89.5% for T1, but only 81% for T2, where the shift is large relative to the error. Coverage also drops for groups such as Dublin 6 and top-floor apartments. Options for later: recalibrate on new-scale certificates only, add a new-scale indicator once there is enough new-scale training data, or use Mondrian (per-group) conformal.
