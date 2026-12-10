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
