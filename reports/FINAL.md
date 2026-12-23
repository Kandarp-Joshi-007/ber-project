# How much does a BER survey actually tell you?

A Building Energy Rating (BER) says how much energy an Irish home needs per square metre per year under standard use. Getting one means paying an assessor to survey the home. We asked how close you can get without the survey, using 1.4 million certificates from SEAI's national register.

**Most of the information is in the survey.** On 2025-26 certificates, a model that knows only public facts about a home is wrong by 66 kWh/m2/yr on average. A short homeowner form brings that down to 52, and the surveyor's inputs bring it to 16. Bands B and C are each 75 wide, so the first two are good enough to sort homes into rough groups and too weak to stand in for a certificate.

![Average error by information available](figures/03_information_ladder.png)

## What each layer of information is worth (RQ1)

| Information | Average error (95% CI) | R2 | Within one band | Macro-F1 |
|---|---|---|---|---|
| Median rating for the home's type and decade | 70.5 (69.9-71.2) | 0.34 | 76% | 0.20 |
| T0, public facts | 66.3 (65.8-66.8) | 0.41 | 78% | 0.27 |
| T1, plus homeowner form | 52.2 (51.5-52.8) | 0.66 | 85% | 0.41 |
| T2, plus survey inputs | 16.4 (13.1-19.4) | 0.96 | 99% | 0.75 |

Error is mean absolute error in kWh/m2/yr. Bands are on the new A0-G scale. The test set is 295,297 certificates from January 2025 to September 2026, for homes with no matching earlier certificate.

The public model beats a lookup table of medians by only 4 kWh/m2/yr. Year of construction does most of the work in it, followed by floor area, and the table already has the decade. In the homeowner model the useful additions are the number of chimneys, the heating fuel and the ventilation method. With a survey, the wall U-value comes first.

The T2 score needs care. SEAI's DEAP software calculates the rating from the surveyor's inputs, so T2 is learning a formula, and a high score is expected. It is the top of the ladder here and says little about modelling skill.

Error also depends heavily on age. For the public model it is 8 for homes built in the 2020s, 47 for the 2000s and 119 for the 1950s. Our guess is that upgrades explain much of this, since some old homes have been retrofitted and a listing doesn't say which.

## The new scale (RQ2, RQ3)

SEAI moved from 15 bands to 8 on 24 May 2026. The CSO publishes the new cut-offs (A up to 75, B 150, C 225, D 275, E 325, F 375). They match 99.5% of the 80,598 certificates that carry new-scale labels. Nearly all of the mismatches are homes that our fossil-fuel rule calls A0 and the register calls A: a rating of 42 or less is not enough for A0, because the home must also burn no fossil fuel on site.

If every certificate were re-rated on the new scale:

- 37.4% would meet the new grant target, B. Only 28.1% meet the old one, B2. The new target is looser in numbers (150 against 125).
- 130,376 certificates sit between 125 and 150, so they missed the old target and meet the new one.
- 425,668 certificates are in C, the band just below the target.

These are counts of certificates. Homes get a BER when they are sold, let, built or grant-funded, and some have more than one, so the percentages do not describe the national housing stock.

## Do the models hold up over time? (RQ4)

They drift. On average, every model rates recent homes worse than they are, for two reasons we can identify.

1. The homes being certified got better. The average rating was 221 in the training years (to 2023) and about 160 from 2024 on.
2. The method changed. On 24 May 2026 SEAI put new energy factors and a new methodology into DEAP ([SEAI notice of changes](https://www.seai.ie/ber/support-for-ber-assessors/deap)). For the same survey inputs, a 2026 new-scale certificate comes out about 15 to 18 kWh/m2/yr lower than the survey model expects. That model's error is 11 on old-scale certificates and 28 on new-scale ones.

A model trained before the change needs correcting against recent certificates before anyone uses it.

A random split hides all of this. On a random 80/20 split the T2 error is 8, half its error on later certificates. The prior studies we compared against (listed in the project brief) used random splits, so their scores probably flatter their models in the same way.

## Can the uncertainty be trusted? (RQ5)

On average, yes, provided it is refreshed. We used conformal prediction, which sets the width of a range from the errors on recent certificates. When the ranges are recalibrated each month on the previous three months, 90% ranges contain the true rating 90.0% (T0), 89.8% (T1) and 89.4% (T2) of the time. Calibrated once on 2024 and left alone, T2 falls to 80%.

The ranges are wide. The average full width is 285 kWh/m2/yr for T0, 219 for T1 and 64 for T2. Some groups also do worse than the average: top-floor apartments are covered only 78% of the time for T2. The weakest counties, in the calibrate-once version, were Dublin 6 (77% for T0, 70% for T1) and Dublin 2 (59% for T2).

## What could upgrades do? (RQ6)

**These are associations, not causal effects.** We edited the survey inputs of 60,000 recent homes and looked at how the T2 estimate moved. Each upgrade was applied only to homes that could take it.

| Upgrade | Typical change (kWh/m2/yr) | Middle 80% of homes |
|---|---|---|
| Heat pump | -103 | -192 to -56 |
| Wall insulation | -58 | -115 to -22 |
| Attic insulation | -28 | -79 to -10 |
| New windows | -10 | -23 to -2 |
| All four | -131 | -260 to -77 |

Where the same building was certified twice with a heat pump added in between, the real change after 2024 was -83 and the model said -84 (29 pairs). Wall insulation was understated, -79 against -106, on only 12 pairs. The attic and window figures look small next to real pairs because most of those homes changed the boiler too. All of the figures use the pre-May 2026 method.

## The estimator

The API and web page serve T0 and T1. They return an estimate, 80% and 90% ranges, and a probability for each band. For the test below, each estimate was corrected using certificates from July to September 2026, in ten groups by predicted rating.

We then downloaded SEAI's register on 22 December 2026 and scored the estimator on certificates from October on. None of them had been used to build or choose anything.

| October to December 2026 (50,581 certificates) | Error before correction | Error as served (95% CI) | 90% range held | Average range width |
|---|---|---|---|---|
| T0, public facts | 69.3 | 47.9 (46.3-49.7) | 89.8% | 196 |
| T1, plus homeowner form | 55.3 | 40.4 (38.9-42.0) | 90.1% | 170 |

The ranges hold at the promised rate on new data. They are weakest for the tenth of homes with the highest predicted ratings, where a 90% range held 84% (T0) and 86% (T1) of the time. Among counties with at least 200 certificates, the lowest were Co. Roscommon for T0 (85%) and Dublin 6 for T1 (84%).

This test also exposed a mistake in our own earlier check on September, which gave errors of 42.7 and 38.0. It had left out homes rated above 450, about 2% of the total, because their G label is the same on both scales. The figures above include them. With those homes left out, the new months give 42.7 and 37.1, so the correction method itself has held up.

After the test we refitted the correction on these October to December certificates, worst homes included, and the app now uses that version. In a trial fitted on October and November and scored on December, the 90% range for the highest predicted ratings held 89% (T0) and 91% (T1) of the time, up from 84% and 86%. We then gave each range separate low and high ends that scale with the prediction, because old homes were getting ranges that started below zero. That brings the December figures for the highest predicted ratings to 88% and 89%. The version in the app needs January's certificates for a clean test of its own.

## Method

- **Data:** the SEAI register through a Hugging Face mirror, pinned to one revision (`data/SNAPSHOT.md`). There are 1,450,161 certificates, and 1,406,804 after cleaning. Nearly all of the rows removed are provisional ratings for homes not yet built.
- **Leakage:** all 252 columns were sorted into public, homeowner, surveyor, leaky or dropped. Anything DEAP calculates (energy use, CO2 and similar) is never a feature.
- **Split by date:** train to the end of 2023, validate on 2024, test from January 2025. Homes that look like one certified in an earlier period are left out of the headline.
- **Models:** one LightGBM regression per tier with fixed settings. Validation chose only the number of boosting rounds. Bands come from the predicted number.
- **Confidence intervals** resample whole months, since certificates from one month are alike.

## Limitations

1. The register is not a random sample of Irish homes.
2. It has no dwelling ID. We match repeat certificates on the building's shape, which misses repeats where an assessor measured differently.
3. The models were trained before the May 2026 method change and are corrected afterwards. They have not been retrained on new-method certificates.
4. The app's ranges are a little too narrow for the homes with the highest predicted ratings, and for detached houses (88% and 89% held in December).
5. The new-scale errors in the drift section leave out homes rated above 450, because their label doesn't show which scale they are on.
6. The published A0 rule needs flags that older certificates lack, so our count of older homes that would re-rate as A0 is an upper bound.
7. We did not try a neural model, or give the simple type-and-decade median the same correction as the served models. Part of the drop from 69 to 48 could be available to that median too.

## Reproduce

```bash
uv sync --all-extras
uv run python -m ber.pull --revision 33a9fb690a749b9ae4a46ea0eb42cf6d3d06e342
uv run python -m ber.phase1         # clean data, audit reports
uv run python -m ber.rerate         # new-scale results
uv run python -m ber.train && uv run python -m ber.report3   # models, about 40 min, 8 GB RAM
uv run python -m ber.export && uv run python -m ber.serving_check
uv run python -m ber.whatif
```

The October to December test uses SEAI's own export, which SEAI replaces over time, so it can't be downloaded again exactly. `reports/06_fresh_check.md` records the file's hash and `ber.fresh_check` tests the current app on any later export. `ber.recalibrate` refits the correction.

Details are in `reports/01_data_audit.md`, `02_scales.md`, `03_models.md`, `04_whatif.md`, `05_serving.md`, `06_fresh_check.md`, `07_recalibration.md` and `08_ranges.md`. Every choice is logged in `docs/DECISIONS.md`.

Contains data from the Sustainable Energy Authority of Ireland (SEAI), licensed CC BY 4.0, via the `FionnHughes/irish-building-energy-ratings` mirror.
