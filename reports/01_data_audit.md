# Phase 1 report: data audit

Snapshot: Hugging Face revision `33a9fb6` (`data/SNAPSHOT.md`), 1,450,161 rows, 252 columns.
Regenerate everything with `uv run python -m ber.phase1`.

## Findings first

1. **The register's labels follow the published thresholds exactly.** After cleaning, 0 of 1,406,804 rows sit outside their label's band (to 0.01 kWh/m2/yr), on both scales. The old thresholds in brief 1.2 and the CSO new-scale thresholds (D-002) are confirmed. See `01_scale_audit.md`.
2. **A0 is not a pure numeric band.** 3,672 homes rated at or below 42 carry an A label, not A0, so they failed the Zero Emission Building test. This is the starting point for RQ2.
3. **The scale switch is sharp by assessment date.** The last old-scale label is on an assessment dated 2026-05-21; every rating assessed from June 2026 onward uses the new scale. Some earlier assessments (from 2020) carry new labels, because the label follows the publication date.
4. **Negative ratings are real.** All 5,261 negative values left after cleaning are A1, A0 or A homes (solar PV export). They are kept down to -51.7.
5. **Repeat assessments across periods look rare.** Matching on the building shell links 1.3% of validation and 0.6% of test rows to an earlier period (a lower bound; D-012).
6. **Only one column is leaky on its own** by the brief's R2 > 0.9 test: `energyrating`. `epc` and `co2rating` reach 0.86. All three are Leaky. See `01_leakage_screen.md`.
7. **Ratings fall over time.** A column's step function fitted on 2007 to 2023 often scores lower plain R2 on 2024 than its squared correlation, because the average rating dropped from 221 (train) to 160 kWh/m2/yr (validation and test). That is drift, for RQ4, and it means a model trained only on old data will overpredict.

## Cleaning (T1.5)

43,357 rows removed (2.99%), 1,406,804 kept. Full counts in `01_cleaning_log.md`.

| Rule | Removed |
|---|---:|
| Assessment date after the snapshot (years 2109, 2408, 2703) | 3 |
| Assessment date before the BER scheme (2002 to 2006) | 7 |
| Provisional (design-stage) rating, D-003 | 41,902 |
| Non-domestic dwelling type | 0 |
| Built more than a year after it was assessed | 881 |
| Floor area outside 0.01% to 99.99% (11.63 to 839.9 m2) | 282 |
| berrating outside 0.01% to 99.99% (-51.7 to 1,989.41) | 282 |

## Split (brief section 6)

| Split | Rows | Dates | Shell seen earlier |
|---|---:|---|---:|
| train | 977,165 | 2007-04-29 to 2023-12-31 | 0 |
| val | 132,436 | 2024 | 1,741 |
| test | 297,203 | 2025-01-01 to 2026-09-30 | 1,906 |

## Needs the owner

- **Approve the feature tiers** in `docs/feature_tiers.csv` (D-013). Phase 1 is not done until this is approved. Three agent choices to confirm are listed in D-013.
- **Note:** the provisional rule removes 2.89%, over the brief's 2% limit; it runs because you approved it on 2026-12-09 (D-009).
- **Note:** 38,037 exact duplicate rows (2.70%) are kept and flagged, not dropped (D-011). Dropping them would need your approval.

## Not done yet

- `docs/data_dictionary.md` (meaning and units per column) is still a stub. `01_profile.md` covers type, missing share, range and common values for every column.
- The 73,270 G ratings above 450 cannot be placed on a scale from the label alone (`rating_scale = unknown`). Phase 2 derives bands from `berrating`, so this does not block anything.
