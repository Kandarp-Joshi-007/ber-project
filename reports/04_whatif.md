# Phase 4: what-if simulator (RQ6)

> **Associational, not causal.** These are associational estimates, not causal effects: they show how the model's estimate changes when the inputs of a home are edited, based on how ratings differ between similar homes in the SEAI register. They are not a quote, a BER, or a promise of savings. Only a BER assessor can rate the upgraded home.

Regenerate: `uv run python -m ber.whatif` (decisions D-023, D-024).

## Method

- **Model:** the surveyor tier (T2) LightGBM from Phase 3 (D-017, D-019; test MAE 16.4,
  R2 0.95). A BER is computed by DEAP from the surveyed inputs, so T2 is in effect an
  approximate DEAP emulator. The public (T0) and homeowner (T1) models do not see U-values or
  heating efficiencies and are not used for what-ifs.
- **Homes:** 60,000 randomly sampled 2025-26 certificates on the old DEAP method (the method
  T2 was trained on). Each upgrade is applied only to homes that could take it: walls with
  U > 0.6, roofs with U > 0.4, windows with U > 2.0, and for the heat pump a main heating
  efficiency below 200% and no group heating.
- **Edits:** Wall insulation (U 0.27), Attic insulation (U 0.16), New windows (U 1.4), Heat pump, All four (whole-home upgrade). U-values are lowered to the
  target, never raised. The heat pump copies 29 heating-system inputs from real
  heat-pump homes built before 2006 in the training period (median or
  most common value; efficiency 387.0%, water heating
  222.26%).
- **Change** = edited prediction minus unedited prediction, in kWh/m2/yr (negative is
  better). p10 and p90 show the spread across homes, not the uncertainty for one home.
- **Support:** for each dwelling type and era, the number of training homes already in the
  upgraded state. Under 200 is flagged `thin_support`: the model has seen few such
  homes and is extrapolating. Cells with fewer than 100 eligible homes are left out.

## Results

| scenario | n | median_base | median_change | p10_change | p90_change | median_pct_change | share_reaching_b2 | share_reaching_new_b |
|---|---|---|---|---|---|---|---|---|
| attic | 10158 | 262 | -28 | -79 | -10 | -11 | 8% | 17% |
| heat_pump | 45123 | 172 | -103 | -192 | -56 | -61 | 89% | 93% |
| package | 36684 | 188 | -131 | -260 | -77 | -72 | 100% | 100% |
| wall | 13468 | 261 | -58 | -115 | -22 | -23 | 13% | 24% |
| windows | 35014 | 185 | -10 | -23 | -2 | -6 | 21% | 36% |
| package, homes starting in D2 | 3156 | 278 | -206 | -234 | -183 | -74 | 100% | 100% |
| wall, U 0.21 (brief example) | 13468 | 261 | -61 | -119 | -25 | -24 | 14% | 26% |

### By dwelling type

| scenario | type_group | n | median_base | median_change | p10_change | p90_change | share_reaching_b2 |
|---|---|---|---|---|---|---|---|
| attic | Apartment | 409 | 311 | -36 | -149 | -9 | 4% |
| attic | Detached | 3499 | 263 | -28 | -80 | -11 | 10% |
| attic | Mid-terrace | 2159 | 270 | -34 | -89 | -11 | 6% |
| attic | Semi-d / end terrace | 4091 | 250 | -24 | -67 | -9 | 8% |
| heat_pump | Apartment | 6880 | 168 | -94 | -174 | 4 | 90% |
| heat_pump | Detached | 17959 | 163 | -104 | -194 | -62 | 90% |
| heat_pump | Mid-terrace | 5334 | 191 | -110 | -212 | -59 | 83% |
| heat_pump | Semi-d / end terrace | 14950 | 177 | -104 | -190 | -62 | 88% |
| package | Apartment | 4912 | 194 | -129 | -229 | -70 | 99% |
| package | Detached | 14751 | 177 | -129 | -260 | -79 | 100% |
| package | Mid-terrace | 4573 | 209 | -144 | -280 | -76 | 100% |
| package | Semi-d / end terrace | 12448 | 190 | -131 | -260 | -79 | 100% |
| wall | Apartment | 2755 | 216 | -35 | -97 | -14 | 19% |
| wall | Detached | 3988 | 277 | -61 | -122 | -25 | 11% |
| wall | Mid-terrace | 2400 | 270 | -59 | -101 | -23 | 8% |
| wall | Semi-d / end terrace | 4325 | 269 | -72 | -120 | -28 | 13% |
| windows | Apartment | 4961 | 190 | -11 | -31 | 1 | 16% |
| windows | Detached | 14403 | 173 | -10 | -23 | -2 | 29% |
| windows | Mid-terrace | 4157 | 206 | -10 | -23 | -1 | 13% |
| windows | Semi-d / end terrace | 11493 | 190 | -11 | -22 | -3 | 16% |

## Does the model get real upgrades right?

48,987 pairs of consecutive certificates of the same building shell (same county,
type, year, floor area and element areas; at most 3 certificates per shell; both on the old
method). `emulator` compares the predicted change between the two certificates (all inputs
as recorded) with the actual change. Each upgrade row uses pairs where only that upgrade
happened, and applies the scenario edit to the earlier certificate. Pairs completed before
2024 were partly seen in training, so the "after 2024" rows are the fairer check.

| check | pairs | n | median_actual | median_predicted | mae | corr | median_all_recorded_changes |
|---|---|---|---|---|---|---|---|
| emulator | all | 48987 | 0 | 0 | 2 | 0.98 | 0 |
| emulator | after 2024 | 11498 | 0 | 0 | 2 | 0.97 | 0 |
| emulator, rating changed > 10 | all | 7998 | -13 | -7 | 7 | 0.99 | -7 |
| emulator, rating changed > 10 | after 2024 | 1479 | -18 | -14 | 10 | 0.98 | -14 |
| wall | all | 41 | -70 | -61 | 41 | 0.71 | -72 |
| wall | after 2024 | 12 | -106 | -79 | 57 | 0.73 | -114 |
| attic | all | 62 | -57 | -22 | 58 | 0.49 | -56 |
| attic | after 2024 | 12 | -49 | -13 | 46 | 0.59 | -28 |
| windows | all | 112 | -29 | -11 | 36 | 0.48 | -34 |
| windows | after 2024 | 49 | -35 | -11 | 41 | 0.55 | -36 |
| heat_pump | all | 66 | -76 | -74 | 18 | 0.90 | -76 |
| heat_pump | after 2024 | 29 | -83 | -84 | 18 | 0.75 | -84 |

How to read it: `median_all_recorded_changes` is the emulator's prediction for the same pairs
using every input that changed between the two certificates. Where it matches
`median_actual` but `median_predicted` (the scenario edit alone) does not, the gap comes from
other works done at the same time, not from the model. In the 2026-12-13 run this is the
case for attic and window pairs: about 70% of them also changed the boiler efficiency, and
about half changed doors, the hot-water cylinder or ventilation. Single-measure jobs are rare
in the register, so the single-measure rows (attic, windows) cannot be checked directly and
are likely conservative compared with what a real certificate shows after such a job. The
heat-pump and wall rows agree with real pairs. The emulator shrinks large changes slightly
towards zero (median -7 predicted vs -13 actual where the rating moved by more than 10).

## Comparison with SEAI

- SEAI's One Stop Shop figures for January to June 2026 (583 private homes, typically a heat
  pump, windows and doors, wall and attic insulation, ventilation and solar PV) give an
  average BER uplift from **D2 to A2**: about 270 to about 40 kWh/m2/yr
  (https://www.seai.ie/grants/home-energy-grants/one-stop-shop/SEAI-OSS-Median-Costs-and-Grants.pdf,
  read 2026-12-13). Compare with the `package` row; the package here has no solar PV or
  ventilation upgrade.
- The National Home Energy Upgrade Scheme requires at least B2 and an improvement of at least
  100 kWh/m2/yr (Oireachtas answers, e.g. 2023-11-22). `share_reaching_b2` shows how often each
  upgrade alone gets there.
- SEAI advises "fabric first": insulate before fitting a heat pump. The heat-pump row assumes
  the home's fabric as it is; in a leaky home the real heat pump would be sized and perform
  differently.

## Limitations

1. **Not causal.** Homes that already have an upgrade differ from those that don't in ways
   the inputs may not capture. The model has learned DEAP's response only where the register
   has examples (see `support`).
2. **Old DEAP method.** T2 was trained on certificates before the 24 May 2026 method change
   (D-018). New-method ratings are lower, by more for worse homes and electric heating, so
   new-method changes (especially for heat pumps) may differ.
3. **Edits are simplified.** A real upgrade also changes things the edit leaves alone:
   airtightness after windows, thermal bridging after wall insulation, ventilation, the wall
   type description. The heat pump's inputs are a typical profile, not designed for the home.
4. **Real pairs are noisy.** A pair may be two identical homes in one estate, not one home;
   assessors differ; and DEAP versions changed between certificates.

## Served table

`models/whatif.json` holds the type x era table (summary numbers only). `GET /whatif` returns
the rows for one home's dwelling type and era with this disclaimer.

## All cells (dwelling type x era)

| scenario | type_group | era | n | median_change | p10_change | p90_change | support | thin_support |
|---|---|---|---|---|---|---|---|---|
| attic | Apartment | 1971-1990 | 116 | -24 | -101 | -4 | 8562 | False |
| attic | Apartment | pre-1919 | 137 | -62 | -160 | -14 | 6384 | False |
| attic | Detached | 1919-1945 | 446 | -41 | -88 | -14 | 3331 | False |
| attic | Detached | 1946-1970 | 769 | -36 | -84 | -14 | 9430 | False |
| attic | Detached | 1971-1990 | 1235 | -21 | -65 | -10 | 32853 | False |
| attic | Detached | 1991-2005 | 282 | -17 | -54 | -10 | 32254 | False |
| attic | Detached | pre-1919 | 722 | -38 | -86 | -12 | 3409 | False |
| attic | Mid-terrace | 1919-1945 | 468 | -41 | -87 | -13 | 2597 | False |
| attic | Mid-terrace | 1946-1970 | 684 | -34 | -85 | -12 | 6653 | False |
| attic | Mid-terrace | 1971-1990 | 392 | -19 | -72 | -9 | 17481 | False |
| attic | Mid-terrace | pre-1919 | 583 | -46 | -104 | -13 | 1930 | False |
| attic | Semi-d / end terrace | 1919-1945 | 516 | -29 | -67 | -12 | 3484 | False |
| attic | Semi-d / end terrace | 1946-1970 | 1571 | -28 | -71 | -11 | 11465 | False |
| attic | Semi-d / end terrace | 1971-1990 | 1522 | -18 | -58 | -9 | 32495 | False |
| attic | Semi-d / end terrace | 1991-2005 | 165 | -13 | -29 | -8 | 48046 | False |
| attic | Semi-d / end terrace | pre-1919 | 311 | -39 | -79 | -11 | 1388 | False |
| heat_pump | Apartment | 1919-1945 | 151 | -134 | -218 | -52 | 160 | True |
| heat_pump | Apartment | 1946-1970 | 161 | -128 | -229 | -53 | 231 | False |
| heat_pump | Apartment | 1971-1990 | 368 | -144 | -208 | -81 | 250 | False |
| heat_pump | Apartment | 1991-2005 | 2838 | -118 | -173 | -70 | 1201 | False |
| heat_pump | Apartment | 2006+ | 2867 | -10 | -118 | 7 | 17635 | False |
| heat_pump | Apartment | pre-1919 | 495 | -149 | -245 | -71 | 182 | True |
| heat_pump | Detached | 1919-1945 | 911 | -150 | -252 | -75 | 669 | False |
| heat_pump | Detached | 1946-1970 | 1748 | -143 | -246 | -76 | 1126 | False |
| heat_pump | Detached | 1971-1990 | 4689 | -124 | -211 | -74 | 1878 | False |
| heat_pump | Detached | 1991-2005 | 6857 | -97 | -145 | -66 | 2937 | False |
| heat_pump | Detached | 2006+ | 2598 | -68 | -101 | -45 | 20150 | False |
| heat_pump | Detached | pre-1919 | 1156 | -148 | -248 | -74 | 874 | False |
| heat_pump | Mid-terrace | 1919-1945 | 700 | -136 | -239 | -65 | 325 | False |
| heat_pump | Mid-terrace | 1946-1970 | 1186 | -129 | -229 | -66 | 590 | False |
| heat_pump | Mid-terrace | 1971-1990 | 1085 | -113 | -206 | -67 | 1173 | False |
| heat_pump | Mid-terrace | 1991-2005 | 1033 | -93 | -138 | -61 | 975 | False |
| heat_pump | Mid-terrace | 2006+ | 550 | -60 | -92 | -33 | 9812 | False |
| heat_pump | Mid-terrace | pre-1919 | 780 | -145 | -239 | -71 | 329 | False |
| heat_pump | Semi-d / end terrace | 1919-1945 | 916 | -131 | -227 | -69 | 581 | False |
| heat_pump | Semi-d / end terrace | 1946-1970 | 2841 | -130 | -230 | -69 | 1155 | False |
| heat_pump | Semi-d / end terrace | 1971-1990 | 3915 | -115 | -200 | -71 | 1882 | False |
| heat_pump | Semi-d / end terrace | 1991-2005 | 5024 | -97 | -143 | -65 | 4160 | False |
| heat_pump | Semi-d / end terrace | 2006+ | 1770 | -67 | -104 | -35 | 36653 | False |
| heat_pump | Semi-d / end terrace | pre-1919 | 484 | -141 | -246 | -69 | 289 | False |
| package | Apartment | 1919-1945 | 123 | -204 | -337 | -104 | 30 | True |
| package | Apartment | 1946-1970 | 137 | -192 | -334 | -101 | 83 | True |
| package | Apartment | 1971-1990 | 336 | -166 | -267 | -102 | 76 | True |
| package | Apartment | 1991-2005 | 2714 | -130 | -198 | -78 | 369 | False |
| package | Apartment | 2006+ | 1184 | -91 | -158 | -55 | 15055 | False |
| package | Apartment | pre-1919 | 418 | -224 | -367 | -99 | 51 | True |
| package | Detached | 1919-1945 | 795 | -215 | -333 | -113 | 399 | False |
| package | Detached | 1946-1970 | 1562 | -194 | -321 | -107 | 709 | False |
| package | Detached | 1971-1990 | 3908 | -154 | -258 | -96 | 1082 | False |
| package | Detached | 1991-2005 | 5811 | -111 | -164 | -78 | 726 | False |
| package | Detached | 2006+ | 1597 | -82 | -116 | -62 | 15999 | False |
| package | Detached | pre-1919 | 1078 | -224 | -348 | -121 | 389 | False |
| package | Mid-terrace | 1919-1945 | 628 | -198 | -315 | -104 | 151 | True |
| package | Mid-terrace | 1946-1970 | 1056 | -179 | -298 | -92 | 278 | False |
| package | Mid-terrace | 1971-1990 | 937 | -135 | -232 | -81 | 515 | False |
| package | Mid-terrace | 1991-2005 | 886 | -100 | -149 | -67 | 391 | False |
| package | Mid-terrace | 2006+ | 328 | -74 | -102 | -54 | 9431 | False |
| package | Mid-terrace | pre-1919 | 738 | -211 | -342 | -112 | 142 | True |
| package | Semi-d / end terrace | 1919-1945 | 802 | -190 | -311 | -100 | 351 | False |
| package | Semi-d / end terrace | 1946-1970 | 2492 | -184 | -308 | -95 | 666 | False |
| package | Semi-d / end terrace | 1971-1990 | 3430 | -147 | -256 | -88 | 1051 | False |
| package | Semi-d / end terrace | 1991-2005 | 4192 | -112 | -164 | -76 | 2024 | False |
| package | Semi-d / end terrace | 2006+ | 1092 | -84 | -118 | -62 | 35246 | False |
| package | Semi-d / end terrace | pre-1919 | 440 | -222 | -335 | -121 | 138 | True |
| wall | Apartment | 1919-1945 | 106 | -69 | -141 | -36 | 478 | False |
| wall | Apartment | 1946-1970 | 128 | -71 | -137 | -24 | 1543 | False |
| wall | Apartment | 1971-1990 | 251 | -46 | -95 | -23 | 2440 | False |
| wall | Apartment | 1991-2005 | 1342 | -32 | -58 | -17 | 5625 | False |
| wall | Apartment | 2006+ | 563 | -20 | -39 | -8 | 40608 | False |
| wall | Apartment | pre-1919 | 365 | -92 | -152 | -35 | 1173 | False |
| wall | Detached | 1919-1945 | 623 | -70 | -133 | -30 | 2455 | False |
| wall | Detached | 1946-1970 | 973 | -70 | -122 | -26 | 6306 | False |
| wall | Detached | 1971-1990 | 1341 | -48 | -102 | -23 | 20405 | False |
| wall | Detached | pre-1919 | 989 | -73 | -133 | -32 | 1891 | False |
| wall | Mid-terrace | 1919-1945 | 517 | -64 | -104 | -25 | 2820 | False |
| wall | Mid-terrace | 1946-1970 | 765 | -64 | -100 | -27 | 4704 | False |
| wall | Mid-terrace | 1971-1990 | 427 | -44 | -83 | -18 | 9850 | False |
| wall | Mid-terrace | pre-1919 | 675 | -63 | -109 | -24 | 1366 | False |
| wall | Semi-d / end terrace | 1919-1945 | 578 | -80 | -132 | -30 | 3432 | False |
| wall | Semi-d / end terrace | 1946-1970 | 1730 | -79 | -122 | -30 | 9191 | False |
| wall | Semi-d / end terrace | 1971-1990 | 1590 | -59 | -111 | -28 | 20366 | False |
| wall | Semi-d / end terrace | pre-1919 | 399 | -77 | -127 | -31 | 939 | False |
| windows | Apartment | 1946-1970 | 119 | -11 | -32 | 4 | 860 | False |
| windows | Apartment | 1971-1990 | 288 | -18 | -35 | -4 | 886 | False |
| windows | Apartment | 1991-2005 | 2722 | -12 | -31 | -1 | 2359 | False |
| windows | Apartment | 2006+ | 1333 | -8 | -22 | 1 | 41218 | False |
| windows | Apartment | pre-1919 | 406 | -13 | -36 | 7 | 874 | False |
| windows | Detached | 1919-1945 | 675 | -10 | -23 | -0 | 1337 | False |
| windows | Detached | 1946-1970 | 1397 | -12 | -26 | -2 | 2531 | False |
| windows | Detached | 1971-1990 | 3626 | -13 | -28 | -4 | 5082 | False |
| windows | Detached | 1991-2005 | 5929 | -10 | -20 | -3 | 3819 | False |
| windows | Detached | 2006+ | 1837 | -4 | -11 | 1 | 24820 | False |
| windows | Detached | pre-1919 | 939 | -9 | -23 | 0 | 1438 | False |
| windows | Mid-terrace | 1919-1945 | 529 | -10 | -23 | -2 | 1105 | False |
| windows | Mid-terrace | 1946-1970 | 908 | -11 | -24 | -2 | 1426 | False |
| windows | Mid-terrace | 1971-1990 | 834 | -11 | -25 | -3 | 2268 | False |
| windows | Mid-terrace | 1991-2005 | 895 | -10 | -22 | -2 | 1376 | False |
| windows | Mid-terrace | 2006+ | 352 | -4 | -11 | 1 | 17539 | False |
| windows | Mid-terrace | pre-1919 | 639 | -10 | -24 | -1 | 988 | False |
| windows | Semi-d / end terrace | 1919-1945 | 664 | -10 | -21 | -2 | 1641 | False |
| windows | Semi-d / end terrace | 1946-1970 | 2082 | -12 | -23 | -3 | 3664 | False |
| windows | Semi-d / end terrace | 1971-1990 | 3043 | -12 | -24 | -4 | 4721 | False |
| windows | Semi-d / end terrace | 1991-2005 | 4196 | -11 | -21 | -4 | 5993 | False |
| windows | Semi-d / end terrace | 2006+ | 1130 | -5 | -12 | -1 | 57730 | False |
| windows | Semi-d / end terrace | pre-1919 | 378 | -9 | -22 | -0 | 726 | False |
