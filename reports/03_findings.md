## Findings first

1. **Public information alone gets within about 71 kWh/m2/yr on average.** That is the same as a simple median by dwelling type and decade (70.5). LightGBM on T0 improves RMSE and R2 (0.39 against 0.34) and band F1, but not MAE. Most of what a listing tells you is the build era.
2. **A two-minute homeowner form cuts the error by about a fifth** (T1 MAE 55, R2 0.63). Heating fuel, chimneys and ventilation do the work.
3. **The surveyor's inputs are what make a rating precise** (T2 MAE 19, R2 0.95, 98% of homes within one band). The step from T1 to T2 is the largest by far: most of a BER's information is only available from a survey.
4. **Every model overpredicts newer certificates, and the new scale makes it worse.** Trained on certificates up to 2023, T2 overpredicts old-scale test certificates by 9 kWh/m2/yr on average and new-scale ones (from late May 2026) by 29. Its error rises from 13 to 30. With the same surveyed inputs, a new-scale certificate rates about 20 lower (D-018), which points to the methodology change rather than the homes. T0 and T1 overpredict by 35 to 60 throughout, because recent homes are better than older certificates suggest.
5. **Uncertainty holds up for T0 and T1, not for T2.** 90% intervals cover 90.1% (T0) and 89.5% (T1) of test homes, but 81% for T2 because of finding 4. Coverage is lowest in some Dublin postcodes and for top-floor apartments.
6. **A random split flatters every model**, as in prior work. See `random_20pct` under "All results".

Numbers below are generated; this section is written by hand and should be re-checked after any re-run.
