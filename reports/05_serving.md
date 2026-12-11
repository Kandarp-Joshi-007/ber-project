# Serving calibration check (D-022)

Regenerate with `uv run python -m ber.serving_check`. New-scale certificates (DEAP 4.3, from June 2026) of homes not seen before. Each row calibrates on earlier months and evaluates on the next month only. 'Global' is one bias shift and one interval width for every home; 'binned' uses ten equal-count bins of the predicted rating, each with its own shift and width. Target coverage 90%.

| Tier | Calibrate on | Evaluate | n | MAE raw | MAE global | MAE binned | Coverage global | Coverage binned | Worst bin global | Worst bin binned | Width global | Mean width binned |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T0 | 2026-06 to 2026-07 | 2026-08 | 18,485 | 61.5 | 52.9 | 43.5 | 90.8% | 89.4% | 56.6% | 86.3% | 244 | 188 |
| T0 | 2026-06 to 2026-08 | 2026-09 | 18,632 | 62.3 | 52.7 | 42.7 | 90.1% | 91.2% | 55.4% | 88.6% | 241 | 188 |
| T1 | 2026-06 to 2026-07 | 2026-08 | 18,485 | 50.9 | 44.8 | 38.6 | 89.9% | 90.3% | 56.6% | 87.8% | 194 | 163 |
| T1 | 2026-06 to 2026-08 | 2026-09 | 18,632 | 51.3 | 44.7 | 38.0 | 89.8% | 90.7% | 55.0% | 88.2% | 195 | 161 |

## T0 by predicted-rating bin (evaluate 2026-09)

| Bin | Raw prediction up to | n | Shift | Coverage global | Coverage binned | Width binned |
|---|---|---|---|---|---|---|
| 1 | 39 | 1,956 | -3.9 | 100.0% | 94.0% | 28 |
| 2 | 72 | 2,250 | -5.4 | 100.0% | 93.0% | 67 |
| 3 | 154 | 1,611 | -31.6 | 99.5% | 88.6% | 117 |
| 4 | 174 | 1,857 | -40.0 | 98.1% | 90.7% | 132 |
| 5 | 192 | 1,806 | -44.3 | 97.0% | 90.8% | 159 |
| 6 | 211 | 1,818 | -50.8 | 94.8% | 90.3% | 182 |
| 7 | 235 | 1,892 | -55.5 | 89.1% | 90.4% | 231 |
| 8 | 265 | 1,851 | -62.9 | 82.7% | 90.3% | 281 |
| 9 | 312 | 1,810 | -71.8 | 82.0% | 92.2% | 313 |
| 10 | max | 1,781 | -134.5 | 55.4% | 90.6% | 405 |

## T1 by predicted-rating bin (evaluate 2026-09)

| Bin | Raw prediction up to | n | Shift | Coverage global | Coverage binned | Width binned |
|---|---|---|---|---|---|---|
| 1 | 37 | 2,003 | -2.7 | 99.9% | 92.4% | 32 |
| 2 | 56 | 2,164 | -4.1 | 99.9% | 92.9% | 52 |
| 3 | 137 | 1,720 | -27.4 | 98.2% | 90.7% | 114 |
| 4 | 161 | 1,895 | -32.2 | 97.8% | 91.3% | 119 |
| 5 | 179 | 1,810 | -35.1 | 97.2% | 90.9% | 132 |
| 6 | 199 | 1,777 | -38.4 | 94.2% | 88.2% | 151 |
| 7 | 222 | 1,781 | -42.2 | 92.3% | 90.2% | 175 |
| 8 | 252 | 1,933 | -49.7 | 84.3% | 89.5% | 227 |
| 9 | 296 | 1,788 | -57.3 | 75.8% | 90.8% | 270 |
| 10 | max | 1,761 | -91.4 | 55.0% | 89.2% | 377 |

## T0 binned coverage by dwelling type (evaluate 2026-09)

| Dwelling type | n | Coverage |
|---|---|---|
| Detached house | 6,688 | 88.4% |
| Mid-terrace house | 2,085 | 89.3% |
| Semi-detached house | 4,827 | 90.6% |
| End of terrace house | 1,293 | 91.4% |
| Top-floor apartment | 828 | 95.7% |
| Mid-floor apartment | 1,778 | 98.4% |
| Ground-floor apartment | 830 | 98.4% |
| Maisonette | 292 | 99.7% |

## T1 binned coverage by dwelling type (evaluate 2026-09)

| Dwelling type | n | Coverage |
|---|---|---|
| Detached house | 6,688 | 88.5% |
| Mid-terrace house | 2,085 | 88.7% |
| Semi-detached house | 4,827 | 90.1% |
| End of terrace house | 1,293 | 91.2% |
| Ground-floor apartment | 830 | 94.0% |
| Top-floor apartment | 828 | 94.9% |
| Maisonette | 292 | 97.6% |
| Mid-floor apartment | 1,778 | 97.8% |
