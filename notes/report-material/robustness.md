# Robustness to shifted demand (supplementary)

**DQN was trained only on the original demand (Store A 20, Store B 10), and the baselines were tuned only on it. Nothing was retrained or retuned for these settings.** Seeds 970000–970049 (50 years, the same in every setting). Plan: `notes/plan-robustness.md`. Data: `archive/robustness/`.

**Only the Poisson demand means change.** The lead times (depot 2 days, Store A 1 day, Store B 3 days), prices, holding costs, action grid and starting-stock distribution are unchanged. In "Store B demand mean 15", Store B's daily demand is Poisson with mean 15 instead of 10; its lead time is still 3 days.

Supplementary: reported as a limitation, and the headline results are unchanged (D31).

| Setting | Settled reward | Echelon reward | V2 reward (± seeds) | Fill overall: settled / echelon / V2 | V2 − settled (years better) | V2 − echelon (years better) |
|---|---|---|---|---|---|---|
| Original demand (reference) (demand means: A 20, B 10) | 96,424 | 96,280 | 96,974 ± 57 | 94.6% / 96.5% / 95.4% | +550 (48 of 50) | +694 (48 of 50) |
| Both demand means −20% (demand means: A 16, B 8) | 69,428 | 66,376 | 65,190 ± 963 | 99.3% / 99.7% / 99.7% | -4,238 (0 of 50) | -1,186 (0 of 50) |
| Both demand means +20% (demand means: A 24, B 12) | 106,899 | 110,971 | 107,343 ± 162 | 82.9% / 87.1% / 83.0% | +444 (50 of 50) | -3,628 (0 of 50) |
| Store B demand mean 15 (demand means: A 20, B 15) | 102,799 | 105,441 | 103,302 ± 616 | 83.4% / 86.4% / 83.8% | +503 (50 of 50) | -2,139 (0 of 50) |

## Full tables

### Original demand (reference) (demand means: A 20, B 10)

| Metric | Settled baseline (60 / 24 / 32) | Echelon baseline (120 / 28 / 36) | V2 DQN, 5 seeds |
|---|---|---|---|
| 365-day reward | 96,424 (± 1,035) | 96,280 (± 1,161) | 96,974 ± 57 |
| Fill rate Store A | 95.5% (± 0.6%) | 96.8% (± 0.5%) | 96.5% ± 0.6% |
| Fill rate Store B | 92.8% (± 0.8%) | 96.0% (± 0.6%) | 93.3% ± 0.6% |
| Fill rate overall | 94.6% (± 0.5%) | 96.5% (± 0.4%) | 95.4% ± 0.5% |
| Average stock depot | 4.24 (± 0.31) | 2.45 (± 0.18) | 1.48 ± 0.27 |
| Average stock Store A | 3.99 (± 0.26) | 5.93 (± 0.31) | 4.86 ± 0.37 |
| Average stock Store B | 3.85 (± 0.33) | 5.87 (± 0.43) | 4.82 ± 0.35 |
| Lost sales per year, Store A | 325.6 (± 45.4) | 235.7 (± 39.3) | 257.6 ± 42.7 |
| Lost sales per year, Store B | 264.3 (± 32.6) | 145.8 (± 23.9) | 243.9 ± 22.2 |

Baselines: value (± std over years). V2: mean ± std over the 5 seeds of each seed's value. Fill rates are pooled over years (D30); lost sales are per year.

| Paired, same year | Mean difference per year | Std over years | Std error | Years better |
|---|---|---|---|---|
| V2 − settled | +550.0 | 347.6 | 49.2 | 48 of 50 |
| V2 − echelon | +694.4 | 289.4 | 40.9 | 48 of 50 |
| Echelon − settled | -144.4 | 375.6 | 53.1 | 16 of 50 |

| V2 seed | 365-day reward | vs settled: mean diff, years better | vs echelon: mean diff, years better |
|---|---|---|---|
| 200000 | 96,915.0 | +490.9, 45 of 50 | +635.3, 48 of 50 |
| 200001 | 97,053.6 | +629.5, 48 of 50 | +773.9, 50 of 50 |
| 200002 | 96,961.3 | +537.2, 47 of 50 | +681.6, 49 of 50 |
| 200003 | 96,931.2 | +507.2, 45 of 50 | +651.6, 46 of 50 |
| 200004 | 97,009.1 | +585.0, 44 of 50 | +729.4, 48 of 50 |

### Both demand means −20% (demand means: A 16, B 8)

| Metric | Settled baseline (60 / 24 / 32) | Echelon baseline (120 / 28 / 36) | V2 DQN, 5 seeds |
|---|---|---|---|
| 365-day reward | 69,428 (± 1,476) | 66,376 (± 1,554) | 65,190 ± 963 |
| Fill rate Store A | 99.6% (± 0.2%) | 99.8% (± 0.1%) | 99.9% ± 0.0% |
| Fill rate Store B | 98.8% (± 0.4%) | 99.6% (± 0.2%) | 99.5% ± 0.1% |
| Fill rate overall | 99.3% (± 0.2%) | 99.7% (± 0.1%) | 99.7% ± 0.0% |
| Average stock depot | 13.19 (± 0.54) | 8.47 (± 0.46) | 6.59 ± 2.08 |
| Average stock Store A | 8.52 (± 0.28) | 12.07 (± 0.33) | 12.55 ± 0.09 |
| Average stock Store B | 8.68 (± 0.40) | 12.20 (± 0.43) | 14.28 ± 1.34 |
| Lost sales per year, Store A | 23.9 (± 8.9) | 10.3 (± 5.6) | 8.2 ± 1.5 |
| Lost sales per year, Store B | 36.0 (± 10.7) | 11.5 (± 5.6) | 14.2 ± 1.6 |

Baselines: value (± std over years). V2: mean ± std over the 5 seeds of each seed's value. Fill rates are pooled over years (D30); lost sales are per year.

| Paired, same year | Mean difference per year | Std over years | Std error | Years better |
|---|---|---|---|---|
| V2 − settled | -4,237.6 | 347.6 | 49.2 | 0 of 50 |
| V2 − echelon | -1,186.0 | 256.6 | 36.3 | 0 of 50 |
| Echelon − settled | -3,051.6 | 191.3 | 27.1 | 0 of 50 |

| V2 seed | 365-day reward | vs settled: mean diff, years better | vs echelon: mean diff, years better |
|---|---|---|---|
| 200000 | 64,107.1 | -5,320.9, 0 of 50 | -2,269.3, 0 of 50 |
| 200001 | 64,813.5 | -4,614.5, 0 of 50 | -1,562.9, 0 of 50 |
| 200002 | 66,692.6 | -2,735.4, 0 of 50 | +316.2, 43 of 50 |
| 200003 | 65,433.1 | -3,995.0, 0 of 50 | -943.3, 0 of 50 |
| 200004 | 64,905.8 | -4,522.2, 0 of 50 | -1,470.6, 0 of 50 |

### Both demand means +20% (demand means: A 24, B 12)

| Metric | Settled baseline (60 / 24 / 32) | Echelon baseline (120 / 28 / 36) | V2 DQN, 5 seeds |
|---|---|---|---|
| 365-day reward | 106,899 (± 334) | 110,971 (± 626) | 107,343 ± 162 |
| Fill rate Store A | 83.6% (± 0.8%) | 87.4% (± 0.7%) | 85.6% ± 1.6% |
| Fill rate Store B | 81.5% (± 0.7%) | 86.6% (± 0.7%) | 77.9% ± 3.0% |
| Fill rate overall | 82.9% (± 0.6%) | 87.1% (± 0.6%) | 83.0% ± 0.1% |
| Average stock depot | 1.31 (± 0.14) | 1.20 (± 0.06) | 1.00 ± 0.05 |
| Average stock Store A | 0.96 (± 0.13) | 2.07 (± 0.16) | 1.12 ± 0.17 |
| Average stock Store B | 1.20 (± 0.16) | 2.26 (± 0.23) | 0.90 ± 0.13 |
| Lost sales per year, Store A | 1,438.2 (± 85.6) | 1,100.7 (± 68.2) | 1,260.2 ± 141.0 |
| Lost sales per year, Store B | 814.4 (± 39.3) | 590.5 (± 37.4) | 970.2 ± 130.9 |

Baselines: value (± std over years). V2: mean ± std over the 5 seeds of each seed's value. Fill rates are pooled over years (D30); lost sales are per year.

| Paired, same year | Mean difference per year | Std over years | Std error | Years better |
|---|---|---|---|---|
| V2 − settled | +443.9 | 199.6 | 28.2 | 50 of 50 |
| V2 − echelon | -3,628.5 | 452.3 | 64.0 | 0 of 50 |
| Echelon − settled | +4,072.4 | 474.9 | 67.2 | 50 of 50 |

| V2 seed | 365-day reward | vs settled: mean diff, years better | vs echelon: mean diff, years better |
|---|---|---|---|
| 200000 | 107,286.3 | +387.5, 47 of 50 | -3,685.0, 0 of 50 |
| 200001 | 107,394.3 | +495.4, 50 of 50 | -3,577.0, 0 of 50 |
| 200002 | 107,104.1 | +205.3, 42 of 50 | -3,867.2, 0 of 50 |
| 200003 | 107,384.7 | +485.9, 49 of 50 | -3,586.6, 0 of 50 |
| 200004 | 107,544.5 | +645.7, 50 of 50 | -3,426.8, 0 of 50 |

### Store B demand mean 15 (demand means: A 20, B 15)

| Metric | Settled baseline (60 / 24 / 32) | Echelon baseline (120 / 28 / 36) | V2 DQN, 5 seeds |
|---|---|---|---|
| 365-day reward | 102,799 (± 698) | 105,441 (± 775) | 103,302 ± 616 |
| Fill rate Store A | 94.5% (± 0.6%) | 95.8% (± 0.6%) | 95.7% ± 0.8% |
| Fill rate Store B | 68.6% (± 0.8%) | 73.8% (± 0.8%) | 67.9% ± 1.0% |
| Fill rate overall | 83.4% (± 0.5%) | 86.4% (± 0.5%) | 83.8% ± 0.6% |
| Average stock depot | 2.70 (± 0.23) | 1.63 (± 0.11) | 1.09 ± 0.09 |
| Average stock Store A | 3.49 (± 0.25) | 5.20 (± 0.28) | 4.24 ± 0.38 |
| Average stock Store B | 0.39 (± 0.07) | 0.78 (± 0.10) | 0.44 ± 0.07 |
| Lost sales per year, Store A | 403.1 (± 51.1) | 307.3 (± 44.2) | 314.1 ± 59.7 |
| Lost sales per year, Store B | 1,720.4 (± 64.7) | 1,437.1 (± 59.9) | 1,759.2 ± 52.2 |

Baselines: value (± std over years). V2: mean ± std over the 5 seeds of each seed's value. Fill rates are pooled over years (D30); lost sales are per year.

| Paired, same year | Mean difference per year | Std over years | Std error | Years better |
|---|---|---|---|---|
| V2 − settled | +503.0 | 213.0 | 30.1 | 50 of 50 |
| V2 − echelon | -2,139.0 | 327.3 | 46.3 | 0 of 50 |
| Echelon − settled | +2,641.9 | 332.4 | 47.0 | 50 of 50 |

| V2 seed | 365-day reward | vs settled: mean diff, years better | vs echelon: mean diff, years better |
|---|---|---|---|
| 200000 | 102,912.3 | +112.8, 34 of 50 | -2,529.1, 0 of 50 |
| 200001 | 103,685.4 | +886.0, 50 of 50 | -1,756.0, 0 of 50 |
| 200002 | 102,604.9 | -194.6, 16 of 50 | -2,836.5, 0 of 50 |
| 200003 | 103,163.3 | +363.9, 47 of 50 | -2,278.1, 0 of 50 |
| 200004 | 104,146.2 | +1,346.7, 50 of 50 | -1,295.2, 0 of 50 |
