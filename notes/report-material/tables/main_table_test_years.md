### Main table, test years (900000–900049): settled vs echelon vs V2

| Metric | Settled baseline (60 / 24 / 32) | Echelon baseline (120 / 28 / 36) | V2 DQN, 5 seeds |
|---|---|---|---|
| 365-day reward | 96,614 (± 1,156) | 96,415 (± 1,275) | 97,108 ± 72 |
| Fill rate Store A | 95.6% (± 0.6%) | 96.8% (± 0.5%) | 96.5% ± 0.6% |
| Fill rate Store B | 92.7% (± 0.9%) | 95.9% (± 0.7%) | 93.2% ± 0.6% |
| Fill rate overall | 94.6% (± 0.5%) | 96.5% (± 0.4%) | 95.4% ± 0.5% |
| Average stock depot | 4.21 (± 0.39) | 2.38 (± 0.22) | 1.46 ± 0.27 |
| Average stock Store A | 3.96 (± 0.28) | 5.90 (± 0.33) | 4.83 ± 0.39 |
| Average stock Store B | 3.81 (± 0.35) | 5.84 (± 0.43) | 4.79 ± 0.35 |
| Lost sales per year, Store A | 323.2 (± 45.0) | 236.6 (± 38.9) | 256.8 ± 42.2 |
| Lost sales per year, Store B | 266.9 (± 38.5) | 150.4 (± 29.0) | 249.9 ± 22.2 |

Baselines: value (± std over years). V2: mean ± std over the 5 seeds of each seed's value. Fill rates are pooled over years (D30); lost sales are per year.

| Paired, same year | Mean difference per year | Std over years | Std error | Years better |
|---|---|---|---|---|
| V2 − settled | +494.1 | 315.9 | 44.7 | 47 of 50 |
| V2 − echelon | +693.2 | 301.2 | 42.6 | 50 of 50 |
| Echelon − settled | -199.0 | 375.6 | 53.1 | 16 of 50 |

| V2 seed | 365-day reward | vs settled: mean diff, years better | vs echelon: mean diff, years better |
|---|---|---|---|
| 200000 | 97,036.3 | +422.2, 44 of 50 | +621.2, 48 of 50 |
| 200001 | 97,181.5 | +567.3, 49 of 50 | +766.4, 50 of 50 |
| 200002 | 97,166.1 | +552.0, 47 of 50 | +751.0, 49 of 50 |
| 200003 | 97,028.9 | +414.7, 44 of 50 | +613.8, 47 of 50 |
| 200004 | 97,128.6 | +514.5, 46 of 50 | +713.5, 48 of 50 |
