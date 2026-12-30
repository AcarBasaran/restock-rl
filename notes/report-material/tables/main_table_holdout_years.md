### Main table, holdout years (950000–950049; headline, D29): settled vs echelon vs V2

| Metric | Settled baseline (60 / 24 / 32) | Echelon baseline (120 / 28 / 36) | V2 DQN, 5 seeds |
|---|---|---|---|
| 365-day reward | 96,423 (± 1,067) | 96,166 (± 1,221) | 96,852 ± 48 |
| Fill rate Store A | 95.7% (± 0.5%) | 96.8% (± 0.4%) | 96.5% ± 0.5% |
| Fill rate Store B | 92.9% (± 0.9%) | 96.0% (± 0.8%) | 93.4% ± 0.6% |
| Fill rate overall | 94.7% (± 0.5%) | 96.6% (± 0.4%) | 95.5% ± 0.5% |
| Average stock depot | 4.24 (± 0.34) | 2.40 (± 0.19) | 1.48 ± 0.29 |
| Average stock Store A | 3.97 (± 0.26) | 5.94 (± 0.32) | 4.88 ± 0.38 |
| Average stock Store B | 3.91 (± 0.37) | 5.95 (± 0.42) | 4.92 ± 0.33 |
| Lost sales per year, Store A | 317.9 (± 42.0) | 233.3 (± 31.8) | 255.3 ± 40.2 |
| Lost sales per year, Store B | 259.1 (± 36.3) | 144.0 (± 29.9) | 239.7 ± 20.4 |

Baselines: value (± std over years). V2: mean ± std over the 5 seeds of each seed's value. Fill rates are pooled over years (D30); lost sales are per year.

| Paired, same year | Mean difference per year | Std over years | Std error | Years better |
|---|---|---|---|---|
| V2 − settled | +428.6 | 303.7 | 43.0 | 47 of 50 |
| V2 − echelon | +685.7 | 257.3 | 36.4 | 49 of 50 |
| Echelon − settled | -257.1 | 357.3 | 50.5 | 13 of 50 |

| V2 seed | 365-day reward | vs settled: mean diff, years better | vs echelon: mean diff, years better |
|---|---|---|---|
| 200000 | 96,853.7 | +430.7, 45 of 50 | +687.8, 48 of 50 |
| 200001 | 96,908.6 | +485.6, 46 of 50 | +742.7, 50 of 50 |
| 200002 | 96,879.6 | +456.6, 46 of 50 | +713.7, 49 of 50 |
| 200003 | 96,783.0 | +360.0, 42 of 50 | +617.1, 49 of 50 |
| 200004 | 96,833.1 | +410.1, 41 of 50 | +667.2, 50 of 50 |
