### First DQN run (V0 settings, final models) on the 50 test years

| Metric | DQN, mean ± std over 5 seeds | Settled baseline |
|---|---|---|
| 365-day reward | 67,764 ± 21,110 | 96,614 |
| Fill rate Store A | 69.3% ± 28.9% | 95.6% |
| Fill rate Store B | 81.1% ± 29.0% | 92.7% |
| Fill rate overall | 73.3% ± 27.2% | 94.6% |
| Average stock depot | 3.80 ± 4.73 | 4.21 |
| Average stock Store A | 3.92 ± 3.81 | 3.96 |
| Average stock Store B | 11.47 ± 11.83 | 3.81 |
| Lost sales per year, Store A | 2,243.5 ± 2,115.5 | 323.2 |
| Lost sales per year, Store B | 691.0 ± 1,061.8 | 266.9 |

Paired: -28,850 per year, DQN better in 0 of 50 years. Source: `archive/dqn_first_run/20261115-070241/comparison.json`.
