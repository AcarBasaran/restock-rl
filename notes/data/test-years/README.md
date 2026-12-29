# Per-year test results of the final comparison

These are the per-year results behind the final DQN-vs-baseline comparison in [`notes/tuning-round-1.md`](../../tuning-round-1.md): the tuned baseline and the 5 selected V2 checkpoints, each on the same 50 test years. `results/` is not committed, so these six files are copied here unchanged, so the team can use them without access to the cluster. The rest of `results/` stays uncommitted. Nothing was re-run to make them.

## Files

| File | Policy | Tuning-year reward | Mean over the 50 test years |
|---|---|---|---|
| `baseline_test_years.csv` | Order-up-to baseline, targets 60 / 24 / 32 | 96,525 | 96,614 |
| `dqn_v2_seed_index_0_test_years.csv` | V2, training seed 200000, checkpoint 600k | 97,002 | 97,036 |
| `dqn_v2_seed_index_1_test_years.csv` | V2, training seed 200001, checkpoint 1.0M | 97,061 | 97,181 |
| `dqn_v2_seed_index_2_test_years.csv` | V2, training seed 200002, checkpoint 900k | 97,017 | 97,166 |
| `dqn_v2_seed_index_3_test_years.csv` | V2, training seed 200003, checkpoint 1.4M | 96,942 | 97,029 |
| `dqn_v2_seed_index_4_test_years.csv` | V2, training seed 200004, checkpoint 700k | 97,035 | 97,129 |

Sources:
- the baseline and seeds 0–2: `results/tuning1/20261115-114254_test/`
- seeds 3–4: `results/tuning1/20261115-125536_test_extra_seeds/`

Both were evaluated on 2026-11-15. The V2 runs were trained at commit `bc48e5c`.

## Columns

One row per test year. The rows line up by `seed` across all six files. The same seed means the same customer demand and the same starting stock for every policy, so differences between files in the same row are paired.

| Column | Meaning |
|---|---|
| `seed` | Test-year seed (900000–900049) |
| `days_counted` | Always 365 (no warm-up exclusion, D18) |
| `total_reward` | Undiscounted 365-day profit, the main metric, in true reward units: `revenue − holding_cost` |
| `discounted_reward` | The same year discounted with γ = 0.99 |
| `revenue` | 10 × units sold |
| `holding_cost` | Total holding cost over the year |
| `demand_a`, `demand_b` | Units demanded at Store A and Store B |
| `sales_a`, `sales_b` | Units sold |
| `lost_a`, `lost_b` | Units of demand lost (lost sales) |
| `fill_rate_a`, `fill_rate_b` | Sales ÷ demand per store, between 0 and 1 |
| `fill_rate` | Overall: (sales A + sales B) ÷ (demand A + demand B) |
| `avg_stock_depot`, `avg_stock_a`, `avg_stock_b` | Average end-of-day stock per location |

Loading with numpy (already in `requirements.txt`):

```python
import numpy as np
base = np.genfromtxt("notes/data/test-years/baseline_test_years.csv", delimiter=",", names=True)
dqn = [np.genfromtxt(f"notes/data/test-years/dqn_v2_seed_index_{i}_test_years.csv", delimiter=",", names=True)
       for i in range(5)]
diff = np.mean([d["total_reward"] for d in dqn], axis=0) - base["total_reward"]   # 50 paired differences
```

## Checks

These files reproduce the published numbers. `tests/test_test_year_data.py` checks them.
- V2: 97,108 ± 72 per year (mean ± std over the 5 seed means).
- Baseline: 96,614 (std over years 1,156).
- Mean over seeds minus baseline, per year: +494 (std 316). V2 is better in 47 of 50 years.
- Per seed, V2 is better in 44 to 49 of the 50 years.

## Rules

- These are the test years. Use them only to report the final result. Never use them to choose settings, checkpoints or variants (D18).
- An open question in #8 asks whether the final comparison should use a fresh holdout seed range instead. If the team decides that, the final per-year files will be new ones.
