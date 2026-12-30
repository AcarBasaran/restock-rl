# Plan: robustness to shifted demand (supplementary, fixed before the run)

**Supplementary.** It never changes the headline results (D29 holdout, test years). It runs exactly once; the command refuses a second run. **No retraining and no retuning**: the same 5 V2 checkpoints and the same baseline targets, all chosen under the original demand, are run under shifted demand. **DQN was trained only on the original demand** (Poisson 20 at Store A, 10 at Store B), and the baselines were tuned only on it. If DQN loses under a shift, that's reported as a limitation.

## Seeds
- **Robustness years: seeds 970000–970049** (50 years), written into `configs/default.yaml` as `seeds.robustness` before the run.
- **Never used before** (checked 2026-12-30): no file or commit contains them, and the range is disjoint from every other range (see `notes/plan-behaviour.md`; checked by `tests/test_supplementary.py`).
- **The same 50 seeds are used in every setting.** Each setting's comparison is paired, and the settings differ only in the demand means. The test and holdout years are not used.

## Settings
| Setting | Store A demand mean | Store B demand mean |
|---|---|---|
| Original demand (reference on the new seeds) | 20 | 10 |
| Both demand means −20% | 16 | 8 |
| Both demand means +20% | 24 | 12 |
| Store B demand mean 15 | 20 | 15 |

*Wording clarified on 2026-12-30, after the run: "mean" in this table always meant the Poisson demand mean, as the next line says. Only the labels gained the word "demand"; the settings, seeds and everything else in this plan are unchanged. The original wording is in the git history.*

**Only the Poisson demand means change.** Everything else stays as configured:
- lead times, prices, holding costs and the action grid
- the starting-stock distribution: Poisson with means 30 / 20 / 10 (D6), not rescaled
- the observation scaling constants
- the targets and the checkpoints

## Policies
The settled baseline (60 / 24 / 32), the echelon baseline (120 / 28 / 36), and V2's 5 `results-v1` checkpoints (checked by SHA-256; greedy).

## Metrics
Per setting and policy, in the same format as the main tables (`src/final_eval.py`):
- mean 365-day reward: std over years for the baselines; mean ± std over the 5 seeds for V2
- fill rate per store and overall (pooled)
- average stock per location
- lost sales per store
- paired, same year: V2 − settled, V2 − echelon and echelon − settled (mean, std, standard error, years better)

A summary table lists, per setting: the reward and overall fill rate of each policy, and V2's paired difference against each baseline.

## Outputs
- `archive/robustness/`: per-year CSVs per setting and policy, `robustness.json` and `robustness.md`. Its presence blocks a re-run.
- `notes/report-material/robustness.md`: the summary table, with the caveat above.
- Command, once, from `main`: `python -m src.supplementary robustness --checkpoint-dir <results-v1 files>`, as a SLURM job (about 1,400 policy-years).
