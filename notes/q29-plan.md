# Q29 / D29: holdout evaluation plan (fixed before the run)

This plan was committed before the holdout command was run. It fixes the seeds, the policies and the metrics in advance, so the result can't influence any of them. The run happens **exactly once**; the command refuses a second run.

## Why

The 50 test years (seeds 900000–900049) were used for the first DQN run and then for V2. Nothing was ever selected on them, but the first run's test result was seen before the tuning round was designed (#17). A fresh range that nothing has touched gives a clean final check. D29 (option B, the suggested default) makes it the headline result, with the test years as the second result.

## Seeds

- **Holdout years: seeds 950000–950049** (50 years), written into `configs/default.yaml` as `seeds.holdout` before the run.
- **Never used before**, as checked on 2026-12-30:
  - No source, config, test or script file contains them, now or anywhere in the git history.
  - The ranges in use are sanity 0–4, tuning 100000–100019, DQN training 200000–200004 (the training environment is seeded once and then continues its own random stream), test 900000–900049, and the random sanity policy's own RNG at 7,000,000 + seed.
  - `tests/test_final_eval.py` checks that the holdout range overlaps none of these.
- Each seed gives one 365-day year with its own demand and starting stock, the same for every policy. There is no warm-up exclusion (D18).

## Policies (all fixed before the run; none selected on these years)

| # | Policy | Fixed by | Details |
|---|---|---|---|
| 1 | Settled order-up-to baseline | D8–D12 grid search on the tuning years | Targets depot 60, Store A 24, Store B 32 (`configs/default.yaml`, `baseline:`) |
| 2 | Echelon order-up-to baseline | D28; the same D12 grid search on the tuning years (job 2124228, PR #13) | Targets depot 120, Store A 28, Store B 36 (`configs/echelon_exploration.yaml`, `echelon:`) |
| 3–7 | V2 DQN, 5 selected checkpoints, greedy actions | Best checkpoint per seed on the tuning years (D16, D18) | The `results-v1` release files below, checked by SHA-256 before anything runs. Config `configs/tuning_round_1/v2.yaml` (observation scaling) |

| Training seed | File (release `results-v1`) | SHA-256 |
|---|---|---|
| 200000 | `dqn_v2_seed200000_600000_steps.zip` | `6bf6241a03faf6741f957d287a1cc2cb854b8f36c7048859eb97beac7559818d` |
| 200001 | `dqn_v2_seed200001_1000000_steps.zip` | `94a1df4401b6192a7a18d4682889521569fff3ea55cd173fae529613fc89bb65` |
| 200002 | `dqn_v2_seed200002_900000_steps.zip` | `45712efe4fefda954767dbc5bc00858018db3601cf82b9f1bf279dcfb506c0f2` |
| 200003 | `dqn_v2_seed200003_1400000_steps.zip` | `8cec422ac87ef5716a756e85bc8c16d9c8f0ee9ecf02aaed4ccf715a385e21e4` |
| 200004 | `dqn_v2_seed200004_700000_steps.zip` | `e5e1006451fdf38c3f0678a95f04f13cb373a9a88f914bf9c2de73a98354e98c` |

## Metrics (D19, D27, D30)

- **Per year and policy:** undiscounted 365-day reward, discounted reward (γ = 0.99), revenue, holding cost, demand, sales and lost sales per store, fill rate per store and overall, and average stock per location (measured after shipments leave).
- **Per policy:**
  - mean and std over years of the 365-day reward
  - pooled fill rates (A, B, overall)
  - mean average stock (depot, A, B)
  - mean lost sales per year (A, B)
  - for V2: the mean ± std over the 5 seeds of each seed's 50-year value
- **Paired, same year:** V2 (mean over the 5 seeds) − settled, V2 − echelon, and echelon − settled. For each pair: the mean difference per year, std over years, standard error (std / √50), and the number of years the first one is better. Also, per V2 seed: its mean difference against each baseline and its number of better years.
- **No formal significance test** (D27, option B).

## Procedure

1. Merge this plan, the `seeds.holdout` range and `src/final_eval.py` into `main`.
2. Download the 5 checkpoints from the release, verify their checksums, and run once from `main`:
   `python -m src.final_eval holdout --checkpoint-dir <folder with the release files>`
   This is evaluation only, about a minute on the login node (D22).
3. The command:
   - refuses to run if `archive/holdout/` already exists, if any checkpoint is missing or its hash differs, or if the holdout range overlaps another range
   - prints nothing about results until everything has been evaluated
   - writes the per-year CSVs, `holdout.json` and `holdout.md` into `archive/holdout/`, and records the commit it ran from
4. Commit `archive/holdout/` through a PR. From then on the folder's presence blocks any re-run, in every clone.
5. The numbers are reported as they come out, whatever they are. They are never used to change a policy, a target, a checkpoint or a setting.

If the run crashes before it writes anything, no result has been seen, so it may be started again after a fix. A run that has written its results is never repeated.

## Not part of this plan

The echelon baseline's single evaluation on the **test years** (D28) is a separate one-time command, `python -m src.final_eval echelon-test`. It runs only the echelon policy there; the settled baseline and V2 already used the test years once and are not re-evaluated.
