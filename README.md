# restock-rl
DQN vs. a tuned order-up-to policy for inventory control in a depot + two-store chain with lost sales and different lead times.

## Summary

- **Question:** can DQN beat a simple, properly tuned order-up-to policy in a depot + two-store system where the stores differ in demand (Poisson 20 vs 10 per day) and delivery time (1 vs 3 days)?
- **Setup:** a Gymnasium simulator (405 discrete actions, lost sales, 365-day years, γ = 0.99). The baselines are the settled order-up-to rule, tuned by a full grid search on 20 tuning years, and an echelon order-up-to rule tuned the same way. Against them: Stable-Baselines3 DQN with 5 training seeds, with checkpoints and variants selected only on the tuning years.
- **Answer: yes, slightly.**
  - The first, untuned DQN failed clearly. After one tuning round fixed in advance, reward centering made training stable.
  - The selected variant (V2) beats both baselines on the fresh holdout years (the headline) and on the test years, by about 0.4–0.5% of profit, in 47–50 of 50 years.
  - It wins by running the depot as a steady pass-through and letting the proportional split send stock to the stores, coordinating the two stores (`notes/report-material/behaviour/`).
- **Caveat** (supplementary, reported in the limitations): the edge is specific to the demand DQN was trained on. With no retraining, it loses to at least one baseline when both stores' demand means shift by ±20%, or when Store B's demand mean rises from 10 to 15 per day. Lead times are unchanged in every setting (`notes/report-material/robustness.md`).

## Final results

True reward: undiscounted profit per 365-day year. Baselines show the mean over years; V2 shows the mean ± std over its 5 seeds. Paired differences use the same years.

| 50 years | Settled baseline (60/24/32) | Echelon baseline (120/28/36) | V2 DQN (5 seeds) | V2 − settled, per year | V2 − echelon, per year |
|---|---|---|---|---|---|
| **Holdout years 950000–950049 (headline, D29)** | 96,423 | 96,166 | **96,852 ± 48** | **+429** (47 of 50 years; 95% CI [+344, +510]) | +686 (49 of 50) |
| Test years 900000–900049 | 96,614 | 96,415 | 97,108 ± 72 | +494 (47 of 50; 95% CI [+406, +582]) | +693 (50 of 50) |
| First, untuned DQN run (test years) | 96,614 | — | 67,764 ± 21,110 | −28,850 (0 of 50) | — |

- **Test-year fill rate overall:** settled 94.6%, echelon 96.5%, V2 95.4%.
- **Average end-of-day stock** at the depot / Store A / Store B: settled 4.2 / 4.0 / 3.8, echelon 2.4 / 5.9 / 5.8, V2 1.5 / 4.8 / 4.8.
- **Sources:** every number the report quotes is in [`notes/report-material/facts-sheet.md`](notes/report-material/facts-sheet.md), with its source file. The tables are in [`notes/report-material/tables/`](notes/report-material/tables/) and the figures in [`archive/report_figures/`](archive/report_figures/).
- **Releases:** [`results-v1`](https://github.com/AcarBasaran/restock-rl/releases/tag/results-v1) (the trained checkpoints and baseline targets) and [`results-v2`](https://github.com/AcarBasaran/restock-rl/releases/tag/results-v2) (the echelon targets, final evaluations and figures).

## Repository map

```
configs/default.yaml        every number: demand, lead times, costs, actions, seed ranges, grid, DQN settings
configs/tuning_round_1/     variants V0–V3 (each lists only its change)
configs/echelon_exploration.yaml   echelon grid and tuned targets (D28)
src/env.py                  Gymnasium environment (CLAUDE.md Section 2, D1–D7, D26)
src/evaluate.py             same-demand evaluation and metrics; sanity policies
src/baseline.py             settled order-up-to policy (D8–D11) and grid search (D12)
src/echelon_baseline.py     echelon order-up-to policy (D28) and its grid search (tuning years only)
src/train_dqn.py            SB3 DQN: scaling and reward-centering wrappers, training, checkpoint scoring
src/compare.py              first-run evaluation and plots
src/tuning.py               tuning round 1: summary, selection on the tuning years, one-time test evaluations
src/final_eval.py           one-time echelon test-year and holdout evaluations; tuning-year re-scoring
src/supplementary.py        supplementary behaviour analysis and demand-shift robustness check
src/paired_stats.py         paired t-test, Wilcoxon signed-rank, bootstrap CI (numpy only)
src/report_material.py      report tables, figures and facts sheet, from committed data only
scripts/                    SLURM job scripts (training)
tests/                      pytest suite
notes/                      results records, decision log, plans, overnight reports; start at notes/README.md
notes/report-material/      everything for the report and presentation
archive/                    permanent, checksummed copies of all results (models are in the releases)
```


## How to run

**Setup** (once). Needs Python 3.12 or newer (D21), so that everyone installs the same pinned NumPy and gets identical random demand. On the VALAR login node the system `python3` is 3.6, so use the Anaconda module's Python (3.13):

```bash
module load anaconda3/2025.06        # VALAR only; elsewhere use Python >= 3.12
python -m venv .venv
.venv/bin/python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU build
.venv/bin/python -m pip install -r requirements.txt
```

On VALAR, `/home` has a tight quota, so the venv can live on `/scratch` with a symlink: create it with `python -m venv /scratch/$USER/restock-rl/venv`, then `ln -s /scratch/$USER/restock-rl/venv .venv`.

**Tests:**

```bash
.venv/bin/python -m pytest
```

**Sanity check** (random and do-nothing policies on the sanity seeds):

```bash
.venv/bin/python -m src.evaluate
```

**Baseline grid search** (D12, on the tuning seeds; results go to `results/grid_search/`, which is not committed):

```bash
.venv/bin/python -m src.baseline time                      # runtime estimate
.venv/bin/python -m src.baseline grid-search --workers 4   # full grid
.venv/bin/python -m src.baseline grid-search --coarse 2    # coarse pass, then fine pass
```

**Baseline on the test years** (tuned targets from the config, 50 test years). *Already run once (2026-11-15); the result is in `archive/baseline/` and `notes/data/test-years/`. Don't re-run it for the report: that would be another use of the test years (D18). To check reproducibility, use "Reproducing the reported results" below, which uses the tuning years only.*

```bash
.venv/bin/python -m src.baseline evaluate --seeds test
.venv/bin/python -m src.baseline obs-ranges            # observation ranges used for the DQN scaling
```

**DQN smoke run** (light work, allowed on the login node; about 1 minute):

```bash
.venv/bin/python -m src.train_dqn --seed 200000 --timesteps 40000 --out-dir /scratch/$USER/restock-rl/smoke
```

**DQN training** (D22: only as SLURM jobs, never on the login node). One job per training seed, 2M steps each; outputs go to `/scratch/$USER/restock-rl/runs/dqn/seed_index_<i>/` and logs to `/scratch/$USER/restock-rl/slurm/`. **Scratch is purged automatically:** copy anything you need again into `archive/` (small files) or a GitHub release (models) as soon as the job ends.

```bash
mkdir -p /scratch/$USER/restock-rl/slurm
sbatch --array=0 --time=00:15:00 --export=ALL,TIMESTEPS=50000,RUN_NAME=timing scripts/train_dqn.slurm   # timing job
sbatch scripts/train_dqn.slurm                                                                           # all 5 seeds
squeue -u $USER
```

The script uses account/partition `ai` with 2 CPUs and no GPU; see the comment at its top and `notes/open-questions.md` before changing it.

**Evaluation and comparison** (greedy DQN vs the tuned baseline on the same 50 test years, plus learning-curve plots; light, runs on the login node in under a minute). *This was the first run's one-time test evaluation (2026-11-15; results in `archive/dqn_first_run/`); its training runs no longer exist. Don't re-run it on the test years.*

```bash
.venv/bin/python -m src.compare --runs-dir /scratch/$USER/restock-rl/runs/dqn
```

Results land in `results/dqn/<timestamp>/` (not committed): `comparison.md`, `comparison.json`, per-year CSVs, `learning_curves.png`, `test_reward_by_seed.png`, and copies of each final model.

**Tuning round 1** (D16, D18, D20). The variants V0–V3 are config files in `configs/tuning_round_1/`; each lists only what it changes relative to the previous one. Each SLURM task trains one seed, saves a checkpoint every 100k steps, and then scores every checkpoint greedily on the tuning years (`checkpoint_scores.csv`, `best_checkpoint.json` in the run folder):

```bash
for v in v0 v1 v2 v3; do
  sbatch --array=0-2 --job-name=restock-t1-$v \
         --export=ALL,CONFIG=configs/tuning_round_1/$v.yaml,RUN_NAME=tuning1/$v scripts/train_dqn.slurm
done
# when all 12 runs are done (login node, under a minute):
.venv/bin/python -m src.tuning summarize --round-dir /scratch/$USER/restock-rl/runs/tuning1
# then, once only: the selected variant's best checkpoints on the 50 test years
.venv/bin/python -m src.tuning test --round-dir /scratch/$USER/restock-rl/runs/tuning1
```

`summarize` selects the variant from the tuning-year scores alone. `test` re-derives that selection itself (it has no option to pick a variant) and refuses to run a second time. Outputs go to `results/tuning1/` (not committed). *Both one-time test commands (`test`, `test-extra-seeds`) were run on 2026-11-15; their results are in `archive/tuning1/*_test*/`. Their refusal markers were lost with scratch, so the guard no longer protects them: don't run them again.*

**Extra seeds for the selected variant** (D18: 5 seeds in total). Seeds 200003 and 200004 of V2 are trained as one packed job from a checkout pinned at the round's commit. Each run picks its best checkpoint on the tuning years by the same rule. The checkpoints are then tested once and reported together with the first 3 seeds:

```bash
git worktree add --detach /scratch/$USER/restock-rl/code-bc48e5c bc48e5c   # the round's commit
sbatch --job-name=restock-v2-seeds34 --cpus-per-task=2 --mem=4G \
       --export=ALL,CODE=/scratch/$USER/restock-rl/code-bc48e5c,CONFIG=configs/tuning_round_1/v2.yaml,RUN_NAME=tuning1_v2_extra,SEED_INDICES="3 4" \
       scripts/train_dqn_packed.slurm
# when done (login node, under a minute; refuses to run twice):
.venv/bin/python -m src.tuning test-extra-seeds --round-dir /scratch/$USER/restock-rl/runs/tuning1 \
       --extra-dir /scratch/$USER/restock-rl/runs/tuning1_v2_extra
```

**Final one-time evaluations** (D28, D29). Each command writes its results into `archive/` and refuses to run again once that folder exists. None of them selects anything:

```bash
.venv/bin/python -m src.final_eval echelon-test     # echelon baseline on the 50 test years (only the echelon policy runs)
.venv/bin/python -m src.final_eval holdout --checkpoint-dir <folder with the results-v1 checkpoints>   # plan: notes/q29-plan.md
.venv/bin/python -m src.final_eval score-tuning <results-v1 checkpoint files>   # re-score on the tuning years, compare with archive/
```

**Per-year test results.** Because `results/` is not committed, the per-year results of the final comparison are copied into [`notes/data/test-years/`](notes/data/test-years/): one CSV for the baseline and one for each of the 5 V2 seeds, 50 test years each. That folder's README explains the columns and lists the checks.

**Results archive.** [`archive/`](archive/) holds a permanent copy of the other report-critical files from `results/`: summaries, per-year CSVs, run metadata, learning-curve data and plots. The 5 selected V2 checkpoints and the baseline targets are assets of the GitHub release [`results-v1`](https://github.com/AcarBasaran/restock-rl/releases/tag/results-v1). Cluster scratch is purged automatically, so nothing that is needed again should live only there.

All numbers (demand, delivery times, costs, action grids, seed ranges, grid ranges, DQN hyperparameters) are in `configs/default.yaml`.

## Reproducing the reported results

Everything below uses the tuning years only. The test years and the holdout years were used once, and their results are committed in `notes/data/test-years/` and `archive/`. Don't re-run those evaluations: `src.final_eval` refuses, and `src.tuning test` would be a second use of the test years.

1. **Set up and run the tests** as in "How to run" above.
2. **Baseline targets.** Re-run the D12 grid search on the 20 tuning years. It takes about 3 minutes on 4 cores; on VALAR, submit it as a SLURM job (D22):
   ```bash
   .venv/bin/python -m src.baseline grid-search --workers 4
   ```
   The new `results/grid_search/<time>_best.json` should show depot 60, Store A 24, Store B 32, with a mean reward of 96,524.7, the same as `archive/grid_search/20261115-052007_best.json`.
3. **The trained DQN models.** Download V2's 5 selected checkpoints from the release; no GitHub login is needed. Check them and re-score them on the tuning years:
   ```bash
   mkdir -p release-assets
   for f in dqn_v2_seed200000_600000_steps.zip dqn_v2_seed200001_1000000_steps.zip dqn_v2_seed200002_900000_steps.zip \
            dqn_v2_seed200003_1400000_steps.zip dqn_v2_seed200004_700000_steps.zip SHA256SUMS.txt; do
     curl -sSL -o release-assets/$f https://github.com/AcarBasaran/restock-rl/releases/download/results-v1/$f
   done
   (cd release-assets && grep zip SHA256SUMS.txt | sha256sum -c)
   .venv/bin/python -m src.final_eval score-tuning release-assets/dqn_v2_*.zip
   ```
   Every line should say `match`: 97,002.00 / 97,061.05 / 97,017.40 / 96,941.60 / 97,035.30, the archived tuning-year scores. `release-assets/` is gitignored.
4. **Tables and figures** come from the committed data only; see `notes/report-material/`.
5. **Retraining from scratch** uses the tuning-round and extra-seed commands above. Training is bit-identical only on the same node type as the original runs (recorded as `host` in each archived `run.json`). On other hardware, expect small differences in the learned policies.

## Design decisions beyond the proposal

These decisions were made during planning and are not in the proposal. If you disagree, comment on the related GitHub issue.

### Environment

- An order placed at the end of a day arrives at the start of the day one delivery time later: 2 days for the depot, 1 day for Store A, 3 days for Store B. Example: a shipment to Store A placed Monday at closing arrives Tuesday morning, before the first customers. [D1]
- When the depot can't cover both requested shipments, its stock is split in proportion to the requests, each store's share is rounded down, and leftover units stay in the depot for the next day. Example: the depot has 13 units and the agent asks for 16 for Store A and 8 for Store B, so Store A gets 8 (from 8.67), Store B gets 4 (from 4.33), and 1 unit stays in the depot. [D4]
- The end-of-day holding cost is charged after shipments have left the depot, and units on the road are not charged. [D3]
- Each year starts with random stock drawn from a Poisson distribution whose mean is one day's demand (depot 30, Store A 20, Store B 10), with nothing in transit. [D6]
- Units sent to a store are removed from depot stock as soon as the shipping decision is made, not when they arrive. [D2]
- The supplier has unlimited stock and always delivers full orders on time. [D7]
- Stock can grow without a cap, and how stock values are scaled or clipped for the neural network will be decided with the DQN setup. [D5]
- The simulator follows the standard Gymnasium environment API. [D13]

### Baseline

- The depot orders up to its target counting only its own stock (after today's shipments to the stores have left) plus supplier orders on the way, not store stock, to keep the baseline simple. [D8]
- Each store is topped up to its own target, counting its shelf stock plus shipments on the way. Example: target 40, 15 on the shelf and nothing on the way means a shipment of 25, which the truck-size rounding below turns into 24. [D9]
- Like DQN's actions, baseline quantities are rounded to the nearest truck size: depot orders in multiples of 10 (max 40, big trucks from the supplier) and store shipments in multiples of 4 (max 32, small trucks from the depot), with ties rounded up (6 → 8, 25 → 30) because shipping slightly more is the safer side. [D10]
- The three targets are tuned by grid search (store targets 20–80 in steps of 4, depot target 30–200 in steps of 10, about 20 simulated years per combination on tuning seeds separate from the test seeds), widening any range whose best value lands on its edge, allowing a coarse pass then a finer pass around the best values if the full grid is too slow, and reporting the chosen targets. [D12]
- When the depot is short, the baseline gets the same round-down proportional split as DQN, applied automatically by the environment. [D11]

### DQN and evaluation

These were decided by Acar as provisional choices; the team can object. No teammate replied after 30 November, so on 30 December the remaining open items were closed with their suggested defaults ("no team objection").

- The learning method is Stable-Baselines3's DQN, trained directly on the Gymnasium environment. [D13]
- Both methods are tested on the same 50 test years (seeds from the test range in the config), DQN with 5 training seeds, and every day of the year counts (no warm-up exclusion). [D18]
- One environment step starts at the end-of-day decision and ends at the next decision, so a step's reward is the next day's sales minus today's holding cost, and the year starts at the day-0 decision before any demand. [D26]
- Results are reported as undiscounted 365-day profit, fill rate per store and overall, average stock per location, and lost sales per store. [D19]
- DQN picks one of the 405 order/shipment combinations directly, with no actions blocked. [D14]
- Each training seed gets 2 million steps (about 5,500 simulated years) in the first run. [D15]
- DQN uses Stable-Baselines3's default settings with a two-layer network of 256 units each and a discount factor of 0.99, and each observation value is divided by a fixed constant from the config (chosen from the stock levels seen in baseline runs) without changing the simulation itself. [D16]
- Rewards are divided by 100 during training only, and every reported number is in true reward units. [D17]
- Because the first DQN run fell well short of the baseline, one focused tuning round came first, with a plan to shrink the problem if tuned DQN stayed clearly below the baseline. It didn't: tuned DQN is above the baseline, so no reduction was used, and the report says the fallback was not triggered. [D20]
- Tuning round 1 is a fixed set of four variants decided in advance, each trained with 3 seeds for 2 million steps. V0 is the current setup. V1 adds reward centering: a fixed number, the baseline's average daily reward, is subtracted from every training reward before the /100 scaling. V2 is V1 plus a lower learning rate (5e-5), less frequent target updates (every 20,000 steps) and bigger batches (128). V3 is V2 plus slower exploration decay (over 30% of training instead of 10%). Every 100,000 steps a snapshot is saved and scored on the tuning years, and the best snapshot per seed is kept. [D16]
- DQN may pick its snapshots and settings on the tuning years (the same years the baseline's grid search used). The test years are used once, at the end, for the chosen setup only. [D18]
- The chosen setup from tuning round 1 (V2) is trained with 5 seeds in total, as D18 requires: 2 extra seeds were added with the identical code and settings, each seed's best snapshot is picked on the tuning years, and the final comparison is the average over all 5 seeds. [D18]
- All training runs as batch jobs on the VALAR cluster, never on the login node, which is only used for tests, short smoke runs and evaluation. [D22]
- The DQN-vs-baseline difference is reported as mean ± std across the 5 seeds, plus the paired per-year difference (DQN averaged over seeds minus the baseline, same year) and the number of years DQN is better. The main text has no formal significance test; the paired t-tests, Wilcoxon tests and bootstrap CIs computed afterwards from the saved results go in an appendix only (`notes/report-material/statistics.md`). [D27]
- The settled baseline stays the main comparison, and the report discusses its limits. A second baseline is shown next to it: an echelon order-up-to policy whose depot also counts store stock and shipments to the stores, tuned by the same grid search on the tuning years and evaluated once on the test years. [D28]
- A fresh range of 50 holdout years (seeds 950000–950049), never used for anything else, is evaluated exactly once for both baselines and V2's 5 checkpoints. It is the headline result, and the 50 test years are a second result. The plan is in `notes/q29-plan.md`. [D29]
- The supplementary demand-shift check (only the demand means change; lead times stay the same) is reported plainly in the limitations, with one sentence in the conclusion. The headline is unchanged. [D31]
- Small implementation details are kept as implemented: average stock is measured after shipments leave, fill rates are pooled over years, the grid search maximizes undiscounted reward over 20 separate tuning years, the training seeds are 200000–200004, the observation scaling constants are the baseline's maxima on the tuning years rounded up to a multiple of 10, and tuning round 1 used seeds 200000–200002 for every variant. [D30]

### Setup

- The repository follows the layout and conventions proposed in CLAUDE.md Sections 5–6 (`configs/`, `src/`, `tests/`, one config file for all numbers, environment tests first, one feature branch per task) as a starting point that teammates can still object to. [D25]
- Logging is CSV only: SB3's Monitor CSV, the per-checkpoint tuning scores and a `run.json` per run. TensorBoard is installed but was never used. [D23]
- Module ownership was never assigned: Acar implemented the code, and teammates reviewed through pull requests and issue votes. [D24]
- Code runs in a Python virtual environment in `.venv` with packages from `requirements.txt`, built from Python 3.12 or newer so every teammate can install the pinned NumPy and gets identical random draws (on the VALAR login node: the `anaconda3/2025.06` module's Python 3.13.9, since the system `python3` is 3.6). [D21]
