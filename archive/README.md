# Archive of report-critical results

A permanent copy of the small result files the final report needs. The originals live in `results/`, which is gitignored and exists only on the cluster. The training runs on cluster scratch were lost in a purge (see `notes/status-audit.md`, Part 6). These files were copied on 2026-12-30 from a checksum-verified backup of `results/`. **Nothing here was re-run or regenerated**, except the two one-time evaluations added on 2026-12-30 (`echelon_test/`, `holdout/`), which are new results. Those two folders are also the guards that stop `src.final_eval` from running them again.

- **Models** are not in git. The 5 selected V2 checkpoints and the baseline targets are assets of the GitHub release [`results-v1`](https://github.com/AcarBasaran/restock-rl/releases/tag/results-v1).
- **Changes from the originals:** in text files (`.json`, `.md`, `.csv`), the cluster username in absolute paths was replaced by `$USER`, and node host names were shortened to the node name (e.g. `ai01`). Nothing else was changed, and the plots are byte-identical. Paths inside the files point to where things were on the cluster, so many of them no longer exist.
- **Integrity:** `SHA256SUMS` lists every file. `tests/test_archive.py` checks the list, checks that the final per-year CSVs equal `notes/data/test-years/`, and checks the headline numbers.

| Folder | What | Report use |
|---|---|---|
| `baseline/` | Tuned baseline (60 / 24 / 32) on the 50 test years: per-year CSV and summary. Observation ranges on the tuning years (source of the DQN scaling constants, Q13) | Tables 4–6, Q13 |
| `grid_search/` | D12 grid search on the tuning years: every candidate (`_full.csv`) and the chosen targets (`_best.json`) | Table 2 |
| `dqn_first_run/20261115-070241/` | First DQN run (final models, 5 seeds) on the test years: `comparison.{md,json}`, per-year CSVs, Figures 2–3 (`learning_curves.png`, `test_reward_by_seed.png`), and per seed `run.json` and `monitor.monitor.csv` (learning-curve data) | Table 4, Figures 2–3 |
| `tuning1/20261115-114120/` | Tuning-round summary as first reported: `summary.{md,json}`, Figures 4–5 | Table 5, Figures 4–5 |
| `tuning1/20261123-113951/` | The same summary, re-run with the lost-sales columns (PR #7), plus per run (V0–V3 × 3 seeds) `run.json`, `best_checkpoint.json`, `checkpoint_scores.csv` (every 100k-step checkpoint's tuning-year score) and `monitor.monitor.csv`. The run files are identical to those in the 11-15 folder, so they are stored once | Table 5, Figures 4–5 |
| `tuning1/20261115-114254_test/` | One-time test of V2's 3 selected checkpoints: `test.{md,json}`, per-year CSVs (baseline and 3 seeds) | Tables 6–7 |
| `tuning1/20261115-125536_test_extra_seeds/` | One-time test of the 2 extra V2 seeds and the 5-seed result: `test_all_seeds.{md,json}`, per-year CSVs (seeds 3–4) | Tables 6–8 |
| `echelon_exploration/` | Exploratory echelon rule and step-1 checks, tuning years only (#9, PR #13). Not a team result | Only if Q28 is C |
| `echelon_test/` | **New 2026-12-30.** One-time evaluation of the echelon baseline (120 / 28 / 36, targets chosen on the tuning years) on the 50 test years (D28): per-year CSV, `echelon_test.json` and `comparison_test_years.md`. Only the echelon policy was run; the settled baseline and V2 come from the saved per-year CSVs. Run from `main` at `86dc61d`; `git_commit` in the JSON says `unknown` because git was not on the PATH in that shell | Main table (test years), Step 2 |
| `holdout/` | **New 2026-12-30.** One-time holdout run (D29, plan `notes/q29-plan.md`): settled, echelon and V2's 5 `results-v1` checkpoints on seeds 950000–950049. Per-year CSVs for all 7 policies, `holdout.json` and `holdout.md`. Run from `main` at `86dc61d` | Headline table (D29) |
| `report_figures/` | **New 2026-12-30.** Report figures 1–4, drawn by `python -m src.report_material` from committed data only: V0 vs V1 (reward centering), V0–V3 curves, per-year differences of V2 against both baselines (test and holdout years), and stock, lost sales and profit contributions | Report figures (see `notes/report-material/outline.md`) |
| `behaviour/` | **New, supplementary.** One-time behaviour analysis (plan `notes/plan-behaviour.md`; seeds 960000–960019; run from `main` at `f24c6fb`): per-decision logs for settled, echelon and V2's 5 checkpoints, and `behaviour.json`. The folder blocks a re-run | `notes/report-material/behaviour/` |

**Not here, and lost with scratch:** the run metadata of V2 seeds 200003–4 (`run.json`, all checkpoint scores, learning curve), every non-selected checkpoint, and the SLURM logs. Their selected checkpoints, tuning-year and test-year rewards survive in `tuning1/20261115-125536_test_extra_seeds/test_all_seeds.json` and in the release.
