# Overnight report 4: audit, merges, results archive (2026-12-30)

Unattended night. Pre-approved: finish the audit; merge #14 → #15 → #11 → #13 → audit PR; archive the report-critical files and create a release; rebuild lost data only within strict limits; check storage. The settled spec and every DECIDED item are unchanged. No issue was closed. Nothing was evaluated on the test years.

## In short

- **All 6 PRs are merged** (the 5 planned plus the archive PR), in order, each rebased on the latest `main` and tested first. `main` is now `764f63b` and **132 tests pass**.
- **The report-critical results are permanent now:** `archive/` in the repo (98 files, 5.6 MB) plus the GitHub release **`results-v1`** (the 5 selected V2 checkpoints and the baseline targets). Both were checked against checksums.
- **Nothing was rebuilt.** Everything the report needs survived. The learning-curve data for V0–V3 that the rebuild was meant for is intact and now archived.
- **The home quota is personal.** Your home folder holds 1.01 TiB against a 750 GiB hard limit, and writes still succeed. There's no project space for you on the cluster.

## 1. Merged PRs

The table runs in merge order. Each PR went through the same steps: rebase on the latest `main`, run the full test suite on the login node with the rebuilt venv, force-push the PR branch with lease, merge (merge commit), then post the comment. All six showed MERGEABLE / CLEAN on GitHub before merging.

| PR | What | Type | Rebased head | Tests | Merge commit | Comment |
|---|---|---|---|---|---|---|
| #14 | D19 option B text in CLAUDE.md and README | Docs | `def2d89` | 87 passed | `b282554` | "Merged: no review comments since 30 Nov." |
| #15 | Per-year test CSVs in `notes/data/test-years/` + test | Docs + data + test | `2e013bb` | 101 passed | `54c37e1` | same |
| #11 | `notes/open-questions.md` status table | Docs | `3fbdd59` | 101 passed | `3622b65` | same |
| #13 | Echelon exploration (#9): `src/echelon_baseline.py`, config, tests, notes | Code | `5182959` | 122 passed | `6f80f23` | same |
| #19 | `notes/status-audit.md` (this night's audit) | Docs | `720531a` | 122 passed | `f6c712f` | same |
| #20 | `archive/` + `tests/test_archive.py` + README paragraph | Data + test | `fcdf736` | 132 passed | `764f63b` | "Merged: tests passed (132); archive of report-critical results, pre-approved for tonight." |

- **The main ruleset** requires a PR but 0 approvals, so it didn't block anything.
- **Before merging:** a fresh-clone check (SLURM job 2429959) passed on every open branch, and a trial merge of all four open PRs in this order had no conflicts.
- **PR #20's comment** uses different wording: it was opened tonight, so "no review comments since 30 Nov" would have been misleading.
- **Script problems, none of which reached GitHub or `main`:**
  - My helper script's logging (`tee /dev/stderr`) truncated its own log for #14, #15 and #11. The test gate still worked, and the counts above were checked separately.
  - A heredoc mistake made the first #13 attempt stop at the test step. Nothing was pushed. I reset my local copy of the branch and ran it again.
- The PR branches were not deleted.

## 2. What's archived

**In the repo, under `archive/`.** It holds 98 data files (5.6 MB), copied from a checksum-verified backup of `results/`. `archive/README.md` maps each file to its table or figure in the report.

| Folder | Contents |
|---|---|
| `baseline/` | Baseline on the test years (per-year CSV, summary); observation ranges on the tuning years (Q13) |
| `grid_search/` | Full D12 grid (4,608 candidates) and the chosen targets 60 / 24 / 32 |
| `dqn_first_run/20261115-070241/` | First-run comparison, per-year CSVs, Figures 2–3, per-seed `run.json` and learning-curve data |
| `tuning1/20261115-114120/`, `tuning1/20261123-113951/` | Tuning-round summaries (the second has lost sales), Figures 4–5, and per run (V0–V3 × 3 seeds) `run.json`, `best_checkpoint.json`, `checkpoint_scores.csv` and learning-curve data |
| `tuning1/20261115-114254_test/`, `tuning1/20261115-125536_test_extra_seeds/` | The two one-time test evaluations: summaries and per-year CSVs |
| `echelon_exploration/` | Exploratory echelon results (#9), tuning years only |

- **Changes from the originals:** in 20 JSON files, the cluster username in paths became `$USER` and host names were shortened to node names. The other 78 files are byte-identical.
- **Tests:** `tests/test_archive.py` (10 tests) checks `SHA256SUMS`, that the final per-year CSVs equal `notes/data/test-years/`, the headline numbers and the scrubbing.
- **README:** a "Results archive" paragraph next to the per-year paragraph.

**In the GitHub release `results-v1`** (tag on `764f63b`, public like the repo):

| Asset | What it is |
|---|---|
| `dqn_v2_seed200000_600000_steps.zip` | V2 checkpoint, seed 200000, step 600k (tuning 97,002.0; test 97,036.3) |
| `dqn_v2_seed200001_1000000_steps.zip` | seed 200001, step 1.0M (97,061.1; 97,181.5) |
| `dqn_v2_seed200002_900000_steps.zip` | seed 200002, step 900k (97,017.4; 97,166.1) |
| `dqn_v2_seed200003_1400000_steps.zip` | seed 200003, step 1.4M (96,941.6; 97,028.9) |
| `dqn_v2_seed200004_700000_steps.zip` | seed 200004, step 700k (97,035.3; 97,128.6) |
| `baseline_targets.json` | Targets 60 / 24 / 32, how they were selected, tuning- and test-year results |
| `SHA256SUMS.txt` | Checksums |

- **Integrity:** each checkpoint is byte-identical to the one used for the reported test results. I downloaded every asset again and it matched its checksum.
- **Loading:** all 5 load with SB3 2.9.2 and show V2's settings (learning rate 5e-5, batch 128, 6 inputs, 405 actions). Nothing was evaluated.

**Backup on the cluster:** the whole `results/` (156 files, 34 MB) is in a folder in the home directory, outside the repo, with a checksum list. Every file was verified.

## 3. Rebuilt data

**Nothing was rebuilt, because nothing qualified.** The rule was: rebuild only what is lost, needed for the report and cheap.

- **The learning-curve data for V0–V3 (including V2) was never lost.** Every round run's monitor CSV, checkpoint scores and metadata survived in `results/tuning1/*/runs/`. They are now in `archive/`.
- **Seeds 200003–4's metadata** (`run.json`, all checkpoint scores, learning curve) is lost, and rebuilding it would be cheap: one ~50-minute job. But no planned table or figure uses it. Their selected checkpoints, tuning rewards and test rewards survive. So I left it as a question (Q-B below).
- **The only rebuild was tooling:** the venv, as SLURM job **2430037** (ai04, 1 h 7 min). It sits back at `/scratch/$USER/restock-rl/venv`, so the repo's `.venv` symlink works again. It can always be rebuilt from the README.

**Jobs tonight:**

| Job | What | Node | State | Elapsed |
|---|---|---|---|---|
| 2429959 | Fresh GitHub clone, README install, `pip check`, pytest on all 5 open branches | ai01 | COMPLETED | 1:11:58 |
| 2430037 | Rebuild the project venv on scratch | ai04 | COMPLETED | 1:06:48 |

The login node ran the per-PR test runs (about 1 min each), the archive build, and the checkpoint load check. No training ran anywhere.

## 4. What's permanently lost

These were deleted with `/scratch/$USER/restock-rl/`, most likely by the cluster's scratch purge, some time between 2026-12-05 and 2026-12-28.

| Lost | Effect | Could it come back? |
|---|---|---|
| Every checkpoint except the 5 selected V2 ones: 20 per run for V0, V1 and V3, 19 per V2 run (14 runs), and the first run's 500k / 1M / 1.5M checkpoints | None for the report: their tuning-year scores survive in `checkpoint_scores.csv` and `notes/dqn-vs-baseline.md` | Only by retraining 17 runs, about 2 h wall-clock. Bit-identical only on the same node types |
| Seeds 200003–4: `run.json`, all 20 checkpoint scores, learning curve | None planned (Q-B) | Retrain from `bc48e5c` in one ~50-min job. Bit-identical only on `ai01` |
| One-time-test markers (`TEST_EVALUATED*.json`) | The "refuses a second run" guard no longer protects those runs; the timestamped results and the notes remain the record | No (and not needed) |
| SLURM logs | Job IDs, nodes and runtimes are in the notes | No |
| The `bc48e5c` worktree | — | `git worktree add`, seconds |

Not lost, but **not yet stored permanently:** the first-run final models (5 files, 14 MB). They're only in `results/` and the home backup (Q-C).

## 5. Storage findings

| Location | What I found |
|---|---|
| `/home` | **Personal quota.** `beegfs-quota-fs -u` shows a USER row, and the cluster's own `/home/size.txt` lists 1.01 TiB in your home folder against a 750 GiB hard limit. Writes still succeed (tonight's 34 MB backup and every commit), but that could change if the quota gets enforced. A 100 s `du` couldn't find the big folders. restock-rl itself is about 70 MB (repo, `results/` and the backup) |
| `/scratch` | Per-user, no limit: you use 67 GB. The login banner calls it "Active Working Area (High-speed, Temporary)". I found no written purge policy on the system |
| `/userfiles` | NFS, 77 TB, 86% full. Folders exist only for some users; **you have none** |
| `/frozen` | Group archive folders created by the admins (e.g. per-group `frozen…` groups); **none for you** |
| `/datasets`, `/kuttam_fg` | Shared datasets (91% full) and one research group's space. Not for project data |

**Conclusion:** the cluster has no better persistent place for this project unless the admins create one, in `/userfiles` or `/frozen`. The permanent copies are now off the cluster, in the repo and the release. `results/` and the home backup are working copies. Nothing was moved.

## 6. Open questions

| # | Question | For |
|---|---|---|
| Q-A | CLAUDE.md's firm rule still says "Never commit trained models, logs, or `results/`". `archive/` now holds copies of `results/` files, including the training monitor logs, by your instruction, and `notes/data/test-years/` did before that. Do you want CLAUDE.md to record this exception? I didn't change CLAUDE.md | Acar |
| Q-B | Rebuild seeds 200003–4 (one ~50-min job) to get 5-seed V2 learning curves and checkpoint scores, e.g. for an updated Figure 4 or 5? Not done, because no planned table or figure needs them | Acar |
| Q-C | Add the first-run final models (14 MB) to the release too? | Acar |
| Q-D | Your message said that no reply means the provisional choices stand. CLAUDE.md still lists D20 ("which reduction"), D23 and D24 as OPEN. Q27, Q28 and Q29 have defaults (B, B, B) but are not recorded anywhere as decided. **Q29 B needs a one-time holdout run that has to be decided before it runs**, so I didn't do it tonight | Acar (CLAUDE.md) |
| Q-E | The status table in `notes/open-questions.md` (#11) is a 2026-12-05 snapshot. It still says PR #14 is not merged and that there are no votes. Refresh it? | Acar |
| Q-F | #13 is merged, although its description said "not before Q28". The echelon code stays exploratory and the settled baseline is unchanged; whether its numbers go in the report is still Q28 | Team |
| Q-G | Home is over its hard quota. Free space, or ask the admins for a `/userfiles` or `/frozen` folder? | Acar |
| Q-H | Course deadlines and requirements are still unknown (audit, Part 2; #18) | Acar / team |

The issues stay open as instructed: #3, #4, #5, #8, #9, #10, #16, #17 and #18.
