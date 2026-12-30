# Project status audit (2026-12-30)

> **Note (2026-12-31):** `notes/report-outline.md`, referenced below, was removed as superseded by `notes/report-material/outline.md`; it remains in the git history. This audit is a dated snapshot. The current state is in `notes/overnight-report-6.md`.

A read-only check of the whole project against the proposal and the course requirements. No code, config or result was changed. Nothing was trained or regenerated, and the test years were not touched. Two things were done besides reading: the test suite was run, and `results/` was copied to a backup folder in the home directory.

Sources: CLAUDE.md, README.md, every file in `notes/` on `main` and on the open PR branches, and GitHub PRs and issues as of 2026-12-30. PR and issue states are as they were before any of the merges planned for the same night.

## In short

- **The research question has an answer.** Tuned DQN (V2, 5 seeds) earns **97,108 ± 72** per year on the 50 test years, against the tuned baseline's **96,614**. That is +494 (+0.5%), better in 47 of 50 years. The first, untuned run failed clearly (67,764 ± 21,110).
- **The code and experiments are done, but the report is not written.** Only an outline exists. The course deadlines and requirements are not recorded anywhere in the repo.
- **The team hasn't replied since 2026-11-30.** Issues #8, #9, #10, #16, #17 and #18 have no votes. PR #15 has no review, and PR #14 is approved but not merged.
- **The cluster scratch folder `/scratch/$USER/restock-rl/` was deleted** at some point after 2026-12-05, most likely by the cluster's automatic scratch purge. It held the training runs, the SLURM logs and the venv. **Everything the report needs survived** in `results/`, except the run metadata of seeds 200003–4 and the non-selected checkpoints (Part 6). `results/` is now also copied to a second folder in the home directory, but there is still no copy off the cluster. **Rule from now on: nothing we need again lives only on scratch.**
- **Every test passes on every branch.** That was checked from a fresh GitHub clone in a new venv built by following the README (Part 4).

## Part 1: Proposal commitments

| # | Commitment | Status | Evidence | What remains |
|---|---|---|---|---|
| 1 | Question: can DQN beat a properly tuned order-up-to policy, with stores that differ in demand and delivery time? | **Done.** The answer is yes, slightly (+0.5%), and only after reward centering | `notes/tuning-round-1.md`, `notes/dqn-vs-baseline.md` | Final wording depends on Q27 (#8), Q28 (#9) and Q29 (#17). Write it up in the report |
| 2 | Formulation | **Done**, with gaps filled by decisions D1–D7 and D26 | Breakdown below | Section 2 wording is stale in two places (Q16, Q25); changing it needs Acar's approval |
| 3 | Baseline: order-up-to, targets tuned by grid search | **Done.** Targets 60 / 24 / 32, from a full grid of 4,608 candidates on 20 tuning years | `src/baseline.py`, D8–D12, `notes/grid-search.md` | Whether the baseline is strong enough is Q28 (#9). Exploratory data is in PR #13 |
| 4 | Evaluation: 365-day reward, fill rate, average stock, the same demand and starting stock for both methods, DQN averaged over seeds | **Done.** Lost sales per store were added (D19 B), and 5 seeds were used | `src/evaluate.py`, `src/compare.py`, `src/tuning.py`, `notes/baseline-test.md`, `notes/tuning-round-1.md` | How uncertainty is presented (Q27), a holdout range (Q29), Figure 6, and confirming Q2/Q3 (#10) |
| 5 | Tools: Python, PyTorch or SB3, own computers or Colab | **Changed** | Python 3.13.9; SB3 2.9.2 on PyTorch 2.15 CPU (D13, D21). Compute ran on the **VALAR cluster** through SLURM, account `ai` (D22) | Say "VALAR" in the report. Q14 (is the `ai` account acceptable?) is unanswered |
| 6 | Risk plan: unstable or slow training; fall back to fewer actions or distribution only | **Changed.** The risk happened: the first run was unstable. A tuning round fixed it, so the fallback was never triggered | `notes/dqn-vs-baseline.md`, D20, `notes/tuning-round-1.md` | D20 "which reduction" is still OPEN. #16 C5 proposes closing it as "not needed". One vote in #4 picked distribution only |
| 7 | Related work: Gijsbrechts et al. 2022 (A3C), Mnih et al. 2015 (DQN) | **Not done** | Neither paper is mentioned anywhere in the repo, and `notes/report-outline.md` has no related-work section | Add a related-work section to the outline and the report |

**Formulation (item 2) in detail:**

| Item | Status | Evidence (`tests/test_env.py` unless noted) |
|---|---|---|
| Supplier→depot 2 days, depot→A 1 day, depot→B 3 days; Poisson 20 / 10 | Done | `configs/default.yaml`; `test_pipeline_arrival_day`, `test_initial_stock_and_demand_statistics` |
| Lost sales; lost count not shown to the agent | Done | `test_hand_traced_days` (day 2 has a lost sale); lost sales appear only in `info` |
| Daily sequence: arrivals → demand → decision | Done; step boundary set by D26 | `test_hand_traced_days` |
| 6-value state | Done | `test_observation_order`, `test_spaces_match_spec` |
| 405 actions; proportional split | Done; the rounding rule was added (D4) | `test_action_encoding_roundtrip`, `test_split_*` |
| Reward: +10 per sale; holding 2 / 2 / 1; no other costs | Done; timing set by D3 | `test_reward_sales_and_holding`, `test_holding_cost_after_shipments_leave`, `test_no_other_costs` |
| γ = 0.99 | Done | config `gamma`; `test_built_model_uses_config` (`tests/test_train_dqn.py`) |
| Continuing task, 365-day truncation | Done | `test_truncation_not_termination_at_365`; `test_sb3_stores_day_365_as_timeout_not_terminal` (`tests/test_train_dqn.py`) |
| Low random starting stock | Done, made concrete by D6 (Poisson, mean one day's demand) | `test_initial_stock_and_demand_statistics` |

## Part 2: Course requirements

| Requirement | What we have | What's missing |
|---|---|---|
| Formulate a problem | Settled spec (CLAUDE.md Section 2) plus D1–D7 and D26; the environment has 17 test functions | The write-up (report §2) and Figure 1 (network diagram) |
| Build a solution | SB3 DQN, a tuning round fixed in advance, reward centering | The write-up (report §3) |
| Compare to a meaningful baseline | Order-up-to with grid-searched targets, same demands, paired per year | A team answer on baseline strength (Q28, #9) |
| Evaluate systematically | Tuning and test seeds kept separate; 50 test years; 5 seeds; paired differences; the test evaluation refuses a second run | Q27 (#8), Q29 (#17), Figure 6, #10 confirmations |
| Communicate limitations | Listed in `notes/report-outline.md` §5 and in the "Limits" parts of the notes | Not written yet. It must include the deviations in Part 3 |
| Present | Nothing in the repo | Slides, if a presentation is required |

| Milestone | Status |
|---|---|
| Formulation & design report | unknown — ask Acar (CLAUDE.md is based on "the team's project proposal", which is not in the repo) |
| Progress & evaluation report | unknown — ask Acar |
| Presentation | unknown — ask Acar |
| Final report | unknown — ask Acar. Only an outline exists (`notes/report-outline.md`, merged in #12). #18 asks for the writing split and the requirements; no replies yet |

## Part 3: Deviations from the proposal

Everything below goes beyond the proposal and should be reported as such. "Acar (prov.)" means "decided by Acar, provisional, the team can object" in CLAUDE.md.

| # | What changed or was added | Why | Decided by | Recorded in |
|---|---|---|---|---|
| **Environment** | | | | |
| 1 | An order placed at the end of day t arrives at the start of day t+L (D1) | The proposal gave lead times only | Team | CLAUDE.md, #1 |
| 2 | Shipped units leave depot stock at decision time (D2); holding is charged after shipments leave and units in transit are free (D3) | Timing was not specified | Team | CLAUDE.md, #1 |
| 3 | The split rounds down and leftover units stay in the depot (D4); no stock caps (D5); the supplier is unlimited (D7) | Not specified | Team | CLAUDE.md, #1 |
| 4 | Starting stock is Poisson with a mean of one day's demand: 30 / 20 / 10 (D6) | Makes "low and random" concrete | Team | CLAUDE.md, #1 |
| 5 | Step-to-day mapping: `reset()` returns the day-0 decision point; a year counts holding on days 0–364 and sales on days 1–365 (D26) | A Gymnasium step needed a boundary | Acar (prov.) | CLAUDE.md, Q1, #16 C4 |
| **Baseline** | | | | |
| 6 | The depot counts only its own stock plus supplier orders, not store stock (D8); stores top up to target (D9); the same split applies (D11) | Simplicity | Acar during planning, with an objection window; marked DECIDED | CLAUDE.md, #2 (closed) |
| 7 | Baseline quantities are rounded to truck sizes, with ties rounded up (D10) | Same action grid as DQN | As #6 | CLAUDE.md, #2 |
| 8 | Grid ranges and 20 tuning years (D12); maximizes undiscounted reward (Q6); 20 separate years (Q7) | Fair tuning | D12 as #6; Q6 and Q7 provisional | CLAUDE.md, `notes/grid-search.md`, #10 |
| **DQN** | | | | |
| 9 | SB3 DQN, flat 405 actions, no masking (D13, D14) | Simplest standard setup | Acar (prov.); 1 vote agrees | CLAUDE.md, #3 |
| 10 | 2M steps per seed (D15) | Budget | Acar (prov.); **1 vote for B (500k first)**; data reply in #3, not answered | CLAUDE.md, #3 |
| 11 | 2×256 network, otherwise SB3 defaults (D16) | Starting point | Acar (prov.); 1 vote agrees | CLAUDE.md, #3 |
| 12 | Observations divided by `[60, 30, 30, 40, 30, 30]`, the baseline's maxima on the tuning years (D16, Q13) | Network input scale | Acar (prov.); Q13 in #10 | `configs/default.yaml`, #10 |
| 13 | Reward ÷100 during training only (D17) | Q-value scale | Acar (prov.); 1 vote agrees | CLAUDE.md, #3 |
| 14 | **A tuning round**: 4 variants fixed in advance, 3 seeds × 2M steps each (D16, D20 trigger) | The first run failed | Acar (prov.) | CLAUDE.md, `notes/tuning-round-1.md`, #16 C1 |
| 15 | **Reward centering**: 264.4512, the baseline's mean daily reward on the tuning years, is subtracted from every training reward (V1+) | It removed the instability | Acar (prov.) | `src/train_dqn.py` (`CenterReward` docstring), #16 C1 |
| 16 | V2 hyperparameters: learning rate 5e-5, target update every 20,000 steps, batch 128 | Selected in the tuning round | Acar (prov.) | `configs/tuning_round_1/v2.yaml`, #16 C1 |
| 17 | Best checkpoint (saved every 100k steps) instead of the final model; the first run used final models | The policy oscillated between checkpoints | Acar (prov.) | D16, D18, #16 C2 |
| 18 | DQN selects on **the same tuning years** the baseline was tuned on (no separate validation range, which was the suggested default in Q21) | Both methods tuned on the same years | Acar (prov.) | D18, Q21, #16 C2 |
| 19 | The tuning round's seeds (200000–200002) are reused as 3 of the 5 final seeds (Q22) | Same-seed comparison | Provisional | #10 |
| 20 | **V2 extended to 5 seeds after its 3-seed test result had been seen** (Q26) | D18 requires 5 seeds | Acar (prov.) | D18, Q26, #16 C3 |
| 21 | **The test years were used twice**, for the first run and then for V2; nothing was selected on them | First-run diagnosis | — | Q29, #17 |
| **Evaluation** | | | | |
| 22 | Lost sales per store added to the metrics (D19 B) | Easier to read | Acar (prov.); 1 vote agrees | PR #7 (merged); CLAUDE.md text in PR #14 (not merged) |
| 23 | No warm-up exclusion (D18) | Matches the 365-day metric | Acar (prov.); 1 vote agrees | CLAUDE.md, #4 |
| 24 | Average stock is measured after shipments leave (Q2); fill rate is pooled over years (Q3) | The cost the methods actually pay | Provisional | #10 |
| 25 | The report metric is undiscounted, while DQN trains on the discounted objective (γ = 0.99). Both come from the proposal, so this is not a change, but it should be explained | — | — | Section 2 |
| **Setup** | | | | |
| 26 | VALAR SLURM (account `ai`) instead of own computers or Colab (D22) | Cluster access; batch jobs | Acar (prov.) | CLAUDE.md, Q14, Q23 |
| 27 | Python ≥ 3.12 with pinned versions (D21) | Identical random draws for everyone | Acar (prov.) | CLAUDE.md, Q11 |
| 28 | Training is bit-reproducible only on the same node type | Hardware | (finding) | `notes/overnight-report-3.md` |
| **Exploratory, not part of the result** | | | | |
| 29 | Echelon depot rule and a step-1 target check, on the tuning years only. V2's tuning-year lead shrinks from +487 to about +159 against step-1 targets | Input for Q28 | Not decided; PR #13 not merged | `notes/echelon-exploration.md` (PR #13), #9 |

## Part 4: Open items

**Decisions.** Votes are counted out of 2 teammates. One teammate answered #3–#5; the other merged PRs #6, #7 and #12 and opened PR #14, but has voted in no issue.

| Item | Where | Votes so far | Proposed default |
|---|---|---|---|
| Q27: how to report the gap | #8 | none | B (seed spread + paired per-year difference) |
| Q28: baseline strength | #9 | none (the PR #13 review agrees not to merge before Q28) | B (discuss in the report) |
| Q29: fresh holdout years | #17 | none (a teammate raised it in #8) | B (holdout as the headline); must be decided before any run |
| C1–C5: confirm D16 tuning round, D18 selection and 5 seeds, D26, D20 | #16 | none | A (keep) |
| D20: which reduction | #4, #16 C5 | 1: C (distribution only) | Close as "not needed" |
| D24: module ownership / report split | #5, #18 | #5: 1 (A, names later); #18: none | Parts 1–3 from the outline |
| Q2, Q3, Q6, Q7, Q12, Q13, Q22 | #10 | none | A (keep what is implemented) |
| D15: training budget | #3 | 1: B (500k first), against the provisional 2M | Keep 2M; a data reply was posted, with no answer |
| D19: CLAUDE.md text | PR #14 | approved in a comment by 1 teammate | Acar merges |
| D23: logging | — | Acar | Could be closed as "CSV only", which is what the code does |
| Q10, Q16, Q25: stale CLAUDE.md wording | — | Acar | Q16 and Q25 touch Section 2 |
| Q14, Q15, Q23: cluster account, quota, shared slots | — | Acar | — |
| Course requirements and deadlines | #18 | none | — |

**Open PRs.** None has a formal GitHub review; all reviews so far were comments.

| PR | What | Review status | Blocker |
|---|---|---|---|
| #11 | `notes/open-questions.md` status table | Reviewed in a comment; the requested update was made on 12-05 | Status is as of 12-05 |
| #13 | Echelon exploration (#9) | Reviewed; the requested V2-run check was added | Held until Q28 |
| #14 | D19 text in CLAUDE.md and README | Approved in a comment | Acar's merge |
| #15 | Per-year test CSVs in `notes/data/test-years/` | No review | — |

**Unfinished work**

| Item | Status |
|---|---|
| Report text | Not started; outline only |
| Related-work section | Not started |
| Figure 1 (network diagram) | To draw |
| Figure 6 and paired statistics (Q27 B/C) | Waits on Q27; the data is in PR #15 |
| Holdout evaluation (Q29 B/C) | Waits on Q29. The 5 selected checkpoints survive in `results/tuning1/*/models/` |
| Echelon exploration (#9) | Done as an exploration (PR #13). Whether it goes in the report depends on Q28. Re-running its comparison would first need the deleted run folders rebuilt from what survives in `results/` |
| Tests for the `src/compare.py` helpers | Not started (optional) |
| Presentation | Unknown |

**Tests**

SLURM job 2429959 (2026-12-30, node ai01, 1 h 12 min, mostly package downloads) did this: a fresh `git clone` from GitHub, a venv from the Anaconda Python 3.13.9 built exactly as the README says, `pip check` (no broken requirements, all versions as pinned), then `pytest` on every open branch. The tests left the working tree clean.

| Branch | Commit | Result |
|---|---|---|
| `main` | `1b49a9f` | 87 passed |
| `docs/d19-lost-sales` (PR #14) | `2ef7daf` | 87 passed |
| `docs/test-year-csvs` (PR #15) | `1ed9ca4` | 101 passed |
| `feature/open-questions-status` (PR #11) | `746f4e1` | 86 passed (it branches off before PR #7 added a test) |
| `explore/echelon-baseline` (PR #13) | `4deda23` | 107 passed |

This audit's own branch only adds this file, so its tests are `main`'s. All four open PRs also merge into `main` without conflicts, both one at a time and all together in the order #14 → #15 → #11 → #13 (trial merge in a temporary clone).

**Reproducibility: can a teammate reproduce everything from the README alone?** Mostly, with gaps:

| Step | From the README alone? | Note |
|---|---|---|
| Install, tests | Yes | Checked from a fresh GitHub clone (see Tests) |
| Sanity check, grid search, baseline on the test years | Yes | Seeded, so the results are deterministic (not re-run in this audit) |
| DQN training | Partly | `scripts/train_dqn.slurm` hard-codes account `ai`, which teammates may not have. The README has no full-length run without SLURM, only the smoke run. Results match bit-for-bit only on the same node type |
| Tuning round, extra seeds | Partly | The commands are documented. The extra seeds need the `bc48e5c` worktree (documented). `test` and `test-extra-seeds` refuse a second run, but only within the same round folder |
| Per-year test data | After PR #15 is merged | On `main`, the README doesn't link it |
| Figures 2–5, trained models | **No** | They exist only on the cluster, in `results/` (gitignored) and its home-directory backup. See Part 6 for what was lost with scratch |

## Part 5: To-do, most important first

| # | Task | Blocks the final report? | Who |
|---|---|---|---|
| 1 | Find out the course deadlines and requirements: report, presentation, earlier milestones | **Yes** | Acar / team (#18) |
| 2 | Make a permanent copy of `results/` off the cluster (Part 6 proposal). The home-directory copy is done, but it sits on the same filesystem, and that filesystem is over its quota | **Yes** (figures) | Acar |
| 3 | Get votes on #17 (before any holdout run), #16, #8, #9 and #10, with a deadline after which the defaults apply | **Yes** | Team |
| 4 | Assign the report parts (#18) | **Yes** | Team |
| 5 | Record the answers in CLAUDE.md; merge PRs #14, #15 and #11 | **Yes**: the report cites them | Acar |
| 6 | If Q29 is B or C: a one-time holdout evaluation (small code change plus one run) | **Yes**, if voted | Acar + Claude Code |
| 7 | Figure 6 and paired statistics, if Q27 is B or C | **Yes**, if voted | Anyone |
| 8 | Figure 1 (network diagram) | **Yes** | Anyone |
| 9 | Related-work section: Gijsbrechts et al. 2022, Mnih et al. 2015 | **Yes** | Report author |
| 10 | Write the report, including every Part 3 deviation and an LLM-use statement | **Yes** | Team |
| 11 | Presentation slides | If required | Team |
| 12 | Close D23 as "CSV only" (and possibly drop `tensorboard` from `requirements.txt`) | No | Acar |
| 13 | Q10, Q16, Q25 CLAUDE.md wording | No | Acar |
| 14 | Echelon reference in the report (Q28 C) | Only if voted | — |
| 15 | `src/compare.py` helper tests; CI (a new `.github/` folder needs approval) | No | — |

## Part 6: Data loss on scratch, and what the report needs

`/scratch/$USER/restock-rl/` no longer exists (found 2026-12-30). It was most likely removed by the cluster's automatic scratch purge after a period of inactivity. Nothing in the repo deleted it. **From now on, nothing we need again may live only on scratch.** Scratch is for job working directories only; anything to keep goes to `results/` right after a job ends, and from there off the cluster.

**What the final report needs**

| Item | Report use | Status | Where it is now / how to rebuild | Rebuild cost |
|---|---|---|---|---|
| Per-year test results: baseline and the 5 V2 seeds | Tables 6–7, Figure 6 | **Survived** | `results/tuning1/*_test*/`; also committed in PR #15 | — |
| Per-year test results: first run | Table 4 | **Survived** | `results/dqn/20261115-070241/` | — |
| Final comparison summaries (5 seeds, paired, decomposition) | Tables 6–8 | **Survived** | `results/tuning1/20261115-125536_test_extra_seeds/test_all_seeds.{json,md}`, `…114254_test/test.{json,md}` | — |
| Tuning-round tables | Table 5 | **Survived** | `results/tuning1/20261123-113951/summary.{md,json}` (with lost sales) and `…114120/` | — |
| Tuning-round run data: 12 runs' checkpoint scores, best checkpoint, `run.json` | Table 5, Figure 5 | **Survived** | Copies in `results/tuning1/*/runs/v0–v3/` (both copies identical) | — |
| Learning-curve data: first run (5 seeds) and round (12 runs) | Figures 2, 4 | **Survived** | `monitor.monitor.csv` in `results/dqn/*/runs/` and `results/tuning1/*/runs/` | — |
| Plots: Figures 2–5 | Figures 2–5 | **Survived** | `results/dqn/20261115-070241/*.png`, `results/tuning1/20261115-114120/*.png` | Could also be redrawn from the surviving CSVs: `src.tuning summarize` pointed at the surviving `runs/` copy (seconds, tuning years only) |
| The 5 selected V2 checkpoints | Q29 holdout run, any re-check | **Survived** | `results/tuning1/*/models/seed_index_*/dqn_*_steps.zip` | — |
| First-run final models | Re-checks only | **Survived** | `results/dqn/20261115-070241/runs/seed_index_*/model.zip` | — |
| Baseline grid search | Table 2 | **Survived** | `results/grid_search/20261115-052007_{full.csv,best.json}`; `notes/grid-search.md` | Deterministic re-run: about 3 min on 4 cores |
| Baseline test summary, observation ranges | Tables 4–6, Q13 | **Survived** | `results/baseline/` | Deterministic, seconds |
| Echelon exploration (#9) | Only if Q28 is C | **Survived** | `results/echelon/` | — |
| Seeds 200003–4: run metadata (`run.json`, all 20 checkpoint scores, best checkpoint, learning curve) | Not used by any table or figure | **Lost; can be regenerated.** The selected checkpoints and their tuning and test rewards survive in `test_all_seeds.json` | Retrain both seeds from commit `bc48e5c` (V2 config) | One packed SLURM job of about 50 min on 2 cores. Bit-identical only on the same node type (`ai01`) |
| Every other checkpoint: all 20 per run except the 5 selected V2 ones (14 runs), plus the first run's 500k / 1M / 1.5M checkpoints | Not needed: their scores survive in `checkpoint_scores.csv` and `notes/dqn-vs-baseline.md` | **Lost; can only come back by retraining** | Retrain the round (12 runs) and the first run (5 runs) | 17 runs of 35–65 min each; about 2 h wall-clock within the QOS limit of 8 running jobs. Bit-identical only on the same node types |
| One-time-test markers (`TEST_EVALUATED*.json`) | None. The record of the test runs is the timestamped `results/` folders and the notes | **Lost** | — | The "refuses a second run" guard no longer protects these runs. Matters only if the round folder were rebuilt |
| SLURM logs | None. Job IDs, nodes and runtimes are in the notes | **Lost** | — | — |
| venv, and the `bc48e5c` worktree | Tooling | **Lost; can be regenerated** | README install; `git worktree add` | About 40 min of package install (SLURM); seconds |

**Bottom line:** every number, table and figure planned in `notes/report-outline.md` can still be produced from what survived. What's lost is only needed for re-checks, and rebuilding it means retraining.

**Copy made 2026-12-30:** all of `results/` (156 files, **34 MB**) was copied to a separate folder in the home directory, outside the repo, with a checksum list. Every file was verified. This protects against deleting the repo folder, but not against losing the filesystem. Also, `/home` is still over its hard quota (1.01 TiB used of 750 GiB; Q15), so writes there could start failing.

**Proposal for a permanent copy** (not done; it needs Acar's OK, because CLAUDE.md says never to commit `results/` or models):

| What | Size | Where | Note |
|---|---|---|---|
| Per-year test CSVs (final and first run) | 125 KB | Repo, `notes/data/` | The final ones are already in PR #15 (an approved exception); the first-run CSVs would extend it |
| Summaries (`summary`, `test`, `test_all_seeds`, `comparison`, grid `best`, baseline summary) | 55 KB | Repo, `notes/data/` | The JSON files contain absolute paths with the cluster username; replace them with `$USER` before committing |
| Tuning-round run data (checkpoint scores, best checkpoint, `run.json`, 12 runs) | 102 KB | Repo, `notes/data/` | Same path scrubbing |
| Learning-curve data (monitor CSVs, 17 runs) | 2.3 MB | Repo, or the release below | Plain text, but larger |
| Grid-search full CSV | 0.8 MB | Repo, or the release below | Deterministic, so it can also be re-run |
| Plots (Figures 2–5) | 0.5 MB | Release, or the report's own folder once writing starts | — |
| 5 selected V2 checkpoints + 5 first-run models | 28 MB | **GitHub release** (assets aren't in git history), or a team drive | The repo is public, so release assets are public too |
| Whole `results/` as one archive | 34 MB | Team drive (private) | The simplest complete off-cluster copy |

Recommended: commit the three small text groups (about 280 KB in total, paths scrubbed) to `notes/data/`, and put one archive of the whole `results/` on a team drive or as a release asset.

## Material for the LLM-use report

| Material | Where | What it shows |
|---|---|---|
| CLAUDE.md | Repo root | The instructions given to Claude Code: the settled spec, the open decisions, and firm rules such as "never guess on OPEN decisions". Written by Acar; its commits have no Claude trailer |
| Commit trailers | `git log` | 41 of 44 non-merge commits are co-authored by Claude (Opus 5.5), including all 3 of a teammate's. The 3 without are the initial commit and the two commits that added CLAUDE.md |
| Session links | `Claude-Session:` trailers on 34 commits | Links to the Claude Code session transcript. They are private to the account |
| Overnight reports 1–3 | `notes/overnight-report*.md` | What Claude Code built each night: files, tests, Section 4 choices, open questions, self-reviews against the spec |
| Analysis notes | Every other file in `notes/` | Written in Claude Code sessions: results, diagnostics and limitations |
| Open-question log | `notes/open-questions.md`, Q1–Q29 | Where Claude Code stopped and asked instead of deciding. The decisions were made by Acar (provisional) or by the team |
| PR descriptions | PRs #6, #7 and #11–#15 | All end with "Generated with Claude Code" |
| Issues and comments | #16–#18 (with footer); #1–#5 and #8–#10 (no footer); replies from Acar's account | #16–#18 were drafted with Claude Code. Authorship of the others is not recorded in the repo; check the transcripts |
| Local transcripts | Claude Code's project folder in Acar's home directory on the cluster | The full record. Not in the repo |

What people did: wrote the proposal; made the team decisions D1–D7 (#1); made Acar's provisional decisions (Claude Code proposed defaults, Acar chose); cast teammate votes and reviews (#3–#5, PRs #11, #13, #14); and merged PRs #6, #7 and #12 (a teammate).
