# Final report: draft outline

> **Superseded (2026-12-30):** use [`notes/report-material/outline.md`](report-material/outline.md). It adds the echelon baseline (D28), the holdout headline (D29) and the closed decisions D27–D30, and every number in it comes from `notes/report-material/facts-sheet.md`. This file is kept for history.

A proposal for the team to edit, not a decision. Every number below already exists in the notes listed next to it; nothing was re-run for this outline. Items marked **[open: …]** depend on a decision that is still open, and the outline shows where each one lands without choosing for the team.

## The story in one paragraph

We built a simulator of a depot and two stores that differ in demand and delivery time, and compared DQN with a properly tuned order-up-to policy on the same 50 test years. **The first DQN run failed clearly** (67,764 ± 21,110 per year vs the baseline's 96,614; worse in every year): learning peaked early, then degraded and oscillated. The diagnosis pointed at instability, and a tuning round of four variants, fixed in advance, found the fix: **reward centering**, i.e. subtracting the baseline's average daily reward from every training reward. It removes a large common offset from all Q-values (about 264 / (1 − γ) ≈ 26,000 in true reward units), so the small differences between actions are no longer drowned out. With centering plus a lower learning rate, slower target updates and larger batches (V2), **DQN slightly but consistently beats the baseline: 97,108 ± 72 vs 96,614 per year (+494, +0.5%), better in 47 of 50 test years, with every seed better on average.** It does so by holding less at the depot and more on the store shelves, which cuts lost sales, mostly at Store A. **The main limitation is the size of the gap relative to the baseline's simplicity**: the settled depot rule ignores store stock and its targets move in coarse steps. An exploratory check on the tuning years (#9, PR #13) found that counting store stock doesn't help, but finer target steps narrow the gap considerably. How the report treats this is open (Q28).

## Sections

### 1. Introduction
- Research question (CLAUDE.md Section 1): can DQN beat a simple, properly tuned order-up-to policy when the stores differ in demand level and delivery time?
- Why this is non-trivial: lost sales, two lead times (1 and 3 days), a shared depot with a 2-day lead time, and a depot that can run short (proportional split).
- Contribution: a careful, same-demand comparison with a tuning round fixed in advance and a test set used once.

### 2. Problem setup
- Network, daily sequence, the 6-value observation, the 405 actions, reward, γ = 0.99, and the continuing task with 365-day truncation (Section 2).
- Environment rules agreed by the team: delivery-time convention, when stock leaves the depot, holding-cost timing, round-down split, no caps, starting stock, reliable supplier (D1–D7), and the step/day boundary (D26).
- **Figure 1 (to draw, no data):** diagram of supplier → depot → Store A / Store B with lead times and demand means.
- **Table 1:** all parameters (demand means, lead times, prices and holding costs, action grids, seeds). Source: `configs/default.yaml`.

### 3. Methods
- **3.1 Baseline.** Order-up-to rules (D8–D11), rounding to truck sizes (D10), grid search over 4,608 target triples on 20 tuning years (D12).
  - **Table 2:** grid ranges, chosen targets 60 / 24 / 32, and the one-at-a-time sweep showing the optimum is inside every range. Source: `notes/grid-search.md`.
- **3.2 DQN.** Stable-Baselines3 DQN, flat 405 actions, 2×256 network, observation scaling constants, reward ÷100 in training only, truncation handled as a timeout so values still bootstrap (D13–D17; Q13).
  - **Table 3:** hyperparameters of the first run (V0) next to the final one (V2), with reward centering explained. Source: `configs/default.yaml`, `configs/tuning_round_1/`.
- **3.3 Evaluation protocol.** Same seeds give the same demand and starting stock for both methods. Seed ranges: tuning 100000–100019, test 900000–900049, training 200000–200004. Metrics (D19). DQN may select checkpoints and variants on the tuning years; the test years are used once (D18).
  - D19 includes lost sales per store per year (option B, PR #7 merged; still provisional, the team can object).
  - [open: #10] average-stock timing and fill-rate pooling (Q2, Q3) are described as implemented; the text may need a line once the team confirms them.

### 4. Results
- **4.1 Sanity checks** (short, or appendix). Random and do-nothing policies behave as a hand calculation predicts. **Table A1.** Source: `notes/sanity-check.md`.
- **4.2 The tuned baseline.** 96,525 on the tuning years (std 921) and 96,614 on the test years (std 1,156). Source: `notes/grid-search.md`, `notes/baseline-test.md`.
- **4.3 The first DQN run fails.**
  - **Table 4:** first run vs baseline on the test years. Source: `notes/dqn-vs-baseline.md`.
  - **Figure 2:** training curves, rising to about 83k by 0.2M steps then declining with sharp drops. File: `results/dqn/20261115-070241/learning_curves.png`.
  - **Figure 3:** test reward per seed against the baseline line (36k to 85k). File: `results/dqn/20261115-070241/test_reward_by_seed.png`.
  - Checkpoint diagnostic on the tuning years: the greedy policy jumps between snapshots, so the problem is instability, not one bad final model. Source: `notes/dqn-vs-baseline.md`.
- **4.4 Tuning round 1.** Four fixed variants, 3 seeds × 2M steps, every 100k-step checkpoint scored on the tuning years.
  - **Table 5:** V0 89,730 ± 978; V1 96,345 ± 173; V2 97,027 ± 31 (selected); V3 97,016 ± 14; baseline 96,525. Source: `notes/tuning-round-1.md`.
  - **Figure 4:** training curves per variant: V0 repeats the collapse, V1–V3 stay near the baseline. File: `results/tuning1/20261115-114120/learning_curves.png`.
  - **Figure 5:** every checkpoint's tuning-year score per seed, selected checkpoints circled. File: `results/tuning1/20261115-114120/checkpoint_scores.png`.
  - Why centering works: the common offset in every Q-value, and why subtracting a constant leaves the optimal policy unchanged in a continuing discounted task with bootstrapped truncation. Source: the `CenterReward` docstring in `src/train_dqn.py`.
- **4.5 Final result (V2, 5 seeds, test years used once).**
  - **Table 6:** 97,108 ± 72 vs 96,614; fill rates 96.5% / 93.2% / 95.4% vs 95.6% / 92.7% / 94.6%; average stock 1.5 / 4.8 / 4.8 vs 4.2 / 4.0 / 3.8. Source: `notes/tuning-round-1.md`.
  - **Table 7:** per seed: checkpoint, tuning reward, test reward, mean difference (+415 to +567), years better (44–49 of 50).
  - Paired difference +494 per year (std 316), better in 47 of 50 years; tuning-year gap +486, so selection on the tuning years did not inflate the result.
  - [open: Q27, #8] how the uncertainty is shown: seed spread only, plus paired per-year differences, or plus a formal test. **Figure 6 (to make from saved per-year results, no new runs):** distribution of the 50 paired per-year differences, if the team picks B or C.
- **4.6 What DQN does differently.**
  - **Table 8:** gain decomposition: revenue +834, holding cost +340, lost sales −66 at Store A and −17 at Store B. Source: `notes/tuning-round-1.md`.
  - Narrative: less stock at the depot (cost 1 per unit per day) and more on the store shelves (cost 2), which buys more sales than it costs.
  - Tables 4–6 include per-store lost-sales rows (D19 B, PR #7 merged).

### 5. Discussion and limitations
- **Baseline strength.** The settled depot rule ignores store stock (D8) and the targets move in grid steps (D12). [open: Q28, #9] whether this is discussed in words only, or with an extra reference heuristic next to the settled baseline. Exploratory input on the tuning years is in `notes/echelon-exploration.md` (PR #13): an echelon depot rule is no better, while step-1 targets shrink V2's tuning-year lead from about +487 to about +159 per year. These numbers are not a team result yet, so they don't go in the report unless the team chooses to include them.
- **Selection on the tuning years.** 20 checkpoints × 4 variants were compared on the same 20 years the baseline was tuned on. Both methods had their settings selected on those years, and the test result agrees with the tuning result.
- **Small tuning budget.** One round of four variants, decided in advance. No broad hyperparameter search.
- **One parameter setting.** Demand means, lead times and costs are fixed; the result may not carry over to other settings.
- **Reproducibility.** Training is bit-reproducible on the same node type but not across node types (`notes/overnight-report-3.md`). Seeds, commits and job IDs are recorded.
- **Scope reduction not needed.** The proposal's fallback (fewer actions or distribution only) was not triggered (D20).

### 6. Conclusion
- DQN can slightly beat a properly tuned order-up-to policy in this setup (+0.5%), but only after reward centering; without it, training is unstable and clearly worse.
- Short future-work list: stronger heuristic references, other demand and lead-time settings, the proposal's reduced action spaces.

### Appendices
- **A. Decision log:** D1–D26 with status (decided by the team / provisional / open). Source: CLAUDE.md Section 3.
- **B. Reproducibility:** commands from the README, commits (`e7a1664` first run, `bc48e5c` tuning round), SLURM job IDs and runtimes. Source: `notes/tuning-round-1.md`, `notes/overnight-report-3.md`.
- **C. Sanity checks and full per-seed tables.**

## Figures and tables: where the files are

The plots live in `results/` on the cluster, which is not committed, so they need to be copied into the report when it is written. The tuning-round plots can be regenerated from the training runs with `python -m src.tuning summarize` (tuning years only). Regenerating the first-run test plot (`src.compare`) would evaluate on the test years again, so copying the existing file is the cleaner option.

| Item | Status | Source |
|---|---|---|
| Figure 1: network diagram | to draw | Section 2 of CLAUDE.md |
| Figure 2: first-run learning curves | exists | `results/dqn/20261115-070241/learning_curves.png` |
| Figure 3: first-run test reward per seed | exists | `results/dqn/20261115-070241/test_reward_by_seed.png` |
| Figure 4: tuning-round learning curves | exists | `results/tuning1/20261115-114120/learning_curves.png` |
| Figure 5: checkpoint scores | exists | `results/tuning1/20261115-114120/checkpoint_scores.png` |
| Figure 6: paired per-year differences | to make from the committed per-year CSVs; depends on Q27 | `notes/data/test-years/` |
| Tables 1–8, A1 | numbers exist | notes listed above |

## Still to agree before writing

- [open: D24, #5] who writes which section.
- [open: Q27, #8] uncertainty presentation; [open: Q28, #9] baseline-strength discussion; [open: #10] small implementation details.
- Not covered by any decision yet: the report's format, length limit and deadline (course requirements). Worth a quick check before drafting.
