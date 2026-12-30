# Report outline: facts per section

Headings, the facts that belong under each, and where each table and figure goes. **No prose**; the team writes the text. Every number is in `facts-sheet.md`, with its source. This replaces the old `notes/report-outline.md` (2026-11-28; removed, and in the git history), which predated D27–D30, the echelon baseline and the holdout run.

## 1. Introduction
- Research question: can DQN beat a simple, properly tuned order-up-to policy in a depot + two-store system where the stores differ in demand level and delivery time?
- Why it's non-trivial:
  - lost sales
  - two store lead times (1 and 3 days) and a 2-day depot lead time
  - a shared depot that can run short (proportional split)
  - 405 discrete actions
- What we contribute:
  - a same-demand comparison against two tuned heuristics
  - a tuning round fixed in advance
  - selection only on tuning years, a one-time test evaluation and a one-time fresh holdout evaluation
- Answer: yes, slightly. +429 per year (+0.44%) on the holdout years and +494 (+0.51%) on the test years, better in 47 of 50 years on both. Only after reward centering; untuned DQN failed clearly.

## 2. Related work [to write]
- The proposal cites Gijsbrechts et al. 2022 (A3C) and Mnih et al. 2015 (DQN). Neither is discussed anywhere in the repo yet.
- Points to place:
  - DQN as the method used (Mnih et al. 2015)
  - deep RL for inventory control as prior work (Gijsbrechts et al. 2022, A3C)
  - order-up-to / base-stock policies as the classical benchmark

## 3. Problem setup
- The network, the daily sequence, the 6-value observation, the 405 actions, the reward (+10 per sale; holding 2 / 2 / 1; no other costs), γ = 0.99, and the continuing task with 365-day truncation (CLAUDE.md Section 2).
- The environment rules agreed by the team (D1–D7) and the step-to-day mapping (D26).
- **Figure 1:** network diagram, supplier → depot → Store A / Store B, with lead times and demand means. *Still to draw.*
- **Table 1:** all parameters. Source: `configs/default.yaml`.

## 4. Methods
- **4.1 Settled baseline:**
  - the order-up-to rules (D8–D11) and truck-size rounding (D10)
  - a full grid of 4,608 targets on the 20 tuning years (D12), giving 60 / 24 / 32 (96,525 on the tuning years)
  - **Table 2:** grid ranges and the one-at-a-time sweep. Source: `notes/grid-search.md`
- **4.2 Echelon baseline (D28):**
  - the depot counts its own stock and pipeline plus store shelves and store pipelines; everything else is as the settled rule
  - the same D12 grid on the tuning years, giving 120 / 28 / 36
  - reported next to the settled baseline, never instead of it
- **4.3 DQN:**
  - Stable-Baselines3 DQN, flat 405 actions, 2×256 MLP, γ = 0.99
  - observations divided by `[60, 30, 30, 40, 30, 30]`
  - reward ÷100 in training only, truncation treated as a timeout (D13–D17)
  - **Table 3:** V0 vs V2 hyperparameters. Source: `configs/default.yaml`, `configs/tuning_round_1/`
- **4.4 Reward centering (V1+):**
  - the constant 264.4512 is subtracted from each training reward
  - why it leaves the optimal policy unchanged (`CenterReward` docstring)
- **4.5 Protocol:**
  - seeds: tuning 100000–100019, training 200000–200004, test 900000–900049, holdout 950000–950049
  - selection only on the tuning years; the test years used once per policy family; the holdout years once (plan `notes/q29-plan.md`)
  - metrics (D19); uncertainty reporting (D27): seed spread, paired per-year difference and years better, with no formal significance test in the main text
- **Deviations:** see `deviations.md`. Reward centering, observation scaling, checkpoint selection on the tuning years, VALAR, the echelon baseline and Acar's provisional decisions all go in the text.

## 5. Results
- **5.1 Sanity check** (appendix or one line): random and do-nothing policies match hand estimates (`notes/sanity-check.md`).
- **5.2 The first DQN run fails:**
  - 67,764 ± 21,110 vs 96,614; better in 0 of 50 years
  - **Table 4:** `tables/first_run_table.md`
  - **Figure 2:** `archive/dqn_first_run/20261115-070241/learning_curves.png`
  - **Figure 3:** `archive/dqn_first_run/20261115-070241/test_reward_by_seed.png`
  - checkpoint diagnostic: the greedy policy jumps between snapshots (`notes/dqn-vs-baseline.md`)
- **5.3 Tuning round 1:**
  - **Table 5:** `tables/tuning_round_table.md`. V0 89,730 ± 978; V1 96,345 ± 173; V2 97,027 ± 31 (selected); V3 97,016 ± 14; baseline 96,525
  - **Figure 4:** `archive/report_figures/fig1_centering_effect.png`, V0 vs V1
  - **Figure 5:** `archive/report_figures/fig2_tuning_round_curves.png`, V0–V3
  - Optional **Figure 6:** `archive/tuning1/20261115-114120/checkpoint_scores.png`
- **5.4 Final comparison:**
  - **Table 6 (headline, D29):** `tables/main_table_holdout_years.md`
  - **Table 7 (second result):** `tables/main_table_test_years.md`
  - Holdout: settled 96,423, echelon 96,166, V2 96,852 ± 48; V2 − settled +429 (47 of 50), V2 − echelon +686 (49 of 50)
  - Test: 96,614 / 96,415 / 97,108 ± 72; +494 (47 of 50) and +693 (50 of 50)
  - Every V2 seed is better than both baselines on average, on both sets (per-seed rows in Tables 6–7)
  - The tuning-year gap (+487) matches the test (+494) and holdout (+429) gaps
  - **Figure 7:** `archive/report_figures/fig3_paired_differences.png`
  - **Main text: the plain results tables only (D27).** No significance tests here; they are in Appendix E.
- **5.5 What DQN does differently:**
  - **Figure 8:** `archive/report_figures/fig4_where_the_gain_comes_from.png`
  - V2 holds the least stock at the depot (1.5 vs 4.2) and a little more on the shelves (4.8 vs about 4.0)
  - It loses fewer sales (−66 at Store A and −17 at Store B per year vs settled)
  - Revenue +834 against holding cost +340 per year, a net of +494
  - The echelon rule loses far fewer sales (revenue +2,030) but pays +2,229 in holding cost, a net of −199

## 6. Discussion and limitations
- See `limitations.md`:
  - small margin
  - 5 seeds
  - one setting
  - baseline strength (step-1 targets: +159, in-sample)
  - selection on the tuning years
  - test years used twice (hence the holdout)
  - small tuning budget
  - lost scratch data
- The proposal's fallback (fewer actions / distribution only) was not needed (D20).
- **Why DQN wins (supplementary, `behaviour/findings.md`):**
  - a steady depot pass-through: it orders 30 on 86% of days and ends the day with 1.5 units in the depot
  - deliberate over-requesting, so the proportional split allocates (88% of days)
  - cross-store coordination: the Store B request rises when Store A is well stocked (16.8 vs 11.5 units)
  - Figures: `behaviour/fig_action_distributions.png`, `behaviour/fig_stock_weeks.png`
- **Robustness (supplementary, `robustness.md`; D31: stated plainly in the limitations, headline unchanged):**
  - only the Poisson demand means change; lead times stay at 2 / 1 / 3 days; no retraining or retuning
  - V2 loses to both baselines when both demand means drop 20% (−4,238 vs settled, −1,186 vs echelon)
  - it loses to the echelon rule when both demand means rise 20% (−3,628) and when Store B's demand mean is 15 instead of 10 (−2,139), while still beating the settled rule in both
  - its edge is specific to the training demand; full wording in `limitations.md`

## 7. Conclusion
- DQN slightly but consistently beats two tuned order-up-to heuristics in this setting (+0.44% on the holdout years), and only with reward centering.
- **One sentence on robustness (D31):** the edge holds only at the demand DQN was trained on; with shifted demand means (lead times unchanged) and no retraining, it loses to at least one baseline.
- Future work:
  - finer-step or stronger heuristics
  - other demand, lead-time and cost settings
  - the proposal's reduced action spaces
  - more seeds

## Appendices
- **A:** decision log D1–D31 with status (CLAUDE.md Section 3).
- **B:** reproducibility: README "Reproducing the reported results", commits (`e7a1664` first run, `bc48e5c` tuning round, `86dc61d` final evaluations), job IDs and runtimes (`notes/tuning-round-1.md`), the `results-v1` / `results-v2` releases.
- **C:** sanity checks and full per-seed tables.
- **D:** LLM-use statement (raw material: `llm-use-log.md`).
- **E: paired statistics (D27: appendix only).** From `statistics.md` and facts-sheet rows 51–60: bootstrap 95% CI for V2 − settled, test [+406, +582] and holdout [+344, +510]; paired t-test and Wilcoxon p < 1e-8 for every comparison; spread across the 5 seeds. Computed afterwards from the saved per-year results; nothing was re-evaluated.
