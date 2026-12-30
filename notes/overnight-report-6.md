# Overnight report 6: why DQN wins, robustness, statistics, v1.0 (2026-12-31)

Unattended night, pre-approved by Acar: branches, commits, pushes, PRs, and merging own PRs after the full test suite passes.
- **The test years and the holdout seeds were not used.** All new evaluations ran on new seed ranges, recorded in the config.
- **Each experiment's plan was committed before it ran, and each ran exactly once.**
- **Everything new is supplementary;** the headline results are unchanged.
- #18 stays open.

## In short

- **Last night's work is finished.**
  - The reproducibility check passed: a fresh clone following only the README reproduces the grid search (60 / 24 / 32) and all 5 checkpoints' tuning-year scores exactly.
  - Overnight report 5 is merged (#31), along with the README fixes it found (#30).
- **Why DQN wins** (behaviour analysis, seeds 960000–960019):
  - it runs the depot as a steady pass-through
  - it asks for more than the depot holds, so the proportional split allocates
  - it coordinates the two stores in a way an order-up-to rule can't
- **Robustness** (seeds 970000–970049, no retraining or retuning): **DQN's edge is specific to the training demand.** Only the demand means were shifted; lead times were unchanged. With both demand means −20% it loses to both baselines (−4,238 per year vs settled). With both demand means +20%, and with Store B's demand mean at 15 instead of 10, it still beats the settled rule but loses clearly to the echelon rule.
- **Statistics** (saved test and holdout results): bootstrap 95% CI for V2 − settled is [+406, +582] on the test years and [+344, +510] on the holdout years. Paired t-test and Wilcoxon p < 1e-8 for every comparison. Added to the facts sheet.
- **Cleanup and release:** README with summary, results table and repo map; a notes index; a stale note removed; every `src/` file has a docstring. 160 tests pass on `main`. **`v1.0` is tagged and released** (pointing to `results-v1` and `results-v2`).

## 1. Behaviour findings (why DQN wins)

**Run:** once from `main` at `f24c6fb`, plan `notes/plan-behaviour.md`, 20 years, the settled and echelon rules and V2's 5 checkpoints.
**Files:** `notes/report-material/behaviour/` (findings, tables, post-hoc checks, 3 figures) and `archive/behaviour/` (decision logs).

| | Settled | Echelon | V2 DQN (5 seeds) |
|---|---|---|---|
| Mean depot order (share of days ordering 30) | 28.5 (66.6%) | 29.1 (59.6%) | 28.7 (**85.8%**) |
| Correlation of the order with the depot's own position | −0.91 | −0.49 | **−0.27** |
| Mean requested shipment to A / B | 20.4 / 10.1 | 22.5 / 11.4 | **26.7 / 13.6** |
| Requested A + B ÷ depot stock | 1.00 | 1.19 | **1.39** |
| Shortage days (the split applies) | 41.7% | 62.9% | **87.6%** |
| Store A fill rate the day after a shortage day | 92.6% | 95.3% | 96.2% |
| Mean Store B request when Store A holds ≤ 2 / ≥ 8 units | 10.3 / 10.1 | 12.6 / 10.6 | **11.5 / 16.8** |

In plain words:
1. **A steady depot.** V2 orders about one day's total demand (30) almost every day, nearly regardless of the depot's position, and passes it straight on. Its end-of-day depot stock is 1.5 units, against 4.2 for the settled rule.
2. **Deliberate over-requesting.** V2 asks the depot for more than it holds on 88% of days, so the proportional split decides how today's stock is divided between the stores. These "shortage days" are its normal way of shipping, not stock-outs: Store A's fill rate the next day is 96.2%.
3. **Cross-store coordination.** V2 asks for more for Store B when Store A is well stocked. Through the proportional split, that shifts depot stock towards Store B. An order-up-to rule tops up each store on its own and can't express this. Adding the other state values raises the explained variance of V2's Store B request from 0.19 to 0.49; for the settled rule it stays at 0.87.

The nested R² and the direct correlations were added after the run, from the saved logs (`posthoc.md`), because the plan's depot R² models were not nested.

## 2. Robustness table (supplementary)

**Run:** once from `main` at `f5ff514`, SLURM job 2430507, plan `notes/plan-robustness.md`. 50 new years, the same in every setting. Only the Poisson demand means change; the lead times (depot 2 days, Store A 1 day, Store B 3 days), costs and action grid are unchanged. **DQN was trained only on the original demand, and the baselines were tuned only on it. Nothing was retrained or retuned.**

| Setting (Store A, Store B demand mean) | Settled reward | Echelon reward | V2 reward (± seeds) | Fill overall: settled / echelon / V2 | V2 − settled (years better) | V2 − echelon (years better) |
|---|---|---|---|---|---|---|
| Original (20, 10), reference | 96,424 | 96,280 | 96,974 ± 57 | 94.6% / 96.5% / 95.4% | +550 (48 of 50) | +694 (48 of 50) |
| Both demand means −20% (16, 8) | 69,428 | 66,376 | 65,190 ± 963 | 99.3% / 99.7% / 99.7% | **−4,238 (0 of 50)** | **−1,186 (0 of 50)** |
| Both demand means +20% (24, 12) | 106,899 | 110,971 | 107,343 ± 162 | 82.9% / 87.1% / 83.0% | +444 (50 of 50) | **−3,628 (0 of 50)** |
| Store B demand mean 15 (20, 15) | 102,799 | 105,441 | 103,302 ± 616 | 83.4% / 86.4% / 83.8% | +503 (50 of 50) | **−2,139 (0 of 50)** |

**Honest reading: DQN loses under some shifts.**
- **At lower demand** every policy over-supplies. V2 holds the most store stock (12.5 / 14.3 units, against 8.5 / 8.7 for the settled rule) and earns the least.
- **At higher demand** supply is tight. The echelon rule's high system-wide target (120) pulls the most stock through and wins clearly.
- **The link to behaviour:** this fits the behaviour finding that V2 learned a near-constant order tuned to the original demand. It is an interpretation; V2's orders under shift were not logged.
- **Where it's recorded:** a limitation in `notes/report-material/limitations.md`, and Q33 in `notes/open-questions.md`.
- **Update 2026-12-30:** Acar decided Q33 (now D31): stated plainly in the limitations, the headline unchanged, and one sentence in the conclusion.

## 3. Statistics (supplementary to D27)

From the saved per-year results only (`notes/report-material/statistics.md`, `src/paired_stats.py`; numpy and the standard library, checked against textbook values).

| Years | Comparison | Mean difference per year | Bootstrap 95% CI | Paired t-test | Wilcoxon signed-rank | Years better |
|---|---|---|---|---|---|---|
| Test (main comparison) | V2 − settled | +494.1 | [+406.3, +581.9] | t = 11.06, df 49, p = 6.4e-15 | z = 5.98, p = 2.3e-09 | 47 of 50 |
| Test | V2 − echelon | +693.2 | [+608.2, +776.1] | t = 16.27, p = 2.1e-21 | z = 6.15, p = 7.8e-10 | 50 of 50 |
| Holdout (headline) | V2 − settled | +428.6 | [+343.6, +510.1] | t = 9.98, p = 2.2e-13 | z = 5.79, p = 7.0e-09 | 47 of 50 |
| Holdout | V2 − echelon | +685.7 | [+615.2, +755.1] | t = 18.84, p = 4.3e-24 | z = 6.14, p = 8.3e-10 | 49 of 50 |

**Spread across the 5 seeds:**
- **Test years:** std 72, range 97,029–97,181. Per-seed gain over settled +415 to +567; over echelon +614 to +766.
- **Holdout years:** std 48, range 96,783–96,909. Per-seed gain over settled +360 to +486; over echelon +617 to +743.
- **Every seed beats both baselines** on both sets.
- **Facts sheet:** rows 51–60. D27's main presentation (option B) is unchanged; see Q32.

## 4. PRs, files, jobs and releases

| PR | What |
|---|---|
| #28 | Plans first (`notes/plan-behaviour.md`, `notes/plan-robustness.md`, commit `50fb860`); `seeds.behaviour` / `seeds.robustness` in the config; `src/supplementary.py`; `src/paired_stats.py`; the statistics in the facts sheet; tests (seed ranges always patched) |
| #29 | Behaviour results: `archive/behaviour/`, `notes/report-material/behaviour/` |
| #30 | README: the one-time test-year commands are marked as already run; scratch warning |
| #31 | `notes/overnight-report-5.md` (completed after job 2430429) |
| #32 | Robustness results: `archive/robustness/`, `notes/report-material/robustness.md`; limitations, outline, presentation and facts sheet updated |
| #33 | Cleanup: README summary, results table and repo map; `notes/README.md`; removed the superseded `notes/report-outline.md`; `src/__init__.py` docstring; unused imports; Q32, Q33 |
| (this PR) | `notes/overnight-report-6.md`. Merged after the v1.0 tag, as instructed: tag first, then the report |

| Job | What | Node | Elapsed | Result |
|---|---|---|---|---|
| 2430429 | Reproducibility check from a fresh clone, README only (started night 5) | ai05 | 46:41 | Passed: 144 tests, grid search exact, 5 checkpoint scores exact |
| 2430507 | Robustness check, once | ai01 | 1:30 | Completed |
| (login node) | Behaviour analysis, once (evaluation only, D22) | — | 1:05 | Completed |

- **Releases:** `v1.0` (tag on `6252714`, the code, results and report material) pointing to `results-v1` (checkpoints, baseline targets) and `results-v2` (echelon targets, final evaluations, figures).
- **`archive/`:** 152 checksummed files, all verified.
- **Tests on `main`:** 160 passed.

**A mistake tonight:** while filling in report 5, an unquoted heredoc made the shell run backticked text from my strings as commands (`git clone`, `curl` and `sha256sum -c`, all without arguments). Nothing was written or changed; the command hung on `sha256sum -c` reading standard input and was stopped. It was redone with a script file.

## 5. What the team still has to do

1. **Check the course deadlines and requirements** (report, presentation, format, length, code submission) and **split the writing** (#18, still open).
2. **Write the report** from `notes/report-material/outline.md`:
   - Use numbers only from `facts-sheet.md`.
   - Include every item in `deviations.md` and `limitations.md`. The robustness result belongs in the limitations.
   - Write the related-work section (Gijsbrechts et al. 2022, Mnih et al. 2015).
   - Draw Figure 1 (the network diagram).
3. **Make the presentation** from `notes/report-material/presentation.md` (now 9 points, including why DQN wins and the robustness caveat).
4. **Write the LLM-use report** from `notes/report-material/llm-use-log.md`; this report and reports 4–5 add to it.
5. **Acar:**
   - the Section 2 wording (Q16, Q25) and Q10, if wanted. *Update 2026-12-30: decided, the suggested wording is in CLAUDE.md.*
   - whether the supplementary statistics go in the main text or an appendix (Q32). *Update 2026-12-30: decided, appendix only (D27).*

## 6. Open questions

*Update 2026-12-30: Acar decided Q32 (appendix only; recorded in D27) and Q33 (limitations plus one sentence in the conclusion; now D31). Q10, Q16 and Q25 were then resolved with the suggested wording (Q16 and Q25 edit Section 2, with Acar's approval).*

| # | Question | Suggested default |
|---|---|---|
| Q32 | D27 says no formal test; the supplementary tests now exist | Keep D27 in the main text; tests in an appendix or footnote |
| Q33 | DQN's edge is specific to the training demand (robustness) | State it plainly in the limitations; the headline stays |
| Q31 | Holdout vs test years as the headline | Follow D29: holdout headline, test years second |
| Q30 | D23 records CSV-only logging (TensorBoard unused) | Keep; optionally drop `tensorboard` from `requirements.txt` |
| Q16, Q25, Q10 | Stale wording in CLAUDE.md Section 2 and Sections 0/5/6 | Acar approves the suggested wording |
| — | The behaviour analysis's R² models in the plan were not nested for the depot | A nested version from the saved logs is reported (`posthoc.md`); no re-run |
| — | V2's orders under shifted demand were not logged, so the robustness explanation is an inference | Fine for a limitation; logging them would need another planned run on new seeds |
| — | `/home` is still over its hard quota | Free space, or ask the admins for persistent project storage |
| — | #18: who writes what; course requirements | Team |
