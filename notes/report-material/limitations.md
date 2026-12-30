# Limitations (facts only)

Numbers are from `facts-sheet.md` unless a file is named.

## Small margin
- V2's gain over the settled baseline is **+0.44% on the holdout years** (+429 per year) and **+0.51% on the test years** (+494).
- The year-to-year spread of either policy is larger than the gap: the settled baseline's std over years is 1,067 (holdout) and 1,156 (test).
- The paired comparison is what makes the gap clear. On the same demand the std of the difference is about 300, the standard error 43–45, and V2 is better in 47 of 50 years on both sets.
- The main text uses no formal significance test (D27). Paired t-tests, Wilcoxon signed-rank tests and bootstrap 95% CIs, computed afterwards from the saved per-year results only, go in an appendix only (`statistics.md`).

## Number of seeds
- **5 training seeds** for V2. The spread across seeds is small (± 48 on the holdout years, ± 72 on the test years), but 5 is still a small sample.
- The tuning round compared variants on **3 seeds** each. V2 (97,027 ± 31) and V3 (97,016 ± 14) are a tie in practice; the rule picked V2.
- Training is bit-reproducible only on the same node type (`notes/overnight-report-3.md`).

## Single setting
- One demand setting: Poisson means 20 and 10, lead times 1 / 3 days and 2 days to the depot, prices and costs as in Section 2.
- The result may not carry over to other demand levels, lead times, costs or network sizes.
- One action grid (405 actions, fixed truck sizes).

## Strength of the baselines
- The settled baseline is a simple order-up-to rule: the depot ignores store stock, and the targets move in steps of 10 / 4 (D8, D12).
- The echelon rule tried here is no stronger. It is worse than the settled rule on the tuning, test and holdout years.
- An exploratory check found that **finer target steps** (step 1) help both rules. Against the settled rule with step-1 targets, V2's tuning-year lead shrinks from about +487 to about +159 per year. That check is in-sample (targets picked on the same 20 years) and was not evaluated on any other years (`notes/echelon-exploration.md`).
- Stronger classical policies (e.g. base-stock policies with optimized allocation) were not tried.

## Selection and protocol
- DQN's checkpoints (20 per run) and variant (4) were selected on the same 20 tuning years the baseline was tuned on (D18). Both methods are in-sample there. The test and holdout gaps (+494, +429) are close to the tuning-year gap (+487), so the selection doesn't look inflated.
- **The test years were used twice:** the first run, then V2 (and once for the echelon rule). Nothing was selected on them. The holdout years fix this and are the headline.
- **Small tuning budget:** one round of 4 variants fixed in advance. There was no wider hyperparameter search, and no Double DQN or action masking.
- Training optimizes discounted reward (γ = 0.99); the report metric is undiscounted 365-day profit. Both come from the proposal.
- The learning curves are ε-greedy training reward, so they sit below the greedy scores.

## Robustness to shifted demand (supplementary; `robustness.md`; D31)
- **DQN was trained only on the original demand** (Poisson 20 at Store A, 10 at Store B), and the baselines were tuned only on it. Under shifted demand, with no retraining or retuning, on fresh seeds 970000–970049, **DQN's advantage does not hold.**
- **Only the Poisson demand means change.** The lead times (depot 2 days, Store A 1 day, Store B 3 days), prices, holding costs and action grid are the same as in the main setting.
  - **Both demand means −20%** (A 16, B 8): V2 earns 65,190 against the settled rule's 69,428, so V2 − settled is −4,238 per year and V2 is better in 0 of 50 years; against the echelon rule, −1,186. Every policy over-supplies the lower demand, and V2 holds the most store stock (12.5 / 14.3 units, against 8.5 / 8.7 for the settled rule).
  - **Both demand means +20%** (A 24, B 12): V2 still beats the settled rule (+444, 50 of 50) but loses clearly to the echelon rule (−3,628, 0 of 50).
  - **Store B demand mean 15** (A 20, B 15; Store B's daily demand is Poisson with mean 15 instead of 10, and its lead time is still 3 days): V2 beats the settled rule (+503, 50 of 50) and loses to the echelon rule (−2,139, 0 of 50).
  - **On the original demand** (the same new seeds): V2 +550 vs settled and +694 vs echelon, in line with the headline.
- This is consistent with the behaviour analysis: V2 learned a near-constant depot order (30 on 86% of days, about the original total mean demand of 30 per day), which doesn't adjust to a different demand level. An order-up-to rule reacts through its inventory position. The higher echelon target (120) pulls more stock through when demand is higher. V2's orders under shifted demand were not logged, so this link is an interpretation of the stock and lost-sales numbers, not a measurement.
- **So the result is specific to the demand the policy was trained on.** A DQN would need retraining (or training over a range of demands) to keep its edge, while the order-up-to rules degrade more gracefully.
- **How the report uses this (D31):** stated plainly here, in the limitations, and in one sentence in the conclusion. The headline (holdout years, then test years, both at the original demand) is unchanged.

## Lost data
- The cluster scratch folder was purged, some time between 2026-12-05 and 2026-12-28.
- **Lost:**
  - every checkpoint except the 5 selected V2 ones
  - the first run's intermediate checkpoints
  - the run metadata (checkpoint scores, learning curve) of V2 seeds 200003–4
  - the SLURM logs
- **Survived, now permanent:**
  - all summaries and per-year results
  - the 12 tuning-round runs' metadata, checkpoint scores and learning curves
  - the first-run learning curves
  - all plots
  - the 5 selected V2 checkpoints (release `results-v1`), byte-identical to the ones behind the reported results
- None of the lost data is needed for any number or figure in the report. Rebuilding it would mean retraining (`notes/status-audit.md`, Part 6; `notes/overnight-report-4.md`).

## Team process
- Many design decisions were made provisionally by one team member (Acar), and teammates replied in only a few issues (`deviations.md`, row 7).
