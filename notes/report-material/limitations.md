# Limitations (facts only)

Numbers are from `facts-sheet.md` unless a file is named.

## Small margin
- V2's gain over the settled baseline is **+0.44% on the holdout years** (+429 per year) and **+0.51% on the test years** (+494).
- The year-to-year spread of either policy is larger than the gap: the settled baseline's std over years is 1,067 (holdout) and 1,156 (test).
- The paired comparison is what makes the gap clear. On the same demand the std of the difference is about 300, the standard error 43–45, and V2 is better in 47 of 50 years on both sets.
- No formal significance test was run (D27, option B).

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
