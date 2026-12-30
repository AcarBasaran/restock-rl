# Plan: policy behaviour analysis (supplementary, fixed before the run)

**Supplementary.** This explains *why* DQN wins. It never changes the headline results (D29 holdout, test years). It runs exactly once; the command refuses a second run. Nothing is selected or tuned on these years.

## Seeds
- **Behaviour years: seeds 960000–960019** (20 years), written into `configs/default.yaml` as `seeds.behaviour` before the run.
- **Never used before** (checked 2026-12-30):
  - No source, config, test or script file contains them.
  - The only match for "960000" in the git history is a substring of a timestamp ("1554.960002") in an archived monitor CSV, not a seed.
  - Disjoint from sanity 0–4, tuning 100000–100019, training 200000–200004, test 900000–900049, holdout 950000–950049, robustness 970000–970049 and the random policy's 7,000,000 + seed. `tests/test_supplementary.py` checks this.
- The test years and the holdout years are not used.

## Policies (all fixed before the run)
- **Settled baseline:** 60 / 24 / 32.
- **Echelon baseline:** 120 / 28 / 36.
- **V2's 5 selected checkpoints:** the `results-v1` files, checked by SHA-256 (same list as `notes/q29-plan.md`), greedy, config `configs/tuning_round_1/v2.yaml`.

## What is logged
For every decision day:
- the observation: depot, Store A and Store B stock; the depot order arriving tomorrow; the two Store B shipments on the way
- the depot order and the requested shipments to A and B
- the actual shipments after the proportional split
- the next day's demand, sales and lost sales per store
- the step reward

## Metrics
1. **Order and shipment distributions:** mean, std and frequency of each allowed value, per policy, for the depot order (0–40) and the requested shipments to A and B (0–32). V2 is pooled over its 5 seeds; per-seed means are also given.
2. **Shortage days:** decision days where the requested A + B is more than the depot stock, so the proportional split applies. Per policy:
   - the share of such days
   - the mean shortfall (requested − shipped)
   - **fill rate on the day the short shipment arrives:** Store A the next day, Store B three days later, compared with all other days (pooled sales ÷ demand)
3. **Stock over time (one figure):**
   - **what:** stock at the decision point (end of day, after sales, before shipping) for the depot, Store A and Store B
   - **who:** the settled baseline vs V2 seed 200000
   - **when:** year 960000, three example windows, decision days 50–70, 150–170 and 250–270
4. **Decision patterns: what DQN does that an order-up-to rule can't.** For each decision, the **implied order-up-to level** = own inventory position + requested quantity:
   - depot: stock after today's shipments + the supplier order arriving tomorrow
   - Store A: shelf stock
   - Store B: shelf stock + both shipments on the way

   For an order-up-to rule this level is its fixed target, apart from rounding and the caps. Per policy and decision, the analysis reports:
   - the implied level's mean and std
   - its correlation with each of the 6 observation values
   - the R² of a linear model of the requested quantity on its own inventory position only, against one on all 6 observation values
   - a figure: the implied level against the observation value it correlates with most strongly (by absolute correlation, for V2's depot order), settled vs V2
5. **A plain-words description** of the patterns, written from these numbers after the run.

## Outputs
- `archive/behaviour/`: per-policy decision logs (CSV) and `behaviour.json`. Its presence blocks a re-run.
- `notes/report-material/behaviour/`: tables (`behaviour.md`), figures (`fig_stock_weeks.png`, `fig_action_distributions.png`, `fig_implied_depot_level.png`) and `findings.md`.
- Command, once, from `main`: `python -m src.supplementary behaviour --checkpoint-dir <results-v1 files>`. Evaluation only, on the login node (D22).
