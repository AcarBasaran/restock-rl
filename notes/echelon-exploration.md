# Echelon order-up-to: exploratory input for #9 (Q28)

**Exploratory, not a decision.** This is data for the team vote in #9. The settled baseline (D8–D12, targets 60 / 24 / 32) is unchanged and stays the main comparison. Only the 20 tuning years were used. **The test years were not touched.**

**In short (20 tuning years):**
1. On the D12 grid, the echelon rule is slightly **worse** than the settled rule: 96,297 vs 96,525.
2. Finer target steps (step 1 instead of 10 / 4) help **both** rules by about +330 to +400. With them, the settled rule reaches 96,852.
3. V2 (97,011) stays ahead of everything. Against the finer-step settled rule, though, its lead is only about +159 per year (better in 15 of 20 years), and that comparison flatters the settled rule because its targets were picked on the same years.

## The question

Q28 asks whether the settled order-up-to rule is strong enough to support a 0.5% claim. DQN's gain comes from holding less at the depot and more on the store shelves, and the settled depot rule (D8) ignores store stock. So the obvious stronger heuristic is a depot rule that does count the stores. Does it close the gap?

## What was built

- **Echelon rule.** The depot orders up to a target counting:
  - depot stock after today's shipments
  - supplier orders on the way
  - both store shelves
  - all depot→store shipments on the way, including today's

  Today's shipments only move units from the depot into the store pipeline, so they don't change this number. Everything else is exactly as in the settled baseline: store top-up (D9), rounding to truck sizes (D10), and the proportional split (D11).
- **Code:**
  - `src/echelon_baseline.py` (new; `src/baseline.py` is untouched)
  - `configs/echelon_exploration.yaml` (grid ranges, tuned targets)
  - `tests/test_echelon_baseline.py`: 13 tests, including a hand-traced decision, the store rule matching the settled one, and a guard that only the tuning seeds are ever requested
- **Tuning: the same procedure as D12.**
  - Same ranges: depot 30–200 step 10, stores 20–80 step 4.
  - Full grid of 4,608 candidates.
  - The same 20 tuning years (100000–100019) for every candidate.
  - Highest mean undiscounted 365-day reward wins.
  - A range is widened automatically if its best value lands on the edge. None did.
  - SLURM job 2124228 (commit `26e0008`, 4 cores, 1 min 33 s).
- **Comparison:** `python -m src.echelon_baseline compare --v2-run-dirs …` on the login node, about 70 s. It evaluates the settled rule, the echelon rule and V2's 5 selected checkpoints on the same tuning years. Re-scoring the V2 checkpoints reproduced their stored tuning scores exactly. Before evaluating anything, it refuses any folder that is not a V2 run: it checks the variant, the exact V2 config, the full 2M steps, selection on the tuning years, and that no training seed appears twice.

## Result (20 tuning years)

| Metric | V2, mean ± std over 5 seeds | Settled baseline (60 / 24 / 32) | Echelon (120 / 28 / 36) |
|---|---|---|---|
| 365-day reward | **97,011 ± 45** | 96,525 | 96,297 |
| Fill rate A / B / overall | 96.6% / 93.3% / 95.5% | 95.7% / 92.7% / 94.7% | 96.9% / 95.9% / 96.6% |
| Average stock depot / A / B | 1.4 / 4.9 / 4.7 | 4.2 / 4.0 / 3.7 | 2.4 / 6.0 / 5.8 |
| Lost sales per year A / B | 248 / 247 | 310 / 269 | 224 / 151 |
| Revenue per year | 104,564 | 103,721 | 105,754 |
| Holding cost per year | 7,553 | 7,196 | 9,457 |

**Paired differences** (same tuning year):

| | Mean per year | Std over years | Years better |
|---|---|---|---|
| Echelon − settled | **−227** | 273 | 5 of 20 |
| V2 − echelon | **+714** | 276 | 20 of 20 (each seed: 20 of 20, +644 to +764) |
| V2 − settled | +487 | 278 | 18 of 20 |

**Echelon top candidates:**

| Depot | A | B | Reward |
|---|---|---|---|
| 120 | 28 | 36 | 96,297 |
| 120 | 32 | 36 | 96,158 |
| 120 | 28 | 32 | 96,055 |
| 120 | 24 | 32 | 96,032 |

The peak is clearly inside every range. Depot target 110: 94.9k · 120: 96.3k · 130: 94.4k.

## What it means

- **The echelon rule does what it was built for.** It loses about 200 fewer sales per year than the settled rule (−86 at A, −117 at B), worth +2,034 in revenue. But it does this by keeping more stock on the store shelves (about 6 units instead of 4, at 2 per unit per day), which costs +2,261 in holding. **Net: −227 per year**, and it is worse in 15 of 20 years.
- **V2 finds a better balance than either rule.** It holds the least at the depot and a moderate amount on the shelves. It loses more sales than the echelon rule but pays far less holding cost, and beats it in every tuning year.
- **On the D12 grid, the echelon rule doesn't close the gap.** On the tuning years it is slightly weaker than the settled rule. But see the next section: grid resolution matters more than the choice between these two rules.

## Supplementary check: finer target steps (both rules)

This is not the D12 procedure. Q28 also says the targets move in coarse steps (depot 10, stores 4), and the reward is steep around the optimum (echelon depot 110: 94.9k, 120: 96.3k, 130: 94.4k; settled depot 50: 88.3k, 60: 96.5k, 70: 94.1k). So I re-searched **both** rules with step 1 around their grid optimum:
- depot target ±10, store targets ±4
- 1,701 candidates per rule, on the same 20 tuning years
- the same edge-widening rule, which wasn't needed

The run was `python -m src.echelon_baseline fine-check` (SLURM job 2124257, commit `ae37ac4`, 1 min 15 s). The comparison was re-run with `--extra settled:59,26,33 echelon:117,26,33`.

| Rule (20 tuning years) | D12 grid targets → reward | Step-1 targets → reward | Gain from finer steps |
|---|---|---|---|
| Settled | 60 / 24 / 32 → 96,525 | **59 / 26 / 33 → 96,852** | +327 (better in 15 of 20 years) |
| Echelon | 120 / 28 / 36 → 96,297 | **117 / 26 / 33 → 96,692** | +395 |
| V2, 5 seeds | — | 97,011 | — |

| Paired, same tuning year | Mean per year | Std over years | Years better | Per seed |
|---|---|---|---|---|
| V2 − settled, D12 targets | +487 | 278 | 18 of 20 | — |
| **V2 − settled, step-1 targets** | **+159** | 314 | 15 of 20 | +90 to +209, each better in 13–15 of 20 |
| V2 − echelon, step-1 targets | +319 | 312 | 16 of 20 | +249 to +369 |
| Echelon − settled, both step-1 | −160 | — | — | — |

- **Finer target steps help both rules more than the echelon change does.** With step-1 targets the settled rule moves towards V2's pattern: less at the depot (3.1 vs 4.2), more on Store A's shelf (5.0 vs 4.0), and fewer lost sales (247 / 250 vs 310 / 269).
- **V2 is still ahead on the tuning years, but by much less:** about +159 per year (about 0.16%) instead of +487. Every seed is still ahead.
- **This number is optimistic for the settled rule.** Its step-1 targets were picked from 1,701 candidates on the same 20 years they are scored on, and the top candidates are within about 60 of each other. Some of the +327 is likely luck on these particular years. V2's checkpoints were also picked on these years (20 checkpoints × 4 variants), so neither side is out-of-sample. How much of the gap survives on other years can't be told without using the test years, which needs a team decision.
- **For #9:** the "coarse grid steps" part of Q28 matters more than the "depot ignores store stock" part. If the team wants a stronger reference, the cheapest is the **settled rule with finer target steps**. That is a D12 question (grid resolution), not a change to D8–D11.

## Limits

- **In-sample numbers.** All targets and checkpoints were chosen on these same 20 years, so every number in this note is optimistic in the same way. The settled baseline's tuning-year gap to V2 (+487) matched its test-year gap (+494), but the echelon rule has not been evaluated on any other years. Evaluating it on the test years would be a team decision (#9, option C).
- **20 years.** The standard error of a paired 20-year difference is about 275–315 / √20 ≈ 60–70. So −227, +487 and +714 are clear, +159 is about 2 standard errors, and differences of a few dozen are not distinguishable.
- **No decision made.** `src/baseline.py`, `configs/default.yaml` and the settled targets are unchanged, and nothing is merged.

## Files (results not committed)

- `results/echelon/20261128-222559_grid.csv`, `_best.json`: the full echelon grid.
- `results/echelon/20261128-223614_compare.json`: the comparisons above, with per-seed and paired numbers, including the step-1 targets. An earlier run without the extra targets is in `20261128-222931_compare.json`, with identical numbers for the shared parts.
- `results/echelon/20261128-223329_fine_check.json`, `_fine_settled.csv`, `_fine_echelon.csv`: the step-1 searches.
