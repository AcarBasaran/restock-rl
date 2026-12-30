# Deviations from the proposal, and why

Everything below differs from the proposal or adds to it. Each one must be reported honestly. "Acar (prov.)" means decided by Acar, provisional, with the team able to object. Since no teammate replied after 30 November, the open items were closed on 30 December with their suggested defaults ("no team objection"). Decision IDs refer to CLAUDE.md Section 3.

## The ones the report must explain

| # | What changed | The proposal said | Why | Decided by | Where recorded |
|---|---|---|---|---|---|
| 1 | **Reward centering:** every training reward has 264.4512 subtracted (the settled baseline's mean daily reward on the tuning years) before the ÷100 scaling. Variants V1–V3 | Nothing; plain DQN | The first run collapsed after exploration ended (67,764 vs 96,614). Without centering, every Q-value carries a large common offset (about 264 / (1 − γ) ≈ 26,000), which drowns out the small differences between actions. In a continuing discounted task with bootstrapped truncation, subtracting a constant leaves the optimal policy unchanged. V0 → V1 lifted the tuning-year score from 89,730 to 96,345 | Acar (prov.), D16 | CLAUDE.md D16; `src/train_dqn.py` (`CenterReward` docstring); `notes/tuning-round-1.md` |
| 2 | **The centering constant comes from the baseline:** it is the baseline's tuning-year mean daily reward | — | Any constant near the average daily reward would serve; this one was at hand. It gives DQN no policy information, but the report should say where the number came from | Acar (prov.), D16 | `configs/default.yaml` (`baseline.tuning_mean_daily_reward`) |
| 3 | **Observation scaling:** each of the 6 values is divided by a fixed constant, `[60, 30, 30, 40, 30, 30]`, with no clipping | Not specified | Network inputs near 1. The constants are each feature's maximum while the tuned baseline runs on the tuning years, rounded up to a multiple of 10. The test years were not used | Acar (prov.), D16 / D30 (Q13) | `configs/default.yaml` (`dqn.obs_scale`) |
| 4 | **Checkpoint selection on the tuning years:** a checkpoint every 100k steps, each scored greedily on the 20 tuning years; the best per seed is kept, then the best variant | Not specified; the first run used final models | The greedy policy oscillated between snapshots in the first run. The tuning years are the same years the baseline's grid search used, so both methods select on the same years. The suggested alternative, a separate validation range, was not used | Acar (prov.), D18 (Q21) | CLAUDE.md D18; `notes/tuning-round-1.md` |
| 5 | **VALAR cluster instead of own computers or Colab:** SLURM jobs on account/partition `ai`, 1–2 CPUs per run, no GPU | "Own computers or Google Colab" | The cluster was available, batch jobs, reproducible environments. Each 2M-step run took about 35–65 min | Acar (prov.), D22 | CLAUDE.md D22; README; `notes/overnight-report-2.md` |
| 6 | **A second baseline: echelon order-up-to.** The depot also counts store stock and shipments to the stores. Same D12 grid search on the tuning years (120 / 28 / 36), evaluated once on the test years and once on the holdout years | One order-up-to baseline | A reader may ask whether a smarter heuristic closes a 0.5% gap (Q28). It doesn't: the echelon rule is worse than the settled one (−199 per year on the test years) | Acar, D28 (Q28; option B + C's extra reference) | CLAUDE.md D28; `notes/echelon-exploration.md`; `archive/echelon_test/` |
| 7 | **Decisions made provisionally by Acar:** D13–D19, D21 (minimum Python), D22, D26, the D16 tuning round, the D18 selection and 5 seeds, the D20 trigger; closed 2026-12-30: D20 (no reduction), D23, D24, D27–D30 | Team decisions | Teammates were asked in #3–#5 and #8–#18. One teammate answered #3–#5; no replies after 30 Nov. Every item says "decided by Acar; team can object" or "no team objection" | Acar | CLAUDE.md Section 3; issues #3–#18 |

## Other changes and additions

| # | What | Why | Decided by | Where |
|---|---|---|---|---|
| 8 | Environment details the proposal left open: delivery-time convention, when stock leaves the depot, holding-cost timing, round-down split, no caps, Poisson starting stock with a mean of one day's demand, reliable supplier | Needed to build the simulator | **Team** (D1–D7, #1) | CLAUDE.md |
| 9 | Step-to-day mapping: `reset()` gives the day-0 decision; a year counts holding on days 0–364 and sales on days 1–365 | A Gymnasium step needs a boundary | Acar (prov.), D26 | CLAUDE.md |
| 10 | Baseline details: the depot counts only its own stock and supplier pipeline; stores top up; truck-size rounding (depot 10, stores 4, ties up); grid ranges and 20 tuning years | Simple, same action grid as DQN | Acar during planning with an objection window, recorded DECIDED (D8–D12, #2) | CLAUDE.md |
| 11 | Reward ÷100 during training only; everything reported in true units | Q-value scale | Acar (prov.), D17 | CLAUDE.md |
| 12 | **A tuning round** (V0–V3, fixed in advance, 3 seeds × 2M steps). V2 = V1 + learning rate 5e-5, target update every 20,000 steps, batch 128 | The first run failed; the proposal's fallback was a scope reduction | Acar (prov.), D16, D20 | `notes/tuning-round-1.md` |
| 13 | **No scope reduction** (fewer actions / distribution only): never triggered | Tuned DQN beat the baseline | Acar, D20 | CLAUDE.md D20 |
| 14 | V2 extended from 3 to 5 seeds **after** its 3-seed test result was seen. Same code, config, steps and selection rule; nothing re-selected | D18 asks for 5 seeds | Acar (prov.), D18 (Q26) | `notes/tuning-round-1.md` |
| 15 | **The test years were used twice:** for the first run, then for V2. Nothing was selected on them. Mitigation: fresh **holdout years** (950000–950049), evaluated once with a plan fixed in advance; they are the headline | Clean final check | Acar, D29 (Q29) | `notes/q29-plan.md`; `archive/holdout/` |
| 16 | Extra metric: lost sales per store per year | Easier to read | Acar (prov.), D19 (1 vote agrees) | CLAUDE.md D19 |
| 17 | 2M training steps per seed. One teammate voted for 500k first; every V2 seed's best checkpoint came after 500k | Budget | Acar (prov.), D15 | #3 |
| 18 | Python ≥ 3.12 and pinned versions | Identical random demand for everyone | Acar (prov.), D21 | CLAUDE.md |
| 19 | Logging: CSV only (TensorBoard installed but unused) | What was needed | Acar, D23 | CLAUDE.md |
| 20 | Results kept in `archive/` and GitHub releases, an exception to "never commit results" | Cluster scratch was purged | Acar (2026-12-30) | CLAUDE.md Section 6 |
