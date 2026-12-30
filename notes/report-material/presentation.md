# Presentation material: the story in figures and numbers

In order. These are the figures and numbers to show, not slide text.

1. **The problem.**
   - Figure: network diagram (*to draw*).
   - Numbers:
     - supplier → depot 2 days
     - depot → Store A 1 day (Poisson 20 per day), depot → Store B 3 days (Poisson 10)
     - lost sales
     - +10 per sale; holding 2 per unit at the stores and 1 at the depot
     - 6 observed values; 405 actions; 365-day years; γ = 0.99
2. **The baseline is strong.**
   - Figure: none needed (the grid-search sweep is in `notes/grid-search.md`).
   - Numbers:
     - order-up-to targets 60 / 24 / 32 from 4,608 candidates on 20 tuning years
     - 96,614 per year on the test years, fill rate 94.6%
3. **Untuned DQN fails.**
   - Figure: `archive/dqn_first_run/20261115-070241/learning_curves.png`, or `test_reward_by_seed.png`.
   - Numbers: 67,764 ± 21,110 vs 96,614; worse in all 50 years. Learning peaks at about 83k by 0.2M steps, then degrades.
4. **Reward centering fixes it.**
   - Figure: `archive/report_figures/fig1_centering_effect.png`.
   - Numbers:
     - tuning-year best-checkpoint score: V0 89,730 → V1 96,345 → V2 97,027
     - centering subtracts 264.45 per step, removing a common offset of about 26,000 from every Q-value
5. **The final comparison: DQN wins narrowly against both baselines.**
   - Figure: `archive/report_figures/fig3_paired_differences.png`.
   - Numbers:
     - holdout years (headline): V2 96,852 ± 48, settled 96,423, echelon 96,166
     - V2 is +429 per year (+0.44%) and better in 47 of 50 years vs settled, and +686 (49 of 50) vs echelon
     - test years: +494 (47 of 50) and +693 (50 of 50)
6. **Where the gain comes from.**
   - Figure: `archive/report_figures/fig4_where_the_gain_comes_from.png`.
   - Numbers: V2 keeps 1.5 units at the depot (settled 4.2) and about 4.8 on each shelf (settled about 4.0). It loses 83 fewer sales per year: revenue +834, holding +340, net +494. The echelon rule over-stocks the shelves: net −199.
7. **Caveats.**
   - Figure: none.
   - Numbers:
     - small margin (+0.44%), with paired standard error of about 43
     - 5 seeds; one demand setting
     - finer baseline target steps narrowed the gap to about +159 in an in-sample check
     - test years used twice, hence the holdout

8. **Why it wins** (supplementary).
   - Figure: `notes/report-material/behaviour/fig_action_distributions.png`.
   - Numbers: V2 orders 30 on 86% of days; it asks for more than the depot holds on 88% of days; its Store B request rises from 11.5 to 16.8 units when Store A is well stocked.
9. **But only at the trained demand** (supplementary).
   - Figure: none; use the table in `notes/report-material/robustness.md`.
   - Numbers (only the demand means change; lead times unchanged): with both demand means −20%, V2 − settled is −4,238 per year (0 of 50 years); with both +20%, V2 − echelon is −3,628; with Store B's demand mean at 15 instead of 10, V2 − echelon is −2,139.

Optional backup figure: `archive/report_figures/fig2_tuning_round_curves.png` (all four variants).
