# Behaviour: post-hoc checks from the saved logs

Computed by `python -m src.supplementary behaviour-posthoc` from `archive/behaviour/*_decisions.csv`; no policy was run. These checks were added after the run. The plan's depot R² models were not nested (the depot position uses today's shipments, which are not among the 6 observation values), so a nested model is added here.

| Policy | R² own position → own + 6 values: depot order | request A | request B | corr(order, depot position) | corr(request B, Store A stock) | corr(request A, Store B stock) | Mean (requested A+B) ÷ depot stock | Days requesting 32 for A | Mean request B when Store A ≤ 2 / ≥ 8 |
|---|---|---|---|---|---|---|---|---|---|
| Settled | 0.83 → 0.85 | 0.94 → 0.94 | 0.87 → 0.87 | -0.91 | -0.01 | -0.13 | 1.00 | 0.0% | 10.3 / 10.1 |
| Echelon | 0.24 → 0.76 | 0.96 → 0.96 | 0.91 → 0.91 | -0.49 | -0.19 | -0.16 | 1.19 | 0.0% | 12.6 / 10.6 |
| V2 DQN (5 seeds pooled) | 0.07 → 0.40 | 0.19 → 0.28 | 0.19 → 0.49 | -0.27 | +0.34 | -0.19 | 1.39 | 37.8% | 11.5 / 16.8 |
