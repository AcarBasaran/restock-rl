# Policy behaviour (supplementary; seeds 960000–960019, 20 years)

Plan: `notes/plan-behaviour.md`. Data: `archive/behaviour/`. This explains the headline result; it never changes it.

## 1. Orders and shipments

| Policy | Depot order: mean (std) | Ship request A: mean (std) | Ship request B: mean (std) |
|---|---|---|---|
| Settled (60/24/32) | 28.47 (5.63) | 20.41 (3.83) | 10.09 (3.11) |
| Echelon (120/28/36) | 29.07 (6.42) | 22.48 (4.78) | 11.43 (3.63) |
| V2 DQN (5 seeds pooled) | 28.71 (3.57) | 26.73 (5.44) | 13.62 (5.79) |

V2 per seed (mean depot order / request A / request B): 200000: 28.55 / 26.48 / 13.41; 200001: 28.79 / 28.98 / 14.89; 200002: 28.52 / 24.81 / 12.69; 200003: 28.81 / 26.77 / 13.44; 200004: 28.88 / 26.60 / 13.68

**Depot order: share of decision days per value**

| Policy | 0 | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|
| Settled (60/24/32) | 0.0% | 0.2% | 24.0% | 66.6% | 9.2% |
| Echelon (120/28/36) | 0.0% | 0.5% | 24.0% | 59.6% | 15.8% |
| V2 DQN (5 seeds pooled) | 0.0% | 0.1% | 13.4% | 85.8% | 0.7% |

**Requested shipment to A: share of decision days per value**

| Policy | 0 | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 |
|---|---|---|---|---|---|---|---|---|---|
| Settled (60/24/32) | 0.1% | 0.0% | 0.7% | 5.4% | 19.3% | 31.5% | 43.0% | 0.0% | 0.0% |
| Echelon (120/28/36) | 0.0% | 0.1% | 0.4% | 3.8% | 14.5% | 25.8% | 25.2% | 30.3% | 0.0% |
| V2 DQN (5 seeds pooled) | 0.0% | 0.0% | 0.6% | 1.3% | 6.0% | 10.3% | 22.1% | 21.8% | 37.8% |

**Requested shipment to B: share of decision days per value**

| Policy | 0 | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 |
|---|---|---|---|---|---|---|---|---|---|
| Settled (60/24/32) | 0.1% | 8.0% | 40.1% | 43.9% | 7.4% | 0.3% | 0.1% | 0.1% | 0.0% |
| Echelon (120/28/36) | 0.1% | 4.9% | 30.1% | 42.4% | 19.8% | 2.4% | 0.1% | 0.1% | 0.1% |
| V2 DQN (5 seeds pooled) | 1.2% | 5.6% | 13.0% | 44.3% | 20.5% | 5.3% | 5.1% | 3.9% | 1.2% |

## 2. Shortage days (requested A + B > depot stock, so the split applies)

| Policy | Share of days | Mean shortfall (units) | Fill A on arrival: shortage / other days | Fill B on arrival: shortage / other days |
|---|---|---|---|---|
| Settled (60/24/32) | 41.7% (3045) | 5.1 | 92.6% / 97.8% | 92.1% / 93.5% |
| Echelon (120/28/36) | 62.9% (4595) | 7.8 | 95.3% / 99.6% | 95.3% / 98.0% |
| V2 DQN (5 seeds pooled) | 87.6% (31960) | 13.4 | 96.2% / 98.6% | 94.1% / 96.9% |

Fill rate on the day the decision's shipment arrives: Store A the next day, Store B three days later.

## 3. Implied order-up-to levels (own position + requested quantity)

| Policy | Location | Mean (std) | R²: own position only | R²: all 6 observation values | Strongest correlation with another value |
|---|---|---|---|---|---|
| Settled (60/24/32) | depot | 61.1 (2.3) | 0.832 | 0.658 | store_a (-0.14) |
| Settled (60/24/32) | store_a | 24.4 (1.0) | 0.936 | 0.936 | store_a (+0.11) |
| Settled (60/24/32) | store_b | 32.5 (1.1) | 0.874 | 0.875 | store_b (+0.03) |
| Echelon (120/28/36) | depot | 60.4 (6.2) | 0.244 | 0.765 | depot_pipe (+0.55) |
| Echelon (120/28/36) | store_a | 28.4 (1.0) | 0.955 | 0.955 | store_a (+0.08) |
| Echelon (120/28/36) | store_b | 36.5 (1.1) | 0.906 | 0.906 | depot (+0.02) |
| V2 DQN (5 seeds pooled) | depot | 58.8 (4.2) | 0.071 | 0.398 | depot_pipe (+0.54) |
| V2 DQN (5 seeds pooled) | store_a | 31.6 (5.3) | 0.192 | 0.277 | store_a (+0.39) |
| V2 DQN (5 seeds pooled) | store_b | 37.1 (5.5) | 0.192 | 0.493 | store_a (+0.54) |

Observation values: depot, store_a, store_b (stock), depot_pipe (supplier order arriving tomorrow), b_pipe1 / b_pipe2 (Store B shipments arriving in 1 / 2 days).
