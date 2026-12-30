# Why DQN wins: behaviour findings (supplementary)

**Source:** 20 fresh behaviour years (seeds 960000–960019), run once from `main` at `f24c6fb` (plan: `notes/plan-behaviour.md`). Tables are in [`behaviour.md`](behaviour.md) and the post-hoc checks in [`posthoc.md`](posthoc.md); the raw decision logs are in `archive/behaviour/`. This explains the headline result; it doesn't change it.

## In plain words

1. **DQN runs the depot as a steady pass-through.**
   - V2 orders 30 units (about the total mean daily demand, 20 + 10) on 86% of days, 20 on 13%, and almost never 40. The settled rule orders 40 on 9% of days.
   - V2's order hardly reacts to the depot's own inventory position: correlation −0.27, against −0.91 for the settled rule. Its position explains only 7% of the variation in its order, against 83% for the settled rule.
   - **The pattern:** whatever arrives from the supplier, V2 sends straight on to the stores. Its end-of-day depot stock is the lowest of the three policies (1.5 units, against 4.2 for the settled rule).
2. **DQN asks for more than the depot holds and lets the proportional split allocate.**
   - V2 requests on average 1.39× the depot's stock (the settled rule 1.00×). It asks for the maximum 32 units for Store A on 38% of days, which the settled rule never does.
   - So the split rule applies on 88% of V2's decision days (settled rule: 42%; echelon rule: 63%), with a mean shortfall of 13.4 units.
   - This is not running out by accident. It is how V2 empties the depot into the stores every day, in the ratio of its two requests.
3. **Its shortage days are harmless.** On V2's shortage days, the next-day fill rate at Store A is 96.2%; on the settled rule's shortage days it is 92.6% (Store B three days later: 94.1% vs 92.1%). Under the settled rule a shortage day is a real stock-out risk; under V2 it is the normal way of shipping.
4. **DQN coordinates the two stores, which an order-up-to rule can't.**
   - V2 requests much more for Store B when Store A is well stocked: 16.8 units on average when Store A holds 8 or more, and 11.5 when it holds 2 or fewer (correlation +0.34).
   - The settled rule's Store B request ignores Store A entirely: 10.1 vs 10.3 units, correlation −0.01. Each store is topped up on its own.
   - Because the depot splits its stock in proportion to the requests, raising the Store B request when Store A is fine moves more of today's depot stock to Store B. That is a cross-store allocation rule.
   - The other observation values explain much more of V2's decisions than its own inventory position does: for the Store B request, R² rises from 0.19 to 0.49 when they are added. For the settled rule they add almost nothing (0.87 → 0.87).
5. **The net effect** matches the headline gain decomposition: less stock at the depot (cost 1 per unit per day), a little more on the store shelves (cost 2), and fewer lost sales, mostly at Store A.
   - **V2:** more revenue than the extra holding cost.
   - **Echelon rule:** also sends more to the stores, but overshoots on the shelves (about 5.9 units, against V2's 4.8).
6. **The stock-over-time figure** (`fig_stock_weeks.png`) shows the depot under V2 holding about one supplier delivery before shipping (21–31 units in the windows shown), then being emptied. Under the settled rule it swings between about 21 and 41. The store stocks of the two policies look alike day to day; the difference is in the averages above.

## Limits of this analysis
- It is descriptive: 20 years, one draw of demand per year, correlations and linear R², not causal tests.
- The implied-level correlations are partly mechanical: they include the requested quantity, which is capped at 32, and the inventory position. The direct correlations in `posthoc.md` don't have this issue.
- The nested R² and the direct correlations were added after the run (`posthoc.md`) because the plan's depot R² models were not nested. They use the saved logs only.
