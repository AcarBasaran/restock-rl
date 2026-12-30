### Tuning round 1 on the 20 tuning years (best checkpoint per seed, mean ± std over 3 seeds)

| Variant | 365-day reward | Fill overall | Stock depot | Stock A | Stock B | Lost A / yr | Lost B / yr | Best checkpoint per seed |
|---|---|---|---|---|---|---|---|---|
| V0 (no centering) | 89,730 ± 978 | 96.1% ± 2.4% | 3.2 ± 2.6 | 10.2 ± 0.9 | 9.5 ± 4.0 | 220 ± 89 | 202 ± 179 | 400k, 1600k, 600k |
| V1 + reward centering | 96,345 ± 173 | 95.5% ± 0.6% | 1.1 ± 0.3 | 5.1 ± 0.2 | 5.6 ± 0.7 | 278 ± 20 | 218 ± 50 | 2000k, 300k, 400k |
| **V2 + lr, target, batch** (selected) | 97,027 ± 31 | 95.2% ± 0.4% | 1.3 ± 0.2 | 4.7 ± 0.4 | 4.5 ± 0.1 | 273 ± 34 | 254 ± 12 | 600k, 1000k, 900k |
| V3 + slower exploration | 97,016 ± 14 | 95.6% ± 0.3% | 1.4 ± 0.2 | 5.0 ± 0.1 | 4.7 ± 0.4 | 219 ± 14 | 267 ± 27 | 1100k, 1000k, 1000k |
| Settled baseline (60 / 24 / 32) | 96,525 | 94.7% | 4.2 | 4.0 | 3.7 | 310 | 269 | — |

Selection rule (D16): the best checkpoint per seed by mean tuning-year reward; the best variant by the mean of those. Source: `archive/tuning1/20261123-113951/summary.json`.
