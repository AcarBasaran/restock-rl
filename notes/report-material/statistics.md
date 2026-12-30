# Paired statistics (supplementary; appendix only)

From the **saved** per-year results only; nothing was re-evaluated. **These tests go in an appendix only (D27).** The main text keeps the plain results table (seed spread, paired per-year difference, years better) with no formal test. Each test treats the 50 years as independent pairs (same demand for both policies, V2 averaged over its 5 seeds). The bootstrap resamples years 10,000 times with a fixed RNG seed (0). Computed by `src/paired_stats.py` (numpy and the standard library; checked against textbook t-distribution values in `tests/test_paired_stats.py`).

| Years | Comparison | Mean difference per year | Bootstrap 95% CI | Paired t-test | Wilcoxon signed-rank | Years better |
|---|---|---|---|---|---|---|
| Test (main comparison) | V2 − settled | +494.1 | [+406.3, +581.9] | t = 11.06, df 49, p = 6.4e-15 | W+ = 1257 (n = 50), z = 5.98, p = 2.3e-09 | 47 of 50 |
| Test (main comparison) | V2 − echelon | +693.2 | [+608.2, +776.1] | t = 16.27, df 49, p = 2.1e-21 | W+ = 1275 (n = 50), z = 6.15, p = 7.8e-10 | 50 of 50 |
| Holdout (headline, D29) | V2 − settled | +428.6 | [+343.6, +510.1] | t = 9.98, df 49, p = 2.2e-13 | W+ = 1238 (n = 50), z = 5.79, p = 7.0e-09 | 47 of 50 |
| Holdout (headline, D29) | V2 − echelon | +685.7 | [+615.2, +755.1] | t = 18.84, df 49, p = 4.3e-24 | W+ = 1274 (n = 50), z = 6.14, p = 8.3e-10 | 49 of 50 |

**Spread across the 5 V2 seeds** (each seed's 50-year mean reward and its mean difference against each baseline):

| Years | Per-seed mean reward | Std over seeds | Min – max | Per-seed difference vs settled | Per-seed difference vs echelon |
|---|---|---|---|---|---|
| Test | 97,036 / 97,181 / 97,166 / 97,029 / 97,129 | 72 | 97,029 – 97,181 | +422 / +567 / +552 / +415 / +514 | +621 / +766 / +751 / +614 / +714 |
| Holdout | 96,854 / 96,909 / 96,880 / 96,783 / 96,833 | 48 | 96,783 – 96,909 | +431 / +486 / +457 / +360 / +410 | +688 / +743 / +714 / +617 / +667 |
