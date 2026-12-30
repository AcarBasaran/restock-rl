# Report material

Raw material for the final report and the presentation: facts, tables, figures and lists. **No report prose**; the team writes the report. Everything here comes from saved data (`archive/`, `notes/data/test-years/`) plus the two one-time evaluations of 2026-12-30 (echelon baseline on the test years; the holdout run).

| File | What |
|---|---|
| [`facts-sheet.md`](facts-sheet.md) | Every number the report should quote, with its source file. Generated; don't edit by hand |
| [`tables/main_table_holdout_years.md`](tables/main_table_holdout_years.md) | **Headline table (D29):** settled vs echelon vs V2 on the 50 holdout years |
| [`tables/main_table_test_years.md`](tables/main_table_test_years.md) | The same table on the 50 test years (second result; what all earlier notes quote) |
| [`tables/tuning_round_table.md`](tables/tuning_round_table.md) | V0–V3 on the tuning years |
| [`tables/first_run_table.md`](tables/first_run_table.md) | The failed first run on the test years |
| [`tables/final_comparison.csv`](tables/final_comparison.csv) | The main tables as CSV |
| Figures in [`../../archive/report_figures/`](../../archive/report_figures/) | 1: V0 vs V1 (reward centering); 2: V0–V3; 3: per-year differences; 4: stock, lost sales and profit contributions |
| [`deviations.md`](deviations.md) | What we did differently from the proposal, why, and who decided |
| [`limitations.md`](limitations.md) | Limitations, as facts |
| [`outline.md`](outline.md) | Section headings with fact bullets, and which table or figure goes where |
| [`presentation.md`](presentation.md) | The figures and numbers that tell the story, in order |
| [`llm-use-log.md`](llm-use-log.md) | What was done with Claude Code: raw material for the LLM-use report |
| [`statistics.md`](statistics.md) | Supplementary: paired t-test, Wilcoxon signed-rank and bootstrap 95% CIs (test and holdout years), and the spread across seeds |
| [`behaviour/`](behaviour/) | Supplementary: why DQN wins: findings, tables, post-hoc checks, 3 figures (seeds 960000–960019) |
| [`robustness.md`](robustness.md) | Supplementary: the same models and targets under shifted demand (seeds 970000–970049); DQN loses under some shifts |
| [`proposal-commitments.md`](proposal-commitments.md) | Proposal commitments: done, changed or not done, with evidence |

**Regenerate** the tables, figures and facts sheet (seconds; no policy is run):

```bash
.venv/bin/python -m src.report_material
```

**Conventions**
- All rewards are true units: undiscounted profit per 365-day year.
- Baselines are shown as value (± std over years). V2 is shown as mean ± std over its 5 seeds.
- Fill rates are pooled over years (D30).
- Paired differences use the same year for both policies, with V2 averaged over its seeds (D27).
- Seeds: tuning 100000–100019, test 900000–900049, holdout 950000–950049.
