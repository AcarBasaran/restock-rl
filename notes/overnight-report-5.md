# Overnight report 5: decisions closed, echelon and holdout results, report material (2026-12-30)

*Completed at the start of night 6, after the reproducibility job (2430429) finished.*

Unattended night, pre-approved by Acar: branches, commits, pushes, PRs, merging own PRs after the full test suite passes, and closing decision issues whose items are all DECIDED. The settled spec (Section 2) is unchanged. The 5 V2 checkpoints and the settled baseline were **not** re-evaluated on the test years, and nothing was selected or tuned on test or holdout years.

## In short

- **All open decisions are closed** with their suggested defaults (D20, D23, D24, D27–D30). Eight decision issues are closed with summaries; only #18 (report split and course requirements) stays open.
- **The echelon baseline** (120 / 28 / 36, tuned on the tuning years) was evaluated **once** on the test years: **96,415**, worse than the settled baseline (96,614). V2 beats it in **50 of 50** test years (+693 per year).
- **The holdout run (Q29/D29)** was planned and committed before running, then run **once** on fresh seeds 950000–950049. V2 **96,852 ± 48**, settled 96,423, echelon 96,166. **DQN still wins:** +429 per year vs settled (47 of 50 years) and +686 vs echelon (49 of 50).
- **The report material is ready** in `notes/report-material/`: tables, 4 figures, a generated facts sheet, deviations, limitations, outline, presentation sequence and LLM-use log.
- **Release `results-v2`** holds the echelon targets, the final evaluations and the figures. Checksums verified.
- **The reproducibility check passed** (SLURM job 2430429). A fresh clone that follows only the README installs cleanly and passes every test. It reproduces the grid search exactly (60 / 24 / 32), and the 5 release checkpoints reproduce their archived tuning-year scores exactly. Nothing was evaluated on the test years.

## 1. Decisions closed

Recorded in CLAUDE.md Section 3 and the README (PR #23) as "DECIDED (provisional, decided by Acar; no team objection)":

| ID | Was | Recorded | Issue |
|---|---|---|---|
| D20 | Which reduction (OPEN) | None: the trigger never fired | #4, #16 C5 |
| D23 | Logging (OPEN) | CSV only, which is what was implemented. The listed default (TensorBoard + CSV) was never enabled; see Q30 | — |
| D24 | Ownership (OPEN) | Never assigned; Acar implemented the code | #5 |
| D27 | Q27 | Option B: seed spread, paired per-year difference, years better; no formal test | #8 |
| D28 | Q28 | Option B, plus the echelon policy as a second baseline (option C's extra reference) | #9 |
| D29 | Q29 | Option B: fresh holdout seeds 950000–950049, run once, as the headline | #17 |
| D30 | Q2, Q3, Q6, Q7, Q12, Q13, Q22 | Option A: keep what is implemented | #10 |

- **Issues closed with a summary comment:** #3, #4, #5, #8, #9 (with the echelon result), #10, #16 and #17 (with the holdout result).
- **Still open:** #18 (who writes what; course deadlines and format).
- **Housekeeping (PR #22):** CLAUDE.md Section 6 now lists `archive/` as an allowed exception to "never commit results/ or logs", and the status table from #11 is refreshed. PR #21 merged overnight report 4.

## 2. The echelon result (Step 2, D28)

- **Targets:** depot 120, Store A 28, Store B 36. They were already tuned in PR #13 by the same D12 grid search on the tuning years (job 2124228), so no new tuning was needed.
- **Evaluation:** once on the 50 test years, with `python -m src.final_eval echelon-test` from `main` at `86dc61d`. Only the echelon policy ran; the settled baseline and V2 come from the saved per-year CSVs.
- **Results:** in `archive/echelon_test/`. That folder now blocks any re-run.

| | Tuning years (20) | Test years (50) | Holdout years (50) |
|---|---|---|---|
| Echelon − settled, per year | −227 | −199 (echelon better in 16 of 50) | −257 (13 of 50) |
| V2 − echelon, per year | +714 (20 of 20) | **+693 (50 of 50)** | **+686 (49 of 50)** |

**Does DQN still win? Yes, honestly and clearly.** The echelon rule loses far fewer sales (overall fill rate 96.5% vs 94.6%; revenue +2,030 per year) but keeps about 2 more units on each store shelf (holding +2,229), so its net is −199. DQN keeps the least stock at the depot (1.5) and moderate stock on the shelves (4.8). **Remaining caveat:** the exploratory step-1 target check (in-sample, tuning years only) narrowed V2's lead over the settled rule to about +159 per year. It was never evaluated out of sample.

## 3. Final comparison

**Holdout years 950000–950049 (headline, D29).** Run once from `main` at `86dc61d` following `notes/q29-plan.md` (committed first, `e6f3dda`); results in `archive/holdout/`.

| Metric | Settled baseline (60 / 24 / 32) | Echelon baseline (120 / 28 / 36) | V2 DQN, 5 seeds |
|---|---|---|---|
| 365-day reward | 96,423 (± 1,067) | 96,166 (± 1,221) | 96,852 ± 48 |
| Fill rate Store A | 95.7% (± 0.5%) | 96.8% (± 0.4%) | 96.5% ± 0.5% |
| Fill rate Store B | 92.9% (± 0.9%) | 96.0% (± 0.8%) | 93.4% ± 0.6% |
| Fill rate overall | 94.7% (± 0.5%) | 96.6% (± 0.4%) | 95.5% ± 0.5% |
| Average stock depot | 4.24 (± 0.34) | 2.40 (± 0.19) | 1.48 ± 0.29 |
| Average stock Store A | 3.97 (± 0.26) | 5.94 (± 0.32) | 4.88 ± 0.38 |
| Average stock Store B | 3.91 (± 0.37) | 5.95 (± 0.42) | 4.92 ± 0.33 |
| Lost sales per year, Store A | 317.9 (± 42.0) | 233.3 (± 31.8) | 255.3 ± 40.2 |
| Lost sales per year, Store B | 259.1 (± 36.3) | 144.0 (± 29.9) | 239.7 ± 20.4 |

Baselines: value (± std over years). V2: mean ± std over the 5 seeds of each seed's value. Fill rates are pooled over years (D30); lost sales are per year.

| Paired, same year | Mean difference per year | Std over years | Std error | Years better |
|---|---|---|---|---|
| V2 − settled | +428.6 | 303.7 | 43.0 | 47 of 50 |
| V2 − echelon | +685.7 | 257.3 | 36.4 | 49 of 50 |
| Echelon − settled | -257.1 | 357.3 | 50.5 | 13 of 50 |

| V2 seed | 365-day reward | vs settled: mean diff, years better | vs echelon: mean diff, years better |
|---|---|---|---|
| 200000 | 96,853.7 | +430.7, 45 of 50 | +687.8, 48 of 50 |
| 200001 | 96,908.6 | +485.6, 46 of 50 | +742.7, 50 of 50 |
| 200002 | 96,879.6 | +456.6, 46 of 50 | +713.7, 49 of 50 |
| 200003 | 96,783.0 | +360.0, 42 of 50 | +617.1, 49 of 50 |
| 200004 | 96,833.1 | +410.1, 41 of 50 | +667.2, 50 of 50 |

**Test years 900000–900049 (second result).**

| Metric | Settled baseline (60 / 24 / 32) | Echelon baseline (120 / 28 / 36) | V2 DQN, 5 seeds |
|---|---|---|---|
| 365-day reward | 96,614 (± 1,156) | 96,415 (± 1,275) | 97,108 ± 72 |
| Fill rate Store A | 95.6% (± 0.6%) | 96.8% (± 0.5%) | 96.5% ± 0.6% |
| Fill rate Store B | 92.7% (± 0.9%) | 95.9% (± 0.7%) | 93.2% ± 0.6% |
| Fill rate overall | 94.6% (± 0.5%) | 96.5% (± 0.4%) | 95.4% ± 0.5% |
| Average stock depot | 4.21 (± 0.39) | 2.38 (± 0.22) | 1.46 ± 0.27 |
| Average stock Store A | 3.96 (± 0.28) | 5.90 (± 0.33) | 4.83 ± 0.39 |
| Average stock Store B | 3.81 (± 0.35) | 5.84 (± 0.43) | 4.79 ± 0.35 |
| Lost sales per year, Store A | 323.2 (± 45.0) | 236.6 (± 38.9) | 256.8 ± 42.2 |
| Lost sales per year, Store B | 266.9 (± 38.5) | 150.4 (± 29.0) | 249.9 ± 22.2 |

Baselines: value (± std over years). V2: mean ± std over the 5 seeds of each seed's value. Fill rates are pooled over years (D30); lost sales are per year.

| Paired, same year | Mean difference per year | Std over years | Std error | Years better |
|---|---|---|---|---|
| V2 − settled | +494.1 | 315.9 | 44.7 | 47 of 50 |
| V2 − echelon | +693.2 | 301.2 | 42.6 | 50 of 50 |
| Echelon − settled | -199.0 | 375.6 | 53.1 | 16 of 50 |

| V2 seed | 365-day reward | vs settled: mean diff, years better | vs echelon: mean diff, years better |
|---|---|---|---|
| 200000 | 97,036.3 | +422.2, 44 of 50 | +621.2, 48 of 50 |
| 200001 | 97,181.5 | +567.3, 49 of 50 | +766.4, 50 of 50 |
| 200002 | 97,166.1 | +552.0, 47 of 50 | +751.0, 49 of 50 |
| 200003 | 97,028.9 | +414.7, 44 of 50 | +613.8, 47 of 50 |
| 200004 | 97,128.6 | +514.5, 46 of 50 | +713.5, 48 of 50 |

Paired differences use the same years, with V2 averaged over its 5 seeds. Every V2 seed beats both baselines on average on both sets. The tuning-year gap (+487) matches the test (+494) and holdout (+429) gaps.

## 4. Files and releases created

| PR | What |
|---|---|
| #21 | `notes/overnight-report-4.md` |
| #22 | CLAUDE.md archive exception; status table refreshed |
| #23 | Decisions closed in CLAUDE.md, the README and `notes/open-questions.md` (new Q30, Q31) |
| #24 | `notes/q29-plan.md` (committed first), `seeds.holdout` in the config, `src/final_eval.py` (one-time `echelon-test` and `holdout`, plus `score-tuning`), `tests/test_final_eval.py` (12 tests; evaluation always stubbed) |
| #25 | `archive/echelon_test/` and `archive/holdout/` (the one-time results; they also act as the re-run guards) |
| #26 | README "Reproducing the reported results" |
| #27 | `notes/report-material/` (README, facts sheet, tables, deviations, limitations, outline, presentation, LLM-use log, proposal commitments), `src/report_material.py`, `archive/report_figures/` (figures 1–4), `tests/test_report_material.py` |
| #30 | README gaps found in Step 4 |
| (this PR) | `notes/overnight-report-5.md` |

- **Release `results-v2`** (tag on `749e4d9`) has 5 assets:
  - `echelon_targets.json`
  - `final_evaluations.zip`: `archive/echelon_test/` and `archive/holdout/`
  - `final_comparison.csv`
  - `report_figures.zip`
  - `SHA256SUMS.txt`

  Downloaded again: every checksum matches, and the zip contents are byte-identical to `archive/`. `results-v1` (the 5 V2 checkpoints and baseline targets) is unchanged.
- **`archive/`** now holds 114 checksummed files (6.5 MB), all verified.

## 5. Reproducibility check (Step 4)

SLURM job **2430429** (node ai05, 46 min 41 s, mostly package downloads), on a fresh `git clone` of `main` at `a79ccc2` (after #26). It followed only the README, and nothing in it used the test or holdout years.

| Step (README) | Result |
|---|---|
| Setup: `module load anaconda3/2025.06`, venv, torch CPU, `requirements.txt` | Python 3.13.9; `pip check`: no broken requirements |
| Tests | **144 passed** (the 2 tests from #27 came later) |
| Reproduce 2: `src.baseline grid-search --workers 4` on the 20 tuning years | **Exact match:** depot 60, Store A 24, Store B 32; mean 96,524.7, std 921.23, fill rate 94.715%, the same as `archive/grid_search/20261115-052007_best.json` |
| Reproduce 3: download the `results-v1` checkpoints with `curl`, `sha256sum -c`, `src.final_eval score-tuning` | All 5 checksums OK. **Every tuning-year score matches exactly:** 97,002.00 / 97,061.05 / 97,017.40 / 96,941.60 / 97,035.30 |
| Working tree after everything | Clean |

**README gaps:** the job found none in the steps it followed. Reading the README for it turned up two others, fixed in **#30**:
- "Baseline on the test years", the first-run comparison and the two tuning-round test commands are now marked as already run once, with where their results are archived. Re-running them would mean another use of the test years, and the tuning commands' refusal markers were lost with scratch.
- The training section now warns that scratch is purged automatically.

## 6. Final self-review (Step 6)

Proposal commitments, from `notes/status-audit.md` Part 1, re-checked (details in `notes/report-material/proposal-commitments.md`):

| # | Commitment | Status | Evidence |
|---|---|---|---|
| 1 | Research question | **Done:** yes, slightly (+0.44% holdout, +0.51% test), only with reward centering | `archive/holdout/`, `archive/echelon_test/` |
| 2 | Formulation | **Done** (gaps filled by D1–D7, D26) | `tests/test_env.py`, `configs/default.yaml` |
| 3 | Tuned order-up-to baseline | **Done**, plus a second (echelon) baseline | `archive/grid_search/`, `archive/echelon_test/` |
| 4 | Evaluation (reward, fill rate, stock, same demand, several seeds) | **Done**: test and holdout years, 5 seeds, lost sales, paired comparison | `notes/report-material/tables/` |
| 5 | Tools (Python, SB3, own computers or Colab) | **Changed:** VALAR SLURM | `deviations.md` row 5 |
| 6 | Risk plan and fallback | **Changed / handled:** tuning round; fallback not needed (D20) | `notes/tuning-round-1.md` |
| 7 | Related work | **Not done**: placeholder in the outline | `notes/report-material/outline.md` §2 |

**Full test suite on `main`:** 146 passed on `main` after #27 (night 5). This report was completed during night 6; by then `main` also had the night-6 supplementary work (#28–#30), and the full suite gave 160 passed at the #30 merge.

## 7. What the team still has to do

1. **Check the course deadlines and requirements:** report, presentation, format, length, code submission (#18; still unknown).
2. **Decide who writes which part** (#18). A suggested split by outline section is in #18.
3. **Write the report** from `notes/report-material/outline.md`, using numbers from `facts-sheet.md` only. Include every row of `deviations.md` and `limitations.md`, and write the related-work section.
4. **Draw Figure 1** (network diagram).
5. **Make the presentation** from `notes/report-material/presentation.md`.
6. **Write the LLM-use report** from `notes/report-material/llm-use-log.md`.
7. **Acar:** the Section 2 wording (Q16, Q25) and Q10, if wanted.

## 8. Open questions

| # | Question | Suggested default |
|---|---|---|
| Q30 | D23's listed default (TensorBoard + CSV) was never implemented; recorded as CSV only | Keep CSV only. Optionally drop `tensorboard` from `requirements.txt` |
| Q31 | Headline: D29 makes the holdout years the headline, but this night's instructions asked for the main table on the test years. Both tables were produced | Follow D29: holdout as the headline, test years as the second result |
| Q16, Q25 | Section 2 still says the seed count and the reduction are "open" | "The number is decided; see D18" / "Which reduction is decided (none); see D20". Needs Acar's approval (settled spec) |
| Q10 | CLAUDE.md Sections 0/5/6 still call Sections 5–6 "proposals" after D25 | Point those phrases to D25 |
| — | The echelon test-year record (`archive/echelon_test/echelon_test.json`) stores `git_commit: unknown`, because git wasn't on the PATH | Leave the record as it is; the commit `86dc61d` is in `archive/README.md` and this report |
| — | From night 4, still open: rebuild seeds 200003–4's run metadata (one ~50-min job)? Put the first-run models (14 MB) in a release? | Not needed for the report |
| — | `/home` is still over its hard quota (Q15) | Free space, or ask the admins for a `/userfiles` or `/frozen` folder |
