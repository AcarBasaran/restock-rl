# Proposal commitments: status (2026-12-30, after night 5)

This updates `notes/status-audit.md` Part 1 with the decisions closed and the evaluations run on 2026-12-30.

| # | Commitment | Status | Evidence | What remains |
|---|---|---|---|---|
| 1 | Question: can DQN beat a properly tuned order-up-to policy, with stores that differ in demand and delivery time? | **Done.** Yes, slightly: +429 per year (+0.44%) on the fresh holdout years and +494 (+0.51%) on the test years, better in 47 of 50 years on both. It also beats a second, echelon baseline (+686 / +693). Only after reward centering | `archive/holdout/holdout.md`, `archive/echelon_test/comparison_test_years.md`, `facts-sheet.md` | Write it up |
| 2 | Formulation: lead times 2 / 1 / 3, Poisson 20 / 10, lost sales, daily sequence, 6-value state, 405 actions with proportional split, reward, γ = 0.99, continuing task with 365-day truncation, low random starting stock | **Done**, with gaps filled by D1–D7 and D26 | `configs/default.yaml`; `tests/test_env.py` (17 test functions); `tests/test_train_dqn.py` (timeout, not terminal) | Section 2's two stale lines (Q16, Q25) were updated on 2026-12-30 with Acar's approval |
| 3 | Baseline: order-up-to, targets tuned by grid search | **Done.** 60 / 24 / 32, from the full D12 grid (4,608 candidates) on 20 tuning years. **Added:** an echelon order-up-to baseline (120 / 28 / 36, same procedure; D28) | `src/baseline.py`, `src/echelon_baseline.py`, `archive/grid_search/`, `archive/echelon_test/` | — |
| 4 | Evaluation: 365-day reward, fill rate, average stock, the same demand and starting stock for both methods, DQN averaged over several seeds | **Done.** 50 test years and 50 holdout years (D29); 5 seeds; lost sales added (D19); paired per-year comparison (D27) | `src/evaluate.py`, `src/final_eval.py`, `notes/report-material/tables/` | — |
| 5 | Tools: Python, PyTorch or SB3, own computers or Colab | **Changed.** Python 3.13, SB3 2.9.2 on PyTorch 2.15 CPU (D13, D21); the **VALAR cluster** through SLURM instead of own computers or Colab (D22) | `requirements.txt`, `scripts/*.slurm`, `deviations.md` row 5 | Say so in the report |
| 6 | Risk plan: unstable or slow training; fallback to fewer actions or distribution only | **Changed / handled.** Training was unstable in the first run; one tuning round fixed it (reward centering). The fallback was never triggered (D20: no reduction) | `notes/dqn-vs-baseline.md`, `notes/tuning-round-1.md`, CLAUDE.md D20 | Mention it in the report |
| 7 | Related work: Gijsbrechts et al. 2022 (A3C), Mnih et al. 2015 (DQN) | **Not done** | Not mentioned anywhere in the repo; `outline.md` §2 has a placeholder | The team writes the section |

## Course deliverables
| Item | Status |
|---|---|
| Problem formulated, solution built, meaningful baseline, systematic evaluation | Done (above) |
| Limitations | Facts collected in `limitations.md`; not written up |
| Final report | **Not written.** Outline with facts: `outline.md` |
| Presentation | **Not made.** Figures and numbers in order: `presentation.md` |
| Deadlines, format, length, required sections | **Unknown.** Asked in #18; no replies |
| LLM-use report | Raw material: `llm-use-log.md` |
