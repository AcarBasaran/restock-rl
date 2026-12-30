# LLM-use log: raw material

What was done with Claude Code (Anthropic's coding agent, model Claude Opus 5.5), from the git history, the notes and GitHub. This is raw material for the team's LLM-use report.

## Setup
- **How it ran:** Claude Code ran in a terminal on the VALAR cluster under Acar's account. It worked in the repo, submitted SLURM jobs and used `git` and `gh` for GitHub.
- **Instructions:** it followed `CLAUDE.md`, written by Acar (commits `b7d87c8`, `81c5cf2`, which have no Claude trailer). The key rules were:
  - Section 2 is the settled spec; don't change it.
  - For any OPEN decision, stop and ask; don't guess.
  - Section 4 lists what Claude Code may decide alone (code structure, tests, plot style).
  - Never commit to main or push without permission.
  - Report true reward only.
- **Running mode:** mostly as unattended overnight tasks with an explicit list of what was pre-approved, plus interactive sessions. Each overnight task ended with a report: `notes/overnight-report.md`, `-2`, `-3`, `-4`, `-5`.

## Evidence
| Evidence | Where |
|---|---|
| 50 of the 53 non-merge commits on `main` carry a `Co-Authored-By: Claude Opus 5.5` trailer. The 3 without are the initial commit and the two commits that added CLAUDE.md. That count includes a teammate's commits | `git log` |
| Session links (`Claude-Session:` trailer) | Commit messages; the transcripts are private to Acar's account |
| PR descriptions end with "Generated with Claude Code": #6, #7, #11–#15, #19–#26 and later | GitHub |
| Issues #16–#18 have the same footer; the earlier issues have none (check the transcripts for who drafted them) | GitHub |
| Overnight reports: what was built, which tests ran, Section 4 choices, open questions | `notes/overnight-report*.md` |
| The open-question log Q1–Q31: where Claude Code stopped and asked instead of deciding | `notes/open-questions.md` |

## Timeline
| Date | What Claude Code did | Where |
|---|---|---|
| 2026-11-15, night 1 | Environment (Gymnasium), same-demand evaluation, order-up-to baseline, grid search (60 / 24 / 32); 53 tests. A mutation check: deliberately broken copies of the environment were all caught by the tests. Raised Q1–Q11 | `notes/overnight-report.md`, PR #6 |
| 2026-11-15, night 2 | DQN training code (SB3 wrappers, Monitor in true units), SLURM scripts, first run on VALAR, comparison: DQN fails (67,764 vs 96,614). Checkpoint diagnostic. Raised Q12–Q21 | `notes/overnight-report-2.md`, `notes/dqn-vs-baseline.md` |
| 2026-11-15, night 3 | Tuning-round tooling (variant configs, reward centering, checkpoint scoring on the tuning years, one-time test command with a refusal guard). Ran V0–V3; V2 selected; test evaluation. The 2 extra V2 seeds after Acar's decision (Q26). Removed private strings from the public repo. Raised Q22–Q28 | `notes/overnight-report-3.md`, `notes/tuning-round-1.md` |
| 2026-11-23 | Lost-sales metric (PR #7); opened issues #8, #9; replied to a teammate's votes with data (#3) | PR #7, #3 |
| 2026-11-28 | Echelon exploration on the tuning years (PR #13), open-questions status (PR #11), report outline (PR #12), issue #10 | PRs #11–#13 |
| 2026-11-30 | Committed the per-year test CSVs after a teammate asked for them (PR #15) | PR #15 |
| 2026-12-05 | Issues #16–#18; fixes after teammate reviews on #13 and #11; clean-install check from a fresh clone (SLURM) | #11, #13, #16–#18 |
| 2026-12-30, night 4 | Status audit (#19); found the scratch purge; archive and the `results-v1` release (#20); merged the pending PRs | `notes/status-audit.md`, `notes/overnight-report-4.md` |
| 2026-12-30, night 5 | Recorded the open decisions with their defaults (#23), as Acar instructed; Q29 plan committed before the run, then one-time echelon test-year and holdout evaluations (#24, #25); README reproduction section (#26); this report material; reproducibility job; `results-v2` release | `notes/overnight-report-5.md` |

## What Claude Code produced
- **Code:**
  - `src/env.py`, `evaluate.py`, `baseline.py`
  - `src/train_dqn.py`, `compare.py`, `tuning.py`
  - `src/echelon_baseline.py`, `final_eval.py`, `report_material.py`
  - `scripts/*.slurm`
  - all tests in `tests/`
- **Experiments**, all as SLURM jobs:
  - the first run (job 2022023)
  - tuning round 1 (jobs 2024443–2024446, 2024733/4)
  - the extra seeds (2025389)
  - the echelon grids (2124228, 2124257)
  - clean-install and reproducibility checks (2153801, 2429959, 2430429)
  - the venv rebuild (2430037)
- **Analysis and documentation:** every file in `notes/`, the README "How to run" and "Reproducing" sections, the decision texts in CLAUDE.md and the README (as Acar instructed), issue and PR texts, and GitHub replies.

## Decisions: who decided
| Kind | Examples | Decided by |
|---|---|---|
| Environment rules | D1–D7 | Team (#1) |
| Baseline design | D8–D12 | Acar during planning, with an objection window (#2) |
| DQN setup, protocol, tuning round, selection rules | D13–D19, D21, D22, D26 | Acar (provisional). Claude Code proposed options with a suggested default; Acar chose |
| Questions raised by Claude Code | Q1–Q31 (step mapping, seeds, selection years, holdout, baseline strength, …) | Raised by Claude Code; answered by Acar, or closed with the default because the team didn't reply (D27–D30) |
| Choices Claude Code made alone (CLAUDE.md Section 4) | Code structure, test design, plot styling, helper scripts, output layout | Claude Code; listed in each overnight report under "Section 4 choices" |
| Outward-facing actions | Pushing, PRs, merging, releases, issue comments, closing issues | Only when Acar explicitly approved, per task |

## Mistakes and corrections (for an honest account)
- Night 2: plot labels collided with the lines. Fixed after looking at the rendered figure.
- A SLURM job failed (2124224) because of a flag the cluster's old git didn't support. Resubmitted as 2124228.
- An earlier comparison run took 4 minutes on the login node, which was too slow. The evaluation was rewritten to be about 9× faster.
- Night 4:
  - The merge helper's logging truncated its own log.
  - The archive builder changed CSV line endings. The new archive test caught it before anything was committed.
- Night 5:
  - A heredoc bug in a helper edit stopped a merge attempt (nothing pushed).
  - The echelon test-year record stores `git_commit: unknown` because git wasn't on the PATH. The commit (`86dc61d`) is recorded in `archive/README.md`.
- **Data loss:** the training runs lived on cluster scratch and were purged. Claude Code found this in the audit; it was not caused by a session command. The report-critical files survived and are now permanent.

## What people did
- **The team:**
  - wrote the proposal (spec in CLAUDE.md Section 2)
  - agreed D1–D7
  - one teammate voted in #3–#5 and reviewed PRs #11, #13 and #14
  - one teammate authored PR #14 (its commits carry a Claude trailer too) and merged PRs #6, #7 and #12
- **Acar:**
  - wrote CLAUDE.md
  - made every provisional decision and approved every push, merge, release and issue action
  - chose options such as committing the per-year CSVs, the archive exception, the echelon as a second baseline, and closing decisions after no replies
