"""Tables, figures and the facts sheet for the final report, from committed data only.

Reads archive/ and notes/data/test-years/; runs no policy and touches no seed.

    python -m src.report_material

Writes:
- notes/report-material/tables/: the main three-way tables (test and holdout years),
  the tuning-round table, the first-run table, and final_comparison.csv
- archive/report_figures/: figures 1-4 (PNG)
- notes/report-material/facts-sheet.md: every number the report quotes, with its source file
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.final_eval import METRICS, markdown, read_rows, rewards, saved_test_year_rows  # noqa: E402
from src.evaluate import summarize  # noqa: E402
from src.paired_stats import format_p, summarize_difference  # noqa: E402
from src.supplementary import setting_title  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "archive"
OUT = ROOT / "notes" / "report-material"
FIG_DIR = ARCHIVE / "report_figures"
ROUND = ARCHIVE / "tuning1" / "20261123-113951"
ECHELON_TEST = ARCHIVE / "echelon_test" / "echelon_test.json"
HOLDOUT = ARCHIVE / "holdout" / "holdout.json"
FIRST_RUN = ARCHIVE / "dqn_first_run" / "20261115-070241" / "comparison.json"
GRID_BEST = ARCHIVE / "grid_search" / "20261115-052007_best.json"
EXTRA = ARCHIVE / "tuning1" / "20261115-125536_test_extra_seeds" / "test_all_seeds.json"

# Colours: categorical slots 1-4 of the reference palette for V0-V3 (as in src/tuning.py);
# V2 keeps its green in every figure, the settled baseline is neutral ink, the echelon amber.
VARIANT_COLORS = {"v0": "#2a78d6", "v1": "#eb6834", "v2": "#1baf7a", "v3": "#eda100"}
VARIANT_NAMES = {"v0": "V0 (no centering)", "v1": "V1 + reward centering", "v2": "V2 + lr, target, batch",
                 "v3": "V3 + slower exploration"}
POLICY_COLORS = {"settled": "#52514e", "echelon": "#eda100", "v2": "#1baf7a"}
POLICY_NAMES = {"settled": "Settled baseline", "echelon": "Echelon baseline", "v2": "V2 DQN (5 seeds)"}
TEXT, TEXT2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
WINDOW = 50  # simulated years in the rolling mean of the learning curves


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def style() -> None:
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.fontsize": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
        "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": TEXT,
    })


# ---------------------------------------------------------------- data
def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def curve(run: Path) -> tuple[np.ndarray, np.ndarray]:
    """Rolling mean of the per-year training reward (true units) against training steps (millions)."""
    with open(run / "monitor.monitor.csv") as f:
        next(f)
        rows = list(csv.DictReader(f))
    r = np.array([float(x["r"]) for x in rows])
    steps = np.cumsum([int(x["l"]) for x in rows]) / 1e6
    c = np.cumsum(np.insert(r, 0, 0.0))
    return steps[WINDOW - 1:], (c[WINDOW:] - c[:-WINDOW]) / WINDOW


def round_curves() -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    return {v: [curve(ROUND / "runs" / v / f"seed_index_{i}") for i in range(3)] for v in VARIANT_COLORS}


def mean_curve(curves: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(c[1]) for c in curves)
    return curves[0][0][:n], np.mean([c[1][:n] for c in curves], axis=0)


def holdout_rows() -> tuple[list, list, list]:
    d = ARCHIVE / "holdout"
    v2 = [read_rows(d / f"dqn_v2_seed{s}_holdout_years.csv") for s in range(200000, 200005)]
    return read_rows(d / "settled_holdout_years.csv"), read_rows(d / "echelon_holdout_years.csv"), v2


def test_rows() -> tuple[list, list, list]:
    settled, v2 = saved_test_year_rows()
    return settled, read_rows(ARCHIVE / "echelon_test" / "echelon_test_years.csv"), v2


def per_year_mean(rows_list: list[list[dict]], key: str) -> np.ndarray:
    return np.mean([[r[key] for r in rows] for rows in rows_list], axis=0)


def decomposition(settled, echelon, v2) -> dict[str, dict[str, float]]:
    """Per-year contribution to profit relative to the settled baseline (same years)."""
    out = {}
    base_rev, base_hold = np.array([r["revenue"] for r in settled]), np.array([r["holding_cost"] for r in settled])
    for name, rows_list in (("echelon", [echelon]), ("v2", v2)):
        rev, hold = per_year_mean(rows_list, "revenue"), per_year_mean(rows_list, "holding_cost")
        lost_a = per_year_mean(rows_list, "lost_a") - np.array([r["lost_a"] for r in settled])
        lost_b = per_year_mean(rows_list, "lost_b") - np.array([r["lost_b"] for r in settled])
        out[name] = {"revenue": float((rev - base_rev).mean()), "holding_cost": float((hold - base_hold).mean()),
                     "profit": float(((rev - hold) - (base_rev - base_hold)).mean()),
                     "lost_a": float(lost_a.mean()), "lost_b": float(lost_b.mean())}
    return out


# ---------------------------------------------------------------- figures
def end_label(ax, x, y, text, color, dy=0.0):
    ax.annotate(text, (x[-1], y[-1]), xytext=(6, dy), textcoords="offset points", va="center", fontsize=10,
                color=TEXT, bbox={"boxstyle": "round,pad=0.15", "fc": SURFACE, "ec": color, "lw": 1})


def fig_centering(curves, baseline: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for v, dy in (("v0", -8), ("v1", 8)):
        for x, y in curves[v]:
            ax.plot(x, y / 1e3, color=VARIANT_COLORS[v], lw=0.8, alpha=0.35)
        x, y = mean_curve(curves[v])
        ax.plot(x, y / 1e3, color=VARIANT_COLORS[v], lw=2.0, label=f"{VARIANT_NAMES[v]}: mean of 3 seeds")
        end_label(ax, x, y / 1e3, VARIANT_NAMES[v], VARIANT_COLORS[v], dy)
    ax.axhline(baseline / 1e3, color=TEXT, lw=1.2, ls="--")
    ax.annotate(f"Tuned baseline, greedy, tuning years: {baseline / 1e3:.1f}k", (0.02, baseline / 1e3),
                xycoords=("axes fraction", "data"), xytext=(0, 5), textcoords="offset points", fontsize=10, color=TEXT)
    ax.set_ylim(40, 100)
    ax.set_xlim(0, 2.0)
    ax.set_xlabel("Training steps (millions)")
    ax.set_ylabel(f"Training reward per year (thousands,\n{WINDOW}-year rolling mean)")
    ax.set_title("Reward centering removes the collapse after exploration ends")
    ax.legend(loc="lower right", frameon=False)
    fig.text(0.01, 0.015, "Training reward under ε-greedy exploration (5% random actions after 0.2M steps), so it sits "
             "below the greedy scores.\nThin lines: individual seeds. Values below 40k (early exploration) are cut off.",
             fontsize=8.5, color=TEXT2)
    fig.subplots_adjust(left=0.11, right=0.80, bottom=0.2, top=0.9)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_round(curves, baseline: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ends = []
    for v in VARIANT_COLORS:
        x, y = mean_curve(curves[v])
        ax.plot(x, y / 1e3, color=VARIANT_COLORS[v], lw=2.0, label=VARIANT_NAMES[v])
        ends.append((y[-1] / 1e3, v, x))
    # direct labels, nudged apart vertically
    placed = []
    for yend, v, x in sorted(ends):
        ylab = yend if not placed or yend - placed[-1] > 2.4 else placed[-1] + 2.4
        placed.append(ylab)
        ax.annotate(VARIANT_NAMES[v], (x[-1], yend), xytext=(x[-1] + 0.03, ylab), textcoords="data", va="center",
                    fontsize=9.5, color=TEXT, bbox={"boxstyle": "round,pad=0.15", "fc": SURFACE,
                                                    "ec": VARIANT_COLORS[v], "lw": 1})
    ax.axhline(baseline / 1e3, color=TEXT, lw=1.2, ls="--")
    ax.annotate(f"Tuned baseline (greedy, tuning years) {baseline / 1e3:.1f}k", (0.02, baseline / 1e3),
                xycoords=("axes fraction", "data"), xytext=(0, 5), textcoords="offset points", fontsize=10)
    ax.set_ylim(55, 102)
    ax.set_xlim(0, 2.0)
    ax.set_xlabel("Training steps (millions)")
    ax.set_ylabel(f"Training reward per year (thousands,\n{WINDOW}-year rolling mean, mean of 3 seeds)")
    ax.set_title("Tuning round 1: V0–V3 training curves")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.6), frameon=False)
    fig.text(0.01, 0.01, "ε-greedy training reward (5% random actions once exploration ends; V3 explores longer). "
             "Values below 55k are cut off.", fontsize=8.5, color=TEXT2)
    fig.subplots_adjust(left=0.11, right=0.76, bottom=0.17, top=0.9)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_paired(test, holdout, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharey=True)
    for row, (label, (settled, echelon, v2)) in enumerate((("Test years", test), ("Holdout years", holdout))):
        dqn = np.mean([rewards(r) for r in v2], axis=0)
        for col, (name, base) in enumerate((("settled", settled), ("echelon", echelon))):
            ax = axes[row, col]
            d = np.sort(dqn - rewards(base))
            ax.bar(np.arange(1, len(d) + 1), d, width=0.8, color=POLICY_COLORS["v2"], edgecolor=SURFACE, lw=0.5)
            ax.axhline(0, color=TEXT, lw=1)
            ax.axhline(d.mean(), color=TEXT, lw=1, ls="--")
            ax.annotate(f"mean {d.mean():+,.0f}", (1, d.mean()), xytext=(0, 4), textcoords="offset points",
                        fontsize=9.5, color=TEXT)
            ax.set_title(f"{label}: V2 − {POLICY_NAMES[name].lower()}\nV2 better in {(d > 0).sum()} of {len(d)} years",
                         fontsize=11)
            if row == 1:
                ax.set_xlabel("Years, sorted by difference")
            if col == 0:
                ax.set_ylabel("Reward difference per year")
    fig.suptitle("Per-year profit difference: V2 DQN (mean of 5 seeds) minus each baseline, same demand", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_breakdown(test, path: Path) -> None:
    settled, echelon, v2 = test
    summ = {"settled": summarize(settled), "echelon": summarize(echelon)}
    v2s = [summarize(r) for r in v2]
    summ["v2"] = {k: float(np.mean([s[k] for s in v2s])) for k in v2s[0]}
    dec = decomposition(settled, echelon, v2)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.2, 0.9, 1.1]})
    width = 0.26
    groups = [("avg_stock_depot", "Depot"), ("avg_stock_a", "Store A"), ("avg_stock_b", "Store B")]
    for i, p in enumerate(POLICY_COLORS):
        xs = np.arange(len(groups)) + (i - 1) * width
        vals = [summ[p][k] for k, _ in groups]
        axes[0].bar(xs, vals, width=width - 0.03, color=POLICY_COLORS[p], label=POLICY_NAMES[p])
        for x, v in zip(xs, vals):
            axes[0].annotate(f"{v:.1f}", (x, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8.5)
    axes[0].set_xticks(range(len(groups)), [g for _, g in groups])
    axes[0].set_ylabel("Average stock (units, end of day)")
    axes[0].set_title("Average stock per location")
    axes[0].legend(frameon=False, loc="upper left")
    groups = [("mean_lost_a", "Store A"), ("mean_lost_b", "Store B")]
    for i, p in enumerate(POLICY_COLORS):
        xs = np.arange(len(groups)) + (i - 1) * width
        vals = [summ[p][k] for k, _ in groups]
        axes[1].bar(xs, vals, width=width - 0.03, color=POLICY_COLORS[p])
        for x, v in zip(xs, vals):
            axes[1].annotate(f"{v:.0f}", (x, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8.5)
    axes[1].set_xticks(range(len(groups)), [g for _, g in groups])
    axes[1].set_ylabel("Lost sales per year (units)")
    axes[1].set_title("Lost sales per store")
    parts = [("revenue", "More sales\n(revenue)"), ("holding_cost", "Extra holding\ncost"), ("profit", "Net profit")]
    for i, p in enumerate(("echelon", "v2")):
        xs = np.arange(len(parts)) + (i - 0.5) * width
        vals = [dec[p]["revenue"], -dec[p]["holding_cost"], dec[p]["profit"]]
        axes[2].bar(xs, vals, width=width - 0.03, color=POLICY_COLORS[p], label=POLICY_NAMES[p])
        for x, v in zip(xs, vals):
            axes[2].annotate(f"{v:+,.0f}", (x, v), xytext=(0, 2 if v >= 0 else -11), textcoords="offset points",
                             ha="center", fontsize=8.5)
    axes[2].axhline(0, color=TEXT, lw=1)
    lo, hi = axes[2].get_ylim()
    axes[2].set_ylim(lo - 0.08 * (hi - lo), hi + 0.06 * (hi - lo))
    axes[2].set_xticks(range(len(parts)), [t for _, t in parts])
    axes[2].set_ylabel("Change vs settled baseline, per year")
    axes[2].set_title("Contribution to profit vs settled baseline")
    axes[2].legend(frameon=False, loc="upper right")
    fig.suptitle("Where the difference comes from (50 test years)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- tables
def tuning_round_table(summary: dict[str, Any]) -> str:
    keys = [("mean_total_reward", "365-day reward", "{:,.0f}", 1), ("fill_rate", "Fill overall", "{:.1f}%", 100),
            ("avg_stock_depot", "Stock depot", "{:.1f}", 1), ("avg_stock_a", "Stock A", "{:.1f}", 1),
            ("avg_stock_b", "Stock B", "{:.1f}", 1), ("mean_lost_a", "Lost A / yr", "{:.0f}", 1),
            ("mean_lost_b", "Lost B / yr", "{:.0f}", 1)]
    lines = ["### Tuning round 1 on the 20 tuning years (best checkpoint per seed, mean ± std over 3 seeds)", "",
             "| Variant | " + " | ".join(k[1] for k in keys) + " | Best checkpoint per seed |",
             "|---|" + "---|" * (len(keys) + 1)]
    for v in VARIANT_COLORS:
        best = summary["variants"][v]["best"]
        cells = []
        for key, _, fmt, sc in keys:
            a = np.array([b[key] for b in best]) * sc
            cells.append(f"{fmt.format(a.mean())} ± {fmt.format(a.std(ddof=1))}")
        steps = ", ".join(f"{b['steps'] // 1000}k" for b in best)
        name = f"**{VARIANT_NAMES[v]}** (selected)" if v == summary["selected_variant"] else VARIANT_NAMES[v]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {steps} |")
    b = summary["baseline_tuning"]
    lines.append("| Settled baseline (60 / 24 / 32) | " + " | ".join(fmt.format(b[k] * sc) for k, _, fmt, sc in keys)
                 + " | — |")
    lines += ["", "Selection rule (D16): the best checkpoint per seed by mean tuning-year reward; the best variant by the "
              "mean of those. Source: `archive/tuning1/20261123-113951/summary.json`."]
    return "\n".join(lines) + "\n"


def first_run_table(c: dict[str, Any]) -> str:
    per = list(c["dqn_per_seed"].values())
    lines = ["### First DQN run (V0 settings, final models) on the 50 test years", "",
             "| Metric | DQN, mean ± std over 5 seeds | Settled baseline |", "|---|---|---|"]
    for key, label, fmt, sc in METRICS:
        a = np.array([p[key] for p in per]) * sc
        lines.append(f"| {label} | {fmt.format(a.mean())} ± {fmt.format(a.std(ddof=1))} | {fmt.format(c['baseline'][key] * sc)} |")
    lines += ["", f"Paired: {c['paired']['mean_difference_per_year']:+,.0f} per year, DQN better in "
              f"{c['paired']['years_dqn_better']} of 50 years. Source: `{rel(FIRST_RUN)}`."]
    return "\n".join(lines) + "\n"


def comparison_csv(result_test: dict[str, Any], result_holdout: dict[str, Any], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["years", "metric", "settled", "settled_std_over_years", "echelon", "echelon_std_over_years",
                    "v2_mean_over_seeds", "v2_std_over_seeds", "v2_std_over_years"])
        for label, res in (("test", result_test), ("holdout", result_holdout)):
            m = res["metrics"]
            for key, *_ in METRICS:
                w.writerow([label, key, m["settled"][key]["value"], m["settled"][key]["std_over_years"],
                            m["echelon"][key]["value"], m["echelon"][key]["std_over_years"], m["v2"][key]["value"],
                            m["v2"][key]["std_over_seeds"], m["v2"][key]["std_over_years"]])
            for pair, p in res["paired"].items():
                w.writerow([label, f"paired_{pair}_mean", p["mean_difference"], "", "", "", "", "", ""])
                w.writerow([label, f"paired_{pair}_std", p["std_difference"], "", "", "", "", "", ""])
                w.writerow([label, f"paired_{pair}_years_better", p["years_better"], "", "", "", "", "", ""])


# ---------------------------------------------------------------- statistics (supplementary to D27)
def statistics(test, holdout) -> dict[str, Any]:
    """Paired tests, bootstrap CIs and the seed spread, from the saved per-year results."""
    out = {}
    for label, (settled, echelon, v2) in (("test", test), ("holdout", holdout)):
        dqn = np.mean([rewards(r) for r in v2], axis=0)
        per_seed = np.array([rewards(r).mean() for r in v2])
        out[label] = {
            "v2_minus_settled": summarize_difference(dqn - rewards(settled)),
            "v2_minus_echelon": summarize_difference(dqn - rewards(echelon)),
            "seed_spread": {"per_seed_mean_reward": per_seed.tolist(), "std": float(per_seed.std(ddof=1)),
                            "min": float(per_seed.min()), "max": float(per_seed.max()),
                            "per_seed_diff_vs_settled": [float((rewards(r) - rewards(settled)).mean()) for r in v2],
                            "per_seed_diff_vs_echelon": [float((rewards(r) - rewards(echelon)).mean()) for r in v2]},
        }
    return out


def statistics_markdown(stats: dict[str, Any]) -> str:
    L = ["# Paired statistics (supplementary; appendix only)", "",
         "From the **saved** per-year results only; nothing was re-evaluated. **These tests go in an appendix only (D27).** "
         "The main text keeps the plain results table (seed spread, paired per-year difference, years better) with no "
         "formal test. Each test treats the 50 years as independent pairs (same demand for both policies, V2 averaged over "
         "its 5 seeds). The bootstrap resamples years 10,000 times with a fixed RNG seed (0). Computed by "
         "`src/paired_stats.py` (numpy and the standard library; checked against textbook t-distribution values in "
         "`tests/test_paired_stats.py`).", "",
         "| Years | Comparison | Mean difference per year | Bootstrap 95% CI | Paired t-test | Wilcoxon signed-rank | Years better |",
         "|---|---|---|---|---|---|---|"]
    names = {"v2_minus_settled": "V2 − settled", "v2_minus_echelon": "V2 − echelon"}
    for label, title in (("test", "Test (main comparison)"), ("holdout", "Holdout (headline, D29)")):
        for key, name in names.items():
            d = stats[label][key]
            t, w, b = d["t_test"], d["wilcoxon"], d["bootstrap_95"]
            L.append(f"| {title} | {name} | {d['mean']:+,.1f} | [{b['low']:+,.1f}, {b['high']:+,.1f}] | "
                     f"t = {t['t']:.2f}, df {t['df']}, p = {format_p(t['p_two_sided'])} | "
                     f"W+ = {w['w_plus']:.0f} (n = {w['n_nonzero']}), z = {w['z']:.2f}, p = {format_p(w['p_two_sided'])} | "
                     f"{d['years_better']} of {d['n_years']} |")
    L += ["", "**Spread across the 5 V2 seeds** (each seed's 50-year mean reward and its mean difference against each baseline):", "",
          "| Years | Per-seed mean reward | Std over seeds | Min – max | Per-seed difference vs settled | Per-seed difference vs echelon |",
          "|---|---|---|---|---|---|"]
    for label, title in (("test", "Test"), ("holdout", "Holdout")):
        sp = stats[label]["seed_spread"]
        L.append(f"| {title} | " + " / ".join(f"{x:,.0f}" for x in sp["per_seed_mean_reward"]) +
                 f" | {sp['std']:,.0f} | {sp['min']:,.0f} – {sp['max']:,.0f} | "
                 + " / ".join(f"{x:+,.0f}" for x in sp["per_seed_diff_vs_settled"]) + " | "
                 + " / ".join(f"{x:+,.0f}" for x in sp["per_seed_diff_vs_echelon"]) + " |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- facts sheet
def facts(test_res, hold_res, summary, first, dec, extra, stats=None) -> list[tuple[str, str, str]]:
    grid = load_json(GRID_BEST)["best"]
    n_grid = sum(1 for _ in open(ARCHIVE / "grid_search" / "20261115-052007_full.csv")) - 1
    ech_best = load_json(ARCHIVE / "echelon_exploration" / "20261128-222559_best.json")["best"]
    tv2 = [load_json(ROUND / "runs" / "v2" / f"seed_index_{i}" / "best_checkpoint.json")["best"] for i in range(3)]
    tuning_v2 = [b["mean_total_reward"] for b in tv2] + [c["tuning_reward"] for c in extra["new_checkpoints"]]
    steps_v2 = [b["steps"] for b in tv2] + [int(c["checkpoint"].split("dqn_")[1].split("_")[0]) for c in extra["new_checkpoints"]]
    F = []
    src = rel(GRID_BEST)
    F += [("Settled baseline targets (depot / A / B)", f"{grid['depot_target']} / {grid['store_a_target']} / {grid['store_b_target']}", src),
          ("Grid-search candidates (full D12 grid)", f"{n_grid:,}", rel(ARCHIVE / "grid_search" / "20261115-052007_full.csv")),
          ("Settled baseline, 20 tuning years: mean (std) reward", f"{grid['mean_total_reward']:,.1f} ({grid['std_total_reward']:,.1f})", src),
          ("Reward-centering constant = baseline mean daily reward on the tuning years", f"{grid['mean_total_reward'] / 365:.4f}", src + " (÷ 365); configs/default.yaml"),
          ("Echelon targets (depot / A / B), D12 grid on the tuning years", f"{ech_best['depot_target']} / {ech_best['store_a_target']} / {ech_best['store_b_target']}", rel(ARCHIVE / "echelon_exploration" / "20261128-222559_best.json")),
          ("Echelon, 20 tuning years: mean reward", f"{ech_best['mean_total_reward']:,.1f}", rel(ARCHIVE / "echelon_exploration" / "20261128-222559_best.json"))]
    per = list(first["dqn_per_seed"].values())
    a = np.array([p["mean_total_reward"] for p in per])
    F += [("First run (V0, final models), test years: DQN mean ± std over 5 seeds", f"{a.mean():,.0f} ± {a.std(ddof=1):,.0f}", rel(FIRST_RUN)),
          ("First run: per-seed test reward", " / ".join(f"{x:,.0f}" for x in a), rel(FIRST_RUN)),
          ("First run: paired difference vs settled, years DQN better", f"{first['paired']['mean_difference_per_year']:+,.0f}; {first['paired']['years_dqn_better']} of 50", rel(FIRST_RUN))]
    for v in VARIANT_COLORS:
        r = np.array([b["mean_total_reward"] for b in summary["variants"][v]["best"]])
        F.append((f"Tuning round, {VARIANT_NAMES[v]}: best-checkpoint tuning reward, mean ± std (3 seeds)",
                  f"{r.mean():,.0f} ± {r.std(ddof=1):,.0f}", rel(ROUND / "summary.json")))
    F += [("Selected variant (tuning years only)", summary["selected_variant"].upper(), rel(ROUND / "summary.json")),
          ("V2 selected checkpoints (seeds 200000–200004)", ", ".join(f"{s // 1000}k" for s in steps_v2), rel(ROUND / "runs/v2/*/best_checkpoint.json") + "; " + rel(EXTRA)),
          ("V2, 5 seeds, tuning years: mean of the selected checkpoints", f"{np.mean(tuning_v2):,.1f} (vs settled {grid['mean_total_reward']:,.1f}: {np.mean(tuning_v2) - grid['mean_total_reward']:+,.0f})", rel(ROUND / "runs/v2/*/best_checkpoint.json") + "; " + rel(EXTRA))]
    for label, res, path in (("Test years", test_res, ECHELON_TEST), ("Holdout years", hold_res, HOLDOUT)):
        m, p = res["metrics"], res["paired"]
        F += [(f"{label}: settled baseline mean reward (std over years)", f"{m['settled']['mean_total_reward']['value']:,.1f} ({m['settled']['mean_total_reward']['std_over_years']:,.0f})", rel(path)),
              (f"{label}: echelon baseline mean reward (std over years)", f"{m['echelon']['mean_total_reward']['value']:,.1f} ({m['echelon']['mean_total_reward']['std_over_years']:,.0f})", rel(path)),
              (f"{label}: V2 mean reward ± std over 5 seeds", f"{m['v2']['mean_total_reward']['value']:,.1f} ± {m['v2']['mean_total_reward']['std_over_seeds']:,.0f}", rel(path)),
              (f"{label}: V2 per-seed reward", " / ".join(f"{x:,.0f}" for x in m["v2"]["mean_total_reward"]["per_seed"].values()), rel(path))]
        for pair, name in (("v2_minus_settled", "V2 − settled"), ("v2_minus_echelon", "V2 − echelon"), ("echelon_minus_settled", "Echelon − settled")):
            q = p[pair]
            F.append((f"{label}: {name}, paired per year: mean (std, std error), years better",
                      f"{q['mean_difference']:+,.1f} ({q['std_difference']:,.0f}, {q['std_error']:,.0f}); {q['years_better']} of {q['n_years']}", rel(path)))
        rel_gain = m["v2"]["mean_total_reward"]["value"] / m["settled"]["mean_total_reward"]["value"] - 1
        F.append((f"{label}: V2 relative gain over settled", f"{rel_gain:+.2%}", rel(path)))
        for key, lab, fmt, sc in METRICS[1:]:
            F.append((f"{label}: {lab} (settled / echelon / V2)",
                      " / ".join(fmt.format(m[n][key]["value"] * sc) for n in ("settled", "echelon", "v2")), rel(path)))
    for name in ("v2", "echelon"):
        d = dec[name]
        F.append((f"Test years: {POLICY_NAMES[name]} vs settled per year: revenue / holding cost / profit / lost A / lost B",
                  f"{d['revenue']:+,.0f} / {d['holding_cost']:+,.0f} / {d['profit']:+,.0f} / {d['lost_a']:+,.0f} / {d['lost_b']:+,.0f}",
                  "notes/data/test-years/*.csv; archive/echelon_test/echelon_test_years.csv"))
    if stats:
        srcs = {"test": "notes/data/test-years/*.csv; archive/echelon_test/echelon_test_years.csv",
                "holdout": "archive/holdout/*_holdout_years.csv"}
        for label, title in (("test", "Test years"), ("holdout", "Holdout years")):
            for key, name in (("v2_minus_settled", "V2 − settled"), ("v2_minus_echelon", "V2 − echelon")):
                d = stats[label][key]
                t, w, b = d["t_test"], d["wilcoxon"], d["bootstrap_95"]
                F.append((f"{title}: {name}: bootstrap 95% CI of the mean difference (appendix only, D27)",
                          f"[{b['low']:+,.1f}, {b['high']:+,.1f}]", srcs[label] + "; src/paired_stats.py"))
                F.append((f"{title}: {name}: paired t-test / Wilcoxon signed-rank (appendix only, D27)",
                          f"t = {t['t']:.2f} (df {t['df']}), p = {format_p(t['p_two_sided'])}; "
                          f"W+ = {w['w_plus']:.0f}, z = {w['z']:.2f}, p = {format_p(w['p_two_sided'])}",
                          srcs[label] + "; src/paired_stats.py"))
            sp = stats[label]["seed_spread"]
            F.append((f"{title}: spread across the 5 V2 seeds: std, min – max of the per-seed mean reward",
                      f"{sp['std']:,.0f}; {sp['min']:,.0f} – {sp['max']:,.0f}", srcs[label]))
    F += supplementary_facts()
    return F


def supplementary_facts() -> list[tuple[str, str, str]]:
    """Behaviour (seeds 960000–960019) and robustness (970000–970049) facts, if those one-time runs exist."""
    F = []
    beh = ARCHIVE / "behaviour" / "behaviour.json"
    if beh.exists():
        a = load_json(beh)["analysis"]
        names = (("settled", "settled"), ("echelon", "echelon"), ("v2", "V2"))
        F.append(("Behaviour (supplementary): mean depot order, settled / echelon / V2",
                  " / ".join(f"{a[p]['distributions']['order']['mean']:.2f}" for p, _ in names), rel(beh)))
        F.append(("Behaviour: share of days V2 orders 30 (settled / echelon / V2)",
                  " / ".join(f"{100 * a[p]['distributions']['order']['share']['30']:.1f}%" for p, _ in names), rel(beh)))
        F.append(("Behaviour: mean requested shipment to A / B, settled / echelon / V2",
                  " ; ".join(f"{a[p]['distributions']['req_a']['mean']:.1f} / {a[p]['distributions']['req_b']['mean']:.1f}" for p, _ in names), rel(beh)))
        F.append(("Behaviour: share of shortage days (requested A + B > depot stock), settled / echelon / V2",
                  " / ".join(f"{100 * a[p]['shortage']['share_of_days']:.1f}%" for p, _ in names), rel(beh)))
        F.append(("Behaviour: Store A fill rate the day after a shortage day, settled / echelon / V2",
                  " / ".join(f"{100 * a[p]['shortage']['fill_a_on_arrival_shortage']:.1f}%" for p, _ in names), rel(beh)))
        F.append(("Behaviour: cross-store pattern (mean request B when Store A ≤ 2 / ≥ 8; correlations)",
                  "see table", "notes/report-material/behaviour/posthoc.md"))
    rob = ARCHIVE / "robustness" / "robustness.json"
    if rob.exists():
        for name, r in load_json(rob)["settings"].items():
            m, p = r["comparison"]["metrics"], r["comparison"]["paired"]
            F.append((f"Robustness (supplementary, reported in the limitations, D31; trained/tuned on original demand only; lead times "
                      f"unchanged), {setting_title(name, r)}: reward settled / echelon / V2 ± seeds; "
                      "V2 − settled, V2 − echelon (years better)",
                      f"{m['settled']['mean_total_reward']['value']:,.0f} / {m['echelon']['mean_total_reward']['value']:,.0f} / "
                      f"{m['v2']['mean_total_reward']['value']:,.0f} ± {m['v2']['mean_total_reward']['std_over_seeds']:,.0f}; "
                      f"{p['v2_minus_settled']['mean_difference']:+,.0f} ({p['v2_minus_settled']['years_better']} of 50), "
                      f"{p['v2_minus_echelon']['mean_difference']:+,.0f} ({p['v2_minus_echelon']['years_better']} of 50)", rel(rob)))
    return F


def facts_sheet(F: list[tuple[str, str, str]]) -> str:
    lines = ["# Facts sheet", "",
             "Every number the report should quote, generated by `python -m src.report_material` from committed data. "
             "Don't type numbers by hand; copy them from here. All rewards are true units: undiscounted profit per "
             "365-day year. Test years: seeds 900000–900049. Holdout years: 950000–950049 (D29, the headline). "
             "Tuning years: 100000–100019.", "",
             "| # | Fact | Value | Source |", "|---|---|---|---|"]
    lines += [f"| {i} | {f} | {v} | `{s}` |" for i, (f, v, s) in enumerate(F, 1)]
    lines += ["", "Numbers that come from notes rather than data files: training budget 2M steps per seed (about 5,500 "
              "simulated years; D15); job IDs and runtimes (`notes/tuning-round-1.md`, `notes/overnight-report-3.md`); "
              "the first run's checkpoint diagnostic (`notes/dqn-vs-baseline.md`); the step-1 target check "
              "(`notes/echelon-exploration.md`; in-sample, tuning years only)."]
    return "\n".join(lines) + "\n"


def build(out: Path = OUT, fig_dir: Path = FIG_DIR) -> dict[str, Path]:
    style()
    (out / "tables").mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary, first, extra = load_json(ROUND / "summary.json"), load_json(FIRST_RUN), load_json(EXTRA)
    test, hold = test_rows(), holdout_rows()
    test_res = load_json(ECHELON_TEST)["comparison"]
    hold_res = load_json(HOLDOUT)["comparison"]
    targets = {"settled": [60, 24, 32], "echelon": load_json(ECHELON_TEST)["echelon_targets"]}
    files = {
        "main_test": out / "tables" / "main_table_test_years.md",
        "main_holdout": out / "tables" / "main_table_holdout_years.md",
        "tuning": out / "tables" / "tuning_round_table.md",
        "first": out / "tables" / "first_run_table.md",
        "csv": out / "tables" / "final_comparison.csv",
        "facts": out / "facts-sheet.md",
        "stats": out / "statistics.md",
        "fig1": fig_dir / "fig1_centering_effect.png",
        "fig2": fig_dir / "fig2_tuning_round_curves.png",
        "fig3": fig_dir / "fig3_paired_differences.png",
        "fig4": fig_dir / "fig4_where_the_gain_comes_from.png",
    }
    files["main_test"].write_text(markdown(test_res, "Main table, test years (900000–900049): settled vs echelon vs V2", targets))
    files["main_holdout"].write_text(markdown(hold_res, "Main table, holdout years (950000–950049; headline, D29): settled vs echelon vs V2", targets))
    files["tuning"].write_text(tuning_round_table(summary))
    files["first"].write_text(first_run_table(first))
    comparison_csv(test_res, hold_res, files["csv"])
    dec = decomposition(*test)
    stats = statistics(test, hold)
    files["stats"].write_text(statistics_markdown(stats))
    files["facts"].write_text(facts_sheet(facts(test_res, hold_res, summary, first, dec, extra, stats)))
    curves = round_curves()
    base = summary["baseline_tuning"]["mean_total_reward"]
    fig_centering(curves, base, files["fig1"])
    fig_round(curves, base, files["fig2"])
    fig_paired(test, hold, files["fig3"])
    fig_breakdown(test, files["fig4"])
    return files


if __name__ == "__main__":
    for name, path in build().items():
        print(f"{name}: {rel(path)}")
