"""Supplementary analyses: why DQN wins, and robustness to shifted demand.

They never change the headline results (D29 holdout, test years). Each runs exactly
once, on its own fresh seed range, with a plan committed before the run. The results
go to ``archive/<name>/``, and the command refuses to run if that folder exists.

``behaviour``   Policy behaviour on seeds.behaviour (notes/plan-behaviour.md): order and
                shipment distributions, shortage days, stock over time, implied
                order-up-to levels.
``robustness``  The same models and targets under shifted demand on seeds.robustness
                (notes/plan-robustness.md). No retraining and no retuning. Only the
                Poisson demand means change; lead times stay as configured.
``robustness-material``  Re-renders notes/report-material/robustness.md from the saved
                robustness.json. No policy is run.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.baseline import save_rows, tuned_policy
from src.echelon_baseline import EchelonOrderUpToPolicy, load_echelon_config
from src.env import RestockEnv, load_config
from src.evaluate import evaluate, seed_range
from src.final_eval import (ARCHIVE, V2_CHECKPOINTS, V2_CONFIG, check_same_environment, git_commit,
                            load_v2_policy, markdown, targets_of, three_way, verify_checkpoints)
from src.train_dqn import load_run_config

ROOT = Path(__file__).resolve().parent.parent
MATERIAL = ROOT / "notes" / "report-material"
FEATURES = ["depot", "store_a", "store_b", "depot_pipe", "b_pipe1", "b_pipe2"]
POLICY_ORDER = ["settled", "echelon", "v2"]
ROBUSTNESS_SETTINGS = {  # name -> (label, Store A demand mean, Store B demand mean); lead times never change
    "original": ("Original demand (reference)", 20, 10),
    "minus20": ("Both demand means −20%", 16, 8),
    "plus20": ("Both demand means +20%", 24, 12),
    "b15": ("Store B demand mean 15", 20, 15),
}
STOCK_WINDOWS = [(50, 70), (150, 170), (250, 270)]  # decision days shown in the stock figure (plan)

PolicyLoader = Callable[[Path, dict[str, Any]], Any]


# ---------------------------------------------------------------- seeds and policies
def fresh_seeds(config: dict[str, Any], name: str) -> list[int]:
    """A named seed range, checked to overlap no other range or seed the project uses."""
    seeds = set(seed_range(config, name))
    others: dict[str, set[int]] = {}
    for other, spec in config["seeds"].items():
        if other != name and isinstance(spec, dict):
            others[other] = set(seed_range(config, other))
    sanity = set(seed_range(config, "sanity"))
    offset = int(config["seeds"]["random_policy_offset"])
    others["training"] = {int(s) for s in config["dqn"]["training_seeds"]}
    others["random_policy"] = {offset} | {offset + s for s in sanity}
    for other, used in others.items():
        if used & seeds:
            raise RuntimeError(f"seeds.{name} overlaps the {other} seeds")
    return sorted(seeds)


def build_policies(paths: dict[int, Path], configs: dict[str, dict[str, Any]],
                   load_policy: PolicyLoader = load_v2_policy) -> dict[str, tuple[Any, dict[str, Any]]]:
    """name -> (policy, the config it is evaluated with)."""
    targets = targets_of(configs["settled"], configs["echelon"])
    out = {"settled": (tuned_policy(configs["settled"]), configs["settled"]),
           "echelon": (EchelonOrderUpToPolicy(*targets["echelon"], config=configs["echelon"]), configs["echelon"])}
    for seed in sorted(paths):
        out[f"v2_{seed}"] = (load_policy(paths[seed], configs["v2"]), configs["v2"])
    return out


def base_configs(demand: tuple[int, int] | None = None) -> dict[str, dict[str, Any]]:
    configs = {"settled": load_config(), "echelon": load_echelon_config(), "v2": load_run_config(V2_CONFIG)}
    if demand is not None:
        configs = {k: copy.deepcopy(c) for k, c in configs.items()}
        for c in configs.values():
            c["demand_mean"] = {"store_a": demand[0], "store_b": demand[1]}
    check_same_environment(*configs.values())
    return configs


# ---------------------------------------------------------------- behaviour
def log_year(env: RestockEnv, policy, seed: int) -> list[dict[str, Any]]:
    """One year, one row per decision day: observation, decision, shipments, next day's demand and sales."""
    if hasattr(policy, "reset"):
        policy.reset(seed)
    obs, _ = env.reset(seed=seed)
    rows, truncated = [], False
    while not truncated:
        s = env.parse_observation(obs)
        before = {"depot": s["depot"], "store_a": s["store_a"], "store_b": s["store_b"],
                  "depot_pipe": sum(s["pipe_depot"]), "b_pipe1": s["pipe_b"][0], "b_pipe2": s["pipe_b"][1]}
        obs, reward, _, truncated, info = env.step(policy(obs))
        rows.append({"seed": seed, "day": info["day"] - 1, **before, "order": info["depot_order"],
                     "req_a": info["requested_a"], "req_b": info["requested_b"], "ship_a": info["shipped_a"],
                     "ship_b": info["shipped_b"], "demand_a": info["demand_a"], "sales_a": info["sales_a"],
                     "demand_b": info["demand_b"], "sales_b": info["sales_b"], "reward": reward})
    return rows


def _array(rows: list[dict[str, Any]], key: str) -> np.ndarray:
    return np.array([r[key] for r in rows], dtype=float)


def _r2(y: np.ndarray, x: np.ndarray) -> float:
    X = np.column_stack([np.ones(len(y)), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    total = ((y - y.mean()) ** 2).sum()
    return float(1 - (resid ** 2).sum() / total) if total > 0 else float("nan")


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def implied_levels(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Own inventory position + requested quantity, per decision (see the plan)."""
    depot_pos = _array(rows, "depot") - _array(rows, "ship_a") - _array(rows, "ship_b") + _array(rows, "depot_pipe")
    b_pos = _array(rows, "store_b") + _array(rows, "b_pipe1") + _array(rows, "b_pipe2")
    return {"depot": depot_pos + _array(rows, "order"), "store_a": _array(rows, "store_a") + _array(rows, "req_a"),
            "store_b": b_pos + _array(rows, "req_b"),
            "_positions": {"depot": depot_pos, "store_a": _array(rows, "store_a"), "store_b": b_pos}}


def analyse_policy(rows: list[dict[str, Any]], grids: dict[str, list[int]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_decisions": len(rows), "distributions": {}}
    for key, grid in (("order", grids["depot"]), ("req_a", grids["a"]), ("req_b", grids["b"])):
        v = _array(rows, key)
        out["distributions"][key] = {"mean": float(v.mean()), "std": float(v.std()),
                                     "share": {str(g): float((v == g).mean()) for g in grid}}
    # shortage days: requested A + B more than the depot stock at the decision
    req, depot = _array(rows, "req_a") + _array(rows, "req_b"), _array(rows, "depot")
    shortage = req > depot
    shipped = _array(rows, "ship_a") + _array(rows, "ship_b")
    # arrival day of a decision's shipment: A the next day (same row), B three days later (row + 2, same year)
    seeds, days = _array(rows, "seed"), _array(rows, "day")
    index = {(int(s), int(d)): i for i, (s, d) in enumerate(zip(seeds, days))}
    b_arrival = np.array([index.get((int(s), int(d) + 2), -1) for s, d in zip(seeds, days)])

    def fill(mask, row_idx, store):
        idx = row_idx[mask & (row_idx >= 0)]
        dem = sum(rows[i][f"demand_{store}"] for i in idx)
        return float(sum(rows[i][f"sales_{store}"] for i in idx) / dem) if dem else float("nan")
    same = np.arange(len(rows))
    out["shortage"] = {"share_of_days": float(shortage.mean()), "n_days": int(shortage.sum()),
                       "mean_shortfall": float((req - shipped)[shortage].mean()) if shortage.any() else 0.0,
                       "fill_a_on_arrival_shortage": fill(shortage, same, "a"),
                       "fill_a_on_arrival_other": fill(~shortage, same, "a"),
                       "fill_b_on_arrival_shortage": fill(shortage, b_arrival, "b"),
                       "fill_b_on_arrival_other": fill(~shortage, b_arrival, "b")}
    levels = implied_levels(rows)
    feats = {f: _array(rows, f) for f in FEATURES}
    X = np.column_stack([feats[f] for f in FEATURES])
    out["implied_level"] = {}
    for loc, decision in (("depot", "order"), ("store_a", "req_a"), ("store_b", "req_b")):
        lvl, y = levels[loc], _array(rows, decision)
        out["implied_level"][loc] = {
            "mean": float(lvl.mean()), "std": float(lvl.std()),
            "corr": {f: _corr(lvl, feats[f]) for f in FEATURES},
            "r2_own_position": _r2(y, levels["_positions"][loc]), "r2_all_observation": _r2(y, X)}
    return out


def pooled(logs: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    out = {"settled": logs["settled"], "echelon": logs["echelon"]}
    out["v2"] = [r for name in sorted(logs) if name.startswith("v2_") for r in logs[name]]
    return out


def behaviour_markdown(result: dict[str, Any]) -> str:
    names = {"settled": "Settled (60/24/32)", "echelon": "Echelon (120/28/36)", "v2": "V2 DQN (5 seeds pooled)"}
    a = result["analysis"]
    L = ["# Policy behaviour (supplementary; seeds 960000–960019, 20 years)", "",
         "Plan: `notes/plan-behaviour.md`. Data: `archive/behaviour/`. This explains the headline result; it never changes it.", "",
         "## 1. Orders and shipments", "",
         "| Policy | Depot order: mean (std) | Ship request A: mean (std) | Ship request B: mean (std) |", "|---|---|---|---|"]
    for p in POLICY_ORDER:
        d = a[p]["distributions"]
        L.append(f"| {names[p]} | " + " | ".join(f"{d[k]['mean']:.2f} ({d[k]['std']:.2f})" for k in ("order", "req_a", "req_b")) + " |")
    L += ["", "V2 per seed (mean depot order / request A / request B): " + "; ".join(
        f"{s}: {v['order']:.2f} / {v['req_a']:.2f} / {v['req_b']:.2f}" for s, v in result["v2_per_seed_means"].items()), ""]
    for key, label in (("order", "Depot order"), ("req_a", "Requested shipment to A"), ("req_b", "Requested shipment to B")):
        grid = list(a["settled"]["distributions"][key]["share"])
        L += [f"**{label}: share of decision days per value**", "",
              "| Policy | " + " | ".join(grid) + " |", "|---|" + "---|" * len(grid)]
        for p in POLICY_ORDER:
            L.append(f"| {names[p]} | " + " | ".join(f"{100 * a[p]['distributions'][key]['share'][g]:.1f}%" for g in grid) + " |")
        L.append("")
    L += ["## 2. Shortage days (requested A + B > depot stock, so the split applies)", "",
          "| Policy | Share of days | Mean shortfall (units) | Fill A on arrival: shortage / other days | Fill B on arrival: shortage / other days |",
          "|---|---|---|---|---|"]
    for p in POLICY_ORDER:
        s = a[p]["shortage"]
        L.append(f"| {names[p]} | {100 * s['share_of_days']:.1f}% ({s['n_days']}) | {s['mean_shortfall']:.1f} | "
                 f"{100 * s['fill_a_on_arrival_shortage']:.1f}% / {100 * s['fill_a_on_arrival_other']:.1f}% | "
                 f"{100 * s['fill_b_on_arrival_shortage']:.1f}% / {100 * s['fill_b_on_arrival_other']:.1f}% |")
    L += ["", "Fill rate on the day the decision's shipment arrives: Store A the next day, Store B three days later.", "",
          "## 3. Implied order-up-to levels (own position + requested quantity)", "",
          "| Policy | Location | Mean (std) | R²: own position only | R²: all 6 observation values | Strongest correlation with another value |",
          "|---|---|---|---|---|---|"]
    for p in POLICY_ORDER:
        for loc in ("depot", "store_a", "store_b"):
            il = a[p]["implied_level"][loc]
            corr = {f: c for f, c in il["corr"].items() if not np.isnan(c)}
            top = max(corr, key=lambda f: abs(corr[f])) if corr else "—"
            top_txt = f"{top} ({corr[top]:+.2f})" if corr else "—"
            L.append(f"| {names[p]} | {loc} | {il['mean']:.1f} ({il['std']:.1f}) | {il['r2_own_position']:.3f} | "
                     f"{il['r2_all_observation']:.3f} | {top_txt} |")
    L += ["", "Observation values: depot, store_a, store_b (stock), depot_pipe (supplier order arriving tomorrow), "
          "b_pipe1 / b_pipe2 (Store B shipments arriving in 1 / 2 days)."]
    return "\n".join(L) + "\n"


def behaviour_figures(logs: dict[str, list[dict[str, Any]]], analysis: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.report_material import POLICY_COLORS, POLICY_NAMES, style
    style()
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    # stock over time
    year = min(r["seed"] for r in logs["settled"])
    series = {"settled": [r for r in logs["settled"] if r["seed"] == year],
              "v2": [r for r in logs["v2_200000"] if r["seed"] == year]}
    fig, axes = plt.subplots(3, len(STOCK_WINDOWS), figsize=(12, 7.5), sharey="row", squeeze=False)
    for col, (d0, d1) in enumerate(STOCK_WINDOWS):
        for row, (key, label) in enumerate((("depot", "Depot"), ("store_a", "Store A"), ("store_b", "Store B"))):
            ax = axes[row, col]
            for p, name in (("settled", POLICY_NAMES["settled"]), ("v2", "V2 DQN (seed 200000)")):
                pts = [r for r in series[p] if d0 <= r["day"] <= d1]
                ax.plot([r["day"] for r in pts], [r[key] for r in pts], color=POLICY_COLORS[p], lw=2,
                        marker="o", ms=3, label=name)
            if col == 0:
                ax.set_ylabel(f"{label} stock (units)")
            if row == 0:
                ax.set_title(f"Days {d0}–{d1}")
            if row == 2:
                ax.set_xlabel("Day of the year")
    axes[0, 0].legend(frameon=False, loc="upper left")
    fig.suptitle(f"Stock at the end of each day (after sales, before shipping), year {year}", fontsize=12)
    fig.tight_layout()
    files["stock"] = out_dir / "fig_stock_weeks.png"
    fig.savefig(files["stock"], dpi=200)
    plt.close(fig)
    # action distributions
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    width = 0.27
    for ax, (key, label) in zip(axes, (("order", "Depot order"), ("req_a", "Requested shipment to Store A"),
                                       ("req_b", "Requested shipment to Store B"))):
        grid = list(analysis["settled"]["distributions"][key]["share"])
        for i, p in enumerate(POLICY_ORDER):
            vals = [100 * analysis[p]["distributions"][key]["share"][g] for g in grid]
            ax.bar(np.arange(len(grid)) + (i - 1) * width, vals, width=width - 0.03, color=POLICY_COLORS[p],
                   label=POLICY_NAMES[p])
        ax.set_xticks(range(len(grid)), grid)
        ax.set_xlabel("Units")
        ax.set_title(label)
    axes[0].set_ylabel("Share of decision days (%)")
    axes[0].legend(frameon=False)
    fig.suptitle("How often each quantity is chosen (20 behaviour years; V2 pooled over 5 seeds)", fontsize=12)
    fig.tight_layout()
    files["actions"] = out_dir / "fig_action_distributions.png"
    fig.savefig(files["actions"], dpi=200)
    plt.close(fig)
    # implied depot level against V2's most correlated observation value
    corr = {f: c for f, c in analysis["v2"]["implied_level"]["depot"]["corr"].items() if not np.isnan(c)}
    feat = max(corr, key=lambda f: abs(corr[f]))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for p in ("settled", "v2"):
        rows = logs["settled"] if p == "settled" else [r for n in sorted(logs) if n.startswith("v2_") for r in logs[n]]
        x, lvl = _array(rows, feat), implied_levels(rows)["depot"]
        xs = [v for v in np.unique(x) if (x == v).sum() >= 30]
        means = [lvl[x == v].mean() for v in xs]
        sds = [lvl[x == v].std() for v in xs]
        ax.errorbar(xs, means, yerr=sds, color=POLICY_COLORS[p], lw=2, marker="o", ms=4, capsize=2,
                    label=POLICY_NAMES[p] if p == "settled" else "V2 DQN (5 seeds)")
    ax.set_xlabel(f"{feat} (units; values seen on at least 30 decision days)")
    ax.set_ylabel("Implied depot order-up-to level\n(position + order; mean ± std)")
    ax.set_title(f"The depot's implied target against {feat}")
    ax.legend(frameon=False)
    fig.tight_layout()
    files["implied"] = out_dir / "fig_implied_depot_level.png"
    fig.savefig(files["implied"], dpi=200)
    plt.close(fig)
    return files


def run_behaviour(checkpoint_dir: Path, archive: Path = ARCHIVE, material: Path = MATERIAL,
                  checkpoints: dict[int, tuple[str, str]] = V2_CHECKPOINTS,
                  load_policy: PolicyLoader = load_v2_policy, figures: bool = True) -> dict[str, Any]:
    out_dir = archive / "behaviour"
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists: the behaviour analysis was already run")
    paths = verify_checkpoints(checkpoint_dir, checkpoints)
    configs = base_configs()
    seeds = fresh_seeds(configs["settled"], "behaviour")
    logs = {}
    for name, (policy, config) in build_policies(paths, configs, load_policy).items():
        env = RestockEnv(config)
        logs[name] = [row for s in seeds for row in log_year(env, policy, s)]
    actions = configs["settled"]["actions"]
    grids = {"depot": [int(v) for v in actions["depot_order"]], "a": [int(v) for v in actions["ship_store_a"]],
             "b": [int(v) for v in actions["ship_store_b"]]}
    pool = pooled(logs)
    analysis = {p: analyse_policy(pool[p], grids) for p in POLICY_ORDER}
    v2_means = {name.split("_")[1]: {k: float(_array(logs[name], k).mean()) for k in ("order", "req_a", "req_b")}
                for name in sorted(logs) if name.startswith("v2_")}
    out_dir.mkdir(parents=True)
    for name, rows in logs.items():
        save_rows(rows, out_dir / f"{name}_decisions.csv")
    record = {"evaluated_at": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
              "plan": "notes/plan-behaviour.md", "seeds": [seeds[0], seeds[-1]], "supplementary": True,
              "analysis": analysis, "v2_per_seed_means": v2_means}
    (out_dir / "behaviour.json").write_text(json.dumps(record, indent=2, default=float))
    mat = material / "behaviour"
    mat.mkdir(parents=True, exist_ok=True)
    (mat / "behaviour.md").write_text(behaviour_markdown(record))
    if figures:
        behaviour_figures(logs, analysis, mat)
    return record


def behaviour_posthoc(archive: Path = ARCHIVE, material: Path = MATERIAL) -> str:
    """Post-hoc checks from the saved behaviour logs only (no policy is run).

    Added after the run: a nested R² (own position + the 6 observation values), because
    the plan's depot models were not nested; and direct correlations of each request
    with the other store's stock and with the depot's own position.
    """
    def load(name):
        with open(archive / "behaviour" / f"{name}_decisions.csv", newline="") as f:
            return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    v2_files = sorted((archive / "behaviour").glob("v2_*_decisions.csv"))
    logs = {"settled": load("settled"), "echelon": load("echelon"),
            "v2": [r for p in v2_files for r in load(p.name.replace("_decisions.csv", ""))]}
    names = {"settled": "Settled", "echelon": "Echelon", "v2": "V2 DQN (5 seeds pooled)"}
    L = ["# Behaviour: post-hoc checks from the saved logs", "",
         "Computed by `python -m src.supplementary behaviour-posthoc` from `archive/behaviour/*_decisions.csv`; no policy "
         "was run. These checks were added after the run. The plan's depot R² models were not nested (the depot position "
         "uses today's shipments, which are not among the 6 observation values), so a nested model is added here.", "",
         "| Policy | R² own position → own + 6 values: depot order | request A | request B | corr(order, depot position) "
         "| corr(request B, Store A stock) | corr(request A, Store B stock) | Mean (requested A+B) ÷ depot stock | Days requesting 32 for A "
         "| Mean request B when Store A ≤ 2 / ≥ 8 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for p in POLICY_ORDER:
        rows = logs[p]
        lv = implied_levels(rows)
        pos, X = lv["_positions"], np.column_stack([_array(rows, f) for f in FEATURES])
        r2 = {}
        for loc, dec in (("depot", "order"), ("store_a", "req_a"), ("store_b", "req_b")):
            y = _array(rows, dec)
            r2[loc] = f"{_r2(y, pos[loc]):.2f} → {_r2(y, np.column_stack([pos[loc], X])):.2f}"
        sa, rb = _array(rows, "store_a"), _array(rows, "req_b")
        ratio = ((_array(rows, "req_a") + rb) / np.maximum(_array(rows, "depot"), 1)).mean()
        L.append(f"| {names[p]} | {r2['depot']} | {r2['store_a']} | {r2['store_b']} | "
                 f"{_corr(_array(rows, 'order'), pos['depot']):+.2f} | {_corr(rb, sa):+.2f} | "
                 f"{_corr(_array(rows, 'req_a'), _array(rows, 'store_b')):+.2f} | {ratio:.2f} | "
                 f"{100 * (_array(rows, 'req_a') == 32).mean():.1f}% | {rb[sa <= 2].mean():.1f} / {rb[sa >= 8].mean():.1f} |")
    text = "\n".join(L) + "\n"
    (material / "behaviour").mkdir(parents=True, exist_ok=True)
    (material / "behaviour" / "posthoc.md").write_text(text)
    return text


# ---------------------------------------------------------------- robustness
def run_robustness(checkpoint_dir: Path, archive: Path = ARCHIVE, material: Path = MATERIAL,
                   checkpoints: dict[int, tuple[str, str]] = V2_CHECKPOINTS,
                   load_policy: PolicyLoader = load_v2_policy, evaluate_fn=evaluate) -> dict[str, Any]:
    out_dir = archive / "robustness"
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists: the robustness check was already run")
    paths = verify_checkpoints(checkpoint_dir, checkpoints)
    seeds = fresh_seeds(base_configs()["settled"], "robustness")
    results, rows_by_setting = {}, {}
    for setting, (label, mean_a, mean_b) in ROBUSTNESS_SETTINGS.items():
        configs = base_configs((mean_a, mean_b))
        policies = build_policies(paths, configs, load_policy)
        evals = {name: evaluate_fn(policy, seeds, config) for name, (policy, config) in policies.items()}
        v2_names = sorted(n for n in evals if n.startswith("v2_"))
        comparison = three_way(evals["settled"]["episodes"], evals["echelon"]["episodes"],
                               [evals[n]["episodes"] for n in v2_names], [int(n.split("_")[1]) for n in v2_names])
        results[setting] = {"label": label, "demand_mean": {"store_a": mean_a, "store_b": mean_b},
                            "comparison": comparison}
        rows_by_setting[setting] = evals
    out_dir.mkdir(parents=True)
    for setting, evals in rows_by_setting.items():
        for name, ev in evals.items():
            save_rows(ev["episodes"], out_dir / setting / f"{name}_years.csv")
    targets = targets_of(load_config(), load_echelon_config())
    record = {"evaluated_at": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
              "plan": "notes/plan-robustness.md", "seeds": [seeds[0], seeds[-1]], "supplementary": True,
              "trained_and_tuned_on": "original demand only (Store A 20, Store B 10)", "settings": results}
    (out_dir / "robustness.json").write_text(json.dumps(record, indent=2, default=float))
    (out_dir / "robustness.md").write_text(robustness_detail(record, targets))
    material.mkdir(parents=True, exist_ok=True)
    (material / "robustness.md").write_text(robustness_material(record, targets))
    return record


def setting_title(name: str, result: dict[str, Any]) -> str:
    """Display title of a robustness setting, e.g. "Store B demand mean 15 (demand means: A 20, B 15)".

    Uses the current label from ROBUSTNESS_SETTINGS, not the label stored in the record: the one-time
    run stored shorter labels such as "Store B mean 15", where "mean" was always the Poisson demand mean.
    """
    d = result["demand_mean"]
    return f"{ROBUSTNESS_SETTINGS[name][0]} (demand means: A {d['store_a']}, B {d['store_b']})"


def robustness_detail(record: dict[str, Any], targets: dict[str, list[int]]) -> str:
    return "\n".join(markdown(r["comparison"], setting_title(name, r), targets) for name, r in record["settings"].items())


def robustness_material(record: dict[str, Any], targets: dict[str, list[int]]) -> str:
    return robustness_summary(record) + "\n## Full tables\n\n" + robustness_detail(record, targets)


def rerender_robustness(archive: Path = ARCHIVE, material: Path = MATERIAL) -> Path:
    """Re-render notes/report-material/robustness.md from the saved robustness.json. No policy is run."""
    record = json.loads((archive / "robustness" / "robustness.json").read_text())
    material.mkdir(parents=True, exist_ok=True)
    path = material / "robustness.md"
    path.write_text(robustness_material(record, targets_of(load_config(), load_echelon_config())))
    return path


def robustness_summary(record: dict[str, Any]) -> str:
    L = ["# Robustness to shifted demand (supplementary)", "",
         "**DQN was trained only on the original demand (Store A 20, Store B 10), and the baselines were tuned only on it. "
         "Nothing was retrained or retuned for these settings.** Seeds 970000–970049 (50 years, the same in every setting). "
         "Plan: `notes/plan-robustness.md`. Data: `archive/robustness/`.", "",
         "**Only the Poisson demand means change.** The lead times (depot 2 days, Store A 1 day, Store B 3 days), prices, "
         "holding costs, action grid and starting-stock distribution are unchanged. In \"Store B demand mean 15\", Store B's "
         "daily demand is Poisson with mean 15 instead of 10; its lead time is still 3 days.", "",
         "Supplementary: reported as a limitation, and the headline results are unchanged (D31).", "",
         "| Setting | Settled reward | Echelon reward | V2 reward (± seeds) | Fill overall: settled / echelon / V2 | V2 − settled (years better) | V2 − echelon (years better) |",
         "|---|---|---|---|---|---|---|"]
    for name, r in record["settings"].items():
        m, p = r["comparison"]["metrics"], r["comparison"]["paired"]
        L.append(f"| {setting_title(name, r)} | "
                 f"{m['settled']['mean_total_reward']['value']:,.0f} | {m['echelon']['mean_total_reward']['value']:,.0f} | "
                 f"{m['v2']['mean_total_reward']['value']:,.0f} ± {m['v2']['mean_total_reward']['std_over_seeds']:,.0f} | "
                 + " / ".join(f"{100 * m[n]['fill_rate']['value']:.1f}%" for n in POLICY_ORDER) + " | "
                 f"{p['v2_minus_settled']['mean_difference']:+,.0f} ({p['v2_minus_settled']['years_better']} of 50) | "
                 f"{p['v2_minus_echelon']['mean_difference']:+,.0f} ({p['v2_minus_echelon']['years_better']} of 50) |")
    return "\n".join(L) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("behaviour", "robustness"):
        p = sub.add_parser(name)
        p.add_argument("--checkpoint-dir", type=Path, required=True, help="folder with the results-v1 checkpoint files")
    sub.add_parser("behaviour-posthoc", help="post-hoc checks from the saved behaviour logs (no policy is run)")
    sub.add_parser("robustness-material", help="re-render notes/report-material/robustness.md from the saved "
                                               "robustness.json (no policy is run)")
    args = parser.parse_args()
    if args.cmd == "behaviour-posthoc":
        print(behaviour_posthoc())
        return
    if args.cmd == "robustness-material":
        print(f"wrote {rerender_robustness().relative_to(ROOT)}")
        return
    if args.cmd == "behaviour":
        record = run_behaviour(args.checkpoint_dir)
        print((MATERIAL / "behaviour" / "behaviour.md").read_text())
    else:
        record = run_robustness(args.checkpoint_dir)
        print((MATERIAL / "robustness.md").read_text().split("## Full tables")[0])
    print(f"commit {record['git_commit'][:7]}")


if __name__ == "__main__":
    main()
