"""Echelon order-up-to policy: an EXPLORATORY reference for issue #9 (Q28).

This is NOT the settled baseline. The settled order-up-to policy (D8-D12) in
``src/baseline.py`` and its targets in ``configs/default.yaml`` are unchanged.
This module only answers a question for the team vote in #9: how much of
DQN's gain would a slightly smarter heuristic already get?

The only difference from the settled policy is the depot rule:

- Settled (D8): depot position = depot stock after today's shipments
  + supplier orders on the way. Store stock is not counted.
- Echelon: depot position = depot stock after today's shipments
  + supplier orders on the way
  + stock on both store shelves
  + depot->store shipments on the way, including today's.

Today's shipments move units from the depot into the store pipeline, so the
echelon position does not depend on them. The store rule (D9), the rounding
(D10) and the proportional split (D11, applied by the environment) are
exactly as in the settled baseline.

Tuning uses the same procedure as D12: the same target ranges, a full grid,
the same 20 tuning years for every candidate, the highest mean undiscounted
365-day reward wins, and a range is widened if the best value lands on its
edge. Only the tuning years are ever used: there is no option to evaluate
anything on the test years here.

Usage:
    python -m src.echelon_baseline grid-search --workers 4
    python -m src.echelon_baseline compare --v2-run-dirs DIR [DIR ...]
    python -m src.echelon_baseline fine-check --workers 4

``fine-check`` is a supplementary check, not part of the D12 procedure: it
re-searches both rules (settled and echelon) with step 1 around their grid
optimum, to see how much the coarse grid steps cost each of them (Q28).
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src import baseline
from src.baseline import OrderUpToPolicy, best_row, edge_report, inclusive_range, round_to_grid, save_rows
from src.env import load_config, split_shipments
from src.evaluate import evaluate, seed_range
from src.train_dqn import load_run_config

ROOT = Path(__file__).resolve().parent.parent
ECHELON_CONFIG = ROOT / "configs" / "echelon_exploration.yaml"
V2_CONFIG = ROOT / "configs" / "tuning_round_1" / "v2.yaml"
RESULTS_DIR = ROOT / "results" / "echelon"
TARGET_KEYS = ("depot_target", "store_a_target", "store_b_target")


class EchelonOrderUpToPolicy(OrderUpToPolicy):
    """Order-up-to policy whose depot counts the whole downstream system."""

    def decide(self, obs) -> tuple[int, int, int]:
        s = self._spec.parse_observation(obs)

        # Stores: identical to the settled policy (D9, D10).
        need_a = self.store_a_target - (s["store_a"] + sum(s["pipe_a"]))
        need_b = self.store_b_target - (s["store_b"] + sum(s["pipe_b"]))
        request_a = round_to_grid(need_a, self._spec.ship_a_grid)
        request_b = round_to_grid(need_b, self._spec.ship_b_grid)
        ship_a, ship_b = split_shipments(s["depot"], request_a, request_b)

        # Depot: echelon inventory position (the only change).
        position = self.echelon_position(s, ship_a, ship_b)
        order = round_to_grid(self.depot_target - position, self._spec.depot_grid)
        return order, request_a, request_b

    @staticmethod
    def echelon_position(s: dict[str, Any], ship_a: int, ship_b: int) -> int:
        """Depot stock after shipping + supplier pipeline + store shelves + store pipelines (incl. today's)."""
        depot_after_shipping = s["depot"] - ship_a - ship_b
        store_pipelines = sum(s["pipe_a"]) + sum(s["pipe_b"]) + ship_a + ship_b
        return depot_after_shipping + sum(s["pipe_depot"]) + s["store_a"] + s["store_b"] + store_pipelines


# ---------------------------------------------------------------- config
def load_echelon_config(path: Path = ECHELON_CONFIG) -> dict[str, Any]:
    """configs/default.yaml with the grid ranges and echelon block of the exploration file."""
    config = load_config()
    with open(path) as f:
        extra = yaml.safe_load(f)
    config["grid_search"] = extra["grid_search"]
    config["echelon"] = extra["echelon"]
    config["widen_steps"] = int(extra["widen_steps"])
    config["fine_check"] = extra["fine_check"]
    return config


def tuning_seeds(config: dict[str, Any]) -> list[int]:
    """The tuning years, checked to be disjoint from the test years."""
    seeds = seed_range(config, "tuning")
    test = config["seeds"]["test"]
    test_range = range(int(test["start"]), int(test["start"]) + int(test["count"]))
    if any(s in test_range for s in seeds):
        raise RuntimeError("tuning seeds overlap the test seeds")
    return seeds


# ---------------------------------------------------------------- grid search
POLICIES = {"settled": OrderUpToPolicy, "echelon": EchelonOrderUpToPolicy}


def _evaluate_candidate(targets: tuple[int, int, int]) -> dict[str, Any]:
    config, seeds = baseline._worker["config"], baseline._worker["seeds"]
    policy = POLICIES[config.get("policy_kind", "echelon")](*targets, config=config)
    summary = evaluate(policy, seeds, config)["summary"]
    return {"depot_target": targets[0], "store_a_target": targets[1], "store_b_target": targets[2], **summary}


def _run(candidates: list[tuple[int, int, int]], config: dict[str, Any], seeds: list[int],
         workers: int, niceness: int) -> list[dict[str, Any]]:
    if not candidates:
        return []
    with Pool(workers, initializer=baseline._init_worker, initargs=(config, seeds, niceness)) as pool:
        return list(pool.imap_unordered(_evaluate_candidate, candidates, chunksize=8))


def widen(grids: dict[str, list[int]], edges: dict[str, str | None], steps: int) -> dict[str, list[int]]:
    """Extend every range whose best value is on an edge by ``steps`` grid steps (never below 0)."""
    out = {}
    for key, values in grids.items():
        step = values[1] - values[0]
        if edges[key] == "upper edge":
            values = values + [values[-1] + step * i for i in range(1, steps + 1)]
        elif edges[key] == "lower edge":
            lower = [values[0] - step * i for i in range(steps, 0, -1) if values[0] - step * i >= 0]
            values = lower + values
        out[key] = values
    return out


def grid_search(config: dict[str, Any], seeds: list[int], workers: int, niceness: int = 10,
                max_rounds: int = 5, run=_run) -> dict[str, Any]:
    """Full grid on the tuning years, widening edge ranges as in D12."""
    grids = {k: inclusive_range(config["grid_search"][k]) for k in TARGET_KEYS}
    done: dict[tuple[int, int, int], dict[str, Any]] = {}
    history = []
    for round_no in range(1, max_rounds + 1):
        candidates = [c for c in itertools.product(*(grids[k] for k in TARGET_KEYS)) if c not in done]
        for row in run(candidates, config, seeds, workers, niceness):
            done[(row["depot_target"], row["store_a_target"], row["store_b_target"])] = row
        best = best_row(list(done.values()))
        edges = edge_report(best, grids)
        history.append({"round": round_no, "ranges": {k: [v[0], v[-1], v[1] - v[0]] for k, v in grids.items()},
                        "new_candidates": len(candidates), "best": {k: best[k] for k in TARGET_KEYS}, "edges": edges})
        print(f"round {round_no}: {len(candidates)} new candidates, best {[best[k] for k in TARGET_KEYS]} "
              f"({best['mean_total_reward']:,.0f}), edges {edges}", flush=True)
        widened = widen(grids, edges, config["widen_steps"])
        if widened == grids:
            break
        grids = widened
    else:
        raise RuntimeError(f"best value still on an edge after {max_rounds} widening rounds")
    rows = sorted(done.values(), key=lambda r: tuple(r[k] for k in TARGET_KEYS))
    return {"rows": rows, "best": best, "history": history,
            "final_ranges": {k: [v[0], v[-1], v[1] - v[0]] for k, v in grids.items()}}


def fine_check(config: dict[str, Any], seeds: list[int], workers: int, niceness: int = 10,
               run=_run) -> dict[str, Any]:
    """Supplementary: step-1 search around each rule's grid optimum (tuning years only)."""
    fc = config["fine_check"]
    centers = {"settled": [config["baseline"][k] for k in TARGET_KEYS],
               "echelon": [config["echelon"][k] for k in TARGET_KEYS]}
    out = {}
    for kind, center in centers.items():
        cfg = copy.deepcopy(config)
        cfg["policy_kind"] = kind
        cfg["widen_steps"] = int(fc["widen_steps"])
        radius = {"depot_target": fc["depot_radius"], "store_a_target": fc["store_radius"],
                  "store_b_target": fc["store_radius"]}
        cfg["grid_search"] = {k: {"start": max(0, c - radius[k]), "stop": c + radius[k], "step": int(fc["step"])}
                              for k, c in zip(TARGET_KEYS, center)}
        print(f"fine check, {kind} rule, around {center}", flush=True)
        result = grid_search(cfg, seeds, workers, niceness, run=run)
        out[kind] = {"center": center, "best": result["best"], "history": result["history"],
                     "n_candidates": len(result["rows"]), "rows": result["rows"]}
    return out


# ---------------------------------------------------------------- comparison
def per_year_rewards(policy, seeds: list[int], config: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    result = evaluate(policy, seeds, config)
    return np.array([e["total_reward"] for e in result["episodes"]], dtype=float), result["summary"]


def paired(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    d = a - b
    return {"mean_difference": float(d.mean()), "std_difference": float(d.std(ddof=1)),
            "years_better": int((d > 0).sum()), "years": int(len(d))}


def check_v2_runs(run_dirs: list[Path], v2_config: dict[str, Any] | None = None) -> None:
    """Refuse any run folder that is not a V2 run selected on the tuning years.

    Without this, a folder of another variant passed to ``--v2-run-dirs`` would
    be reported as V2. The checks match those for V2's extra seeds in
    ``src/tuning.py``: variant V2, exactly the V2 config, its full step count,
    a checkpoint selected on the tuning years, and no training seed twice.
    """
    if v2_config is None:
        v2_config = load_run_config(V2_CONFIG)
    seeds = []
    for run_dir in run_dirs:
        meta = json.loads((run_dir / "run.json").read_text())
        best = json.loads((run_dir / "best_checkpoint.json").read_text())
        if meta.get("variant") != "V2":
            raise ValueError(f"{run_dir}: variant {meta.get('variant')}, expected V2")
        if meta.get("config") != v2_config:
            raise ValueError(f"{run_dir}: config differs from configs/tuning_round_1/v2.yaml")
        if meta.get("total_timesteps") != v2_config["dqn"]["total_timesteps"]:
            raise ValueError(f"{run_dir}: {meta.get('total_timesteps')} steps, "
                             f"expected {v2_config['dqn']['total_timesteps']}")
        if best.get("selected_on") != "tuning":
            raise ValueError(f"{run_dir}: checkpoint was not selected on the tuning years")
        seeds.append(meta["seed"])
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"a training seed appears more than once: {sorted(seeds)}")


def compare(config: dict[str, Any], v2_run_dirs: list[Path],
            extra: list[tuple[str, tuple[int, int, int]]] = ()) -> dict[str, Any]:
    """Settled baseline vs tuned echelon vs V2's selected checkpoints, tuning years only.

    ``extra`` adds more (rule, targets) pairs, e.g. the fine-check optima, each
    compared year by year with the settled baseline and with V2.
    """
    seeds = tuning_seeds(config)
    targets = [config["echelon"][k] for k in TARGET_KEYS]
    if any(t is None for t in targets):
        raise SystemExit("echelon targets are not set in configs/echelon_exploration.yaml; run grid-search first")
    check_v2_runs(v2_run_dirs)   # before any evaluation, so a wrong folder fails at once

    settled_years, settled = per_year_rewards(baseline.tuned_policy(config), seeds, config)
    echelon_years, echelon = per_year_rewards(EchelonOrderUpToPolicy(*targets, config=config), seeds, config)
    out: dict[str, Any] = {"tuning_seeds": [seeds[0], seeds[-1]], "echelon_targets": targets,
                           "settled_targets": [config["baseline"][k] for k in TARGET_KEYS],
                           "settled": settled, "echelon": echelon,
                           "echelon_minus_settled": paired(echelon_years, settled_years)}
    extra_years = {}
    for kind, t in extra:
        name = f"{kind}_{t[0]}_{t[1]}_{t[2]}"
        extra_years[name], out[name] = per_year_rewards(POLICIES[kind](*t, config=config), seeds, config)
        out[f"{name}_minus_settled"] = paired(extra_years[name], settled_years)

    if v2_run_dirs:
        from stable_baselines3 import DQN

        from src.train_dqn import GreedyDQNPolicy

        v2_years, v2 = [], {}
        for run_dir in v2_run_dirs:
            best = json.loads((run_dir / "best_checkpoint.json").read_text())
            seed = json.loads((run_dir / "run.json").read_text())["seed"]
            model = DQN.load(run_dir / "checkpoints" / best["best"]["checkpoint"], device="cpu")
            years, summary = per_year_rewards(GreedyDQNPolicy(model, config), seeds, config)
            if abs(summary["mean_total_reward"] - best["best"]["mean_total_reward"]) > 1e-6:
                raise RuntimeError(f"{run_dir}: re-evaluation does not reproduce the stored tuning score")
            v2_years.append(years)
            v2[str(seed)] = summary
        v2_mean_years = np.mean(v2_years, axis=0)
        out.update({"v2_per_seed": v2, "v2_minus_echelon": paired(v2_mean_years, echelon_years),
                    "v2_minus_settled": paired(v2_mean_years, settled_years),
                    "v2_minus_echelon_per_seed": {s: paired(y, echelon_years) for s, y in zip(v2, v2_years)}})
        for name, years in extra_years.items():
            out[f"v2_minus_{name}"] = paired(v2_mean_years, years)
            out[f"v2_minus_{name}_per_seed"] = {s: paired(y, years) for s, y in zip(v2, v2_years)}
    return out


# ---------------------------------------------------------------- CLI
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    gs = sub.add_parser("grid-search", help="tune the echelon targets on the tuning years")
    gs.add_argument("--workers", type=int, default=4)
    gs.add_argument("--nice", type=int, default=10)
    fc = sub.add_parser("fine-check", help="supplementary: step-1 search around both rules' optima")
    fc.add_argument("--workers", type=int, default=4)
    fc.add_argument("--nice", type=int, default=10)
    cp = sub.add_parser("compare", help="settled vs echelon vs V2 on the tuning years")
    cp.add_argument("--v2-run-dirs", type=Path, nargs="*", default=[])
    cp.add_argument("--extra", nargs="*", default=[], metavar="RULE:D,A,B",
                    help="more targets to compare, e.g. settled:59,26,33 echelon:117,26,33")
    args = parser.parse_args()

    config = load_echelon_config()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.command == "grid-search":
        seeds = tuning_seeds(config)
        print(f"Echelon grid search on tuning seeds {seeds[0]}..{seeds[-1]}, {args.workers} workers", flush=True)
        result = grid_search(config, seeds, args.workers, args.nice)
        save_rows(result["rows"], RESULTS_DIR / f"{stamp}_grid.csv")
        summary = {k: v for k, v in result.items() if k != "rows"}
        summary.update({"tuning_seeds": [seeds[0], seeds[-1]], "n_candidates": len(result["rows"])})
        path = RESULTS_DIR / f"{stamp}_best.json"
    elif args.command == "fine-check":
        result = fine_check(config, tuning_seeds(config), args.workers, args.nice)
        for kind, r in result.items():
            save_rows(r.pop("rows"), RESULTS_DIR / f"{stamp}_fine_{kind}.csv")
        summary = result
        path = RESULTS_DIR / f"{stamp}_fine_check.json"
    else:
        extra = [(r.split(":")[0], tuple(int(x) for x in r.split(":")[1].split(","))) for r in args.extra]
        summary = compare(config, args.v2_run_dirs, extra)
        path = RESULTS_DIR / f"{stamp}_compare.json"
    path.write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
