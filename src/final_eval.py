"""One-time final evaluations (D28, D29) and a tuning-year re-scoring check.

Nothing in this module selects or tunes anything.

``echelon-test``
    The tuned echelon baseline (D28): targets from configs/echelon_exploration.yaml,
    chosen by the D12 grid search on the tuning years. It is evaluated on the 50
    test years exactly once. Only the echelon policy is run. The settled baseline and
    V2's checkpoints already used the test years once, so their per-year results are
    read from notes/data/test-years/ and never re-evaluated.
``holdout``
    The settled baseline, the echelon baseline and V2's 5 selected checkpoints
    (the results-v1 release files, checked by SHA-256) on the fresh holdout years
    (D29, ``seeds.holdout``), exactly once. Plan: notes/q29-plan.md.
``score-tuning``
    Scores checkpoint files greedily on the tuning years and compares the scores
    with the archived ones. It is a reproducibility check and uses the tuning years only.

Each one-time command writes its results straight into ``archive/<name>/`` and refuses
to run if that folder already exists. The guard is the committed folder, so it
survives scratch purges and holds in every fresh clone.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from src.baseline import save_rows, tuned_policy
from src.echelon_baseline import TARGET_KEYS, EchelonOrderUpToPolicy, load_echelon_config
from src.env import load_config
from src.evaluate import evaluate, seed_range, summarize
from src.train_dqn import load_run_config

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "archive"
TEST_YEARS_DIR = ROOT / "notes" / "data" / "test-years"
V2_CONFIG = ROOT / "configs" / "tuning_round_1" / "v2.yaml"

# results-v1 release assets: training seed -> (file name, SHA-256). Fixed in notes/q29-plan.md.
V2_CHECKPOINTS: dict[int, tuple[str, str]] = {
    200000: ("dqn_v2_seed200000_600000_steps.zip", "6bf6241a03faf6741f957d287a1cc2cb854b8f36c7048859eb97beac7559818d"),
    200001: ("dqn_v2_seed200001_1000000_steps.zip", "94a1df4401b6192a7a18d4682889521569fff3ea55cd173fae529613fc89bb65"),
    200002: ("dqn_v2_seed200002_900000_steps.zip", "45712efe4fefda954767dbc5bc00858018db3601cf82b9f1bf279dcfb506c0f2"),
    200003: ("dqn_v2_seed200003_1400000_steps.zip", "8cec422ac87ef5716a756e85bc8c16d9c8f0ee9ecf02aaed4ccf715a385e21e4"),
    200004: ("dqn_v2_seed200004_700000_steps.zip", "e5e1006451fdf38c3f0678a95f04f13cb373a9a88f914bf9c2de73a98354e98c"),
}
# Config keys that define the environment; every policy must be evaluated with identical values.
ENV_KEYS = ("episode_length", "gamma", "demand_mean", "lead_time", "initial_stock_mean", "price",
            "holding_cost", "actions", "seeds")

Rows = list[dict[str, Any]]
Evaluate = Callable[..., dict[str, Any]]


# ---------------------------------------------------------------- seeds
def used_seed_sets(config: dict[str, Any]) -> dict[str, set[int]]:
    """Every seed the project used before the holdout run, by purpose."""
    sanity = set(seed_range(config, "sanity"))
    offset = int(config["seeds"]["random_policy_offset"])
    return {
        "sanity": sanity,
        "tuning": set(seed_range(config, "tuning")),
        "test": set(seed_range(config, "test")),
        "training": {int(s) for s in config["dqn"]["training_seeds"]},
        "random_policy": {offset + s for s in sanity} | {offset},
    }


def holdout_seeds(config: dict[str, Any]) -> list[int]:
    """The holdout years, checked to overlap no other seed the project used."""
    seeds = seed_range(config, "holdout")
    for name, used in used_seed_sets(config).items():
        if used & set(seeds):
            raise RuntimeError(f"holdout seeds overlap the {name} seeds")
    return seeds


# ---------------------------------------------------------------- data helpers
def read_rows(path: Path) -> Rows:
    """Per-year CSV written by ``save_rows``, with numbers parsed."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        out.append({k: (int(v) if k in ("seed", "days_counted") else float(v)) for k, v in r.items()})
    return out


def saved_test_year_rows() -> tuple[Rows, list[Rows]]:
    """Saved per-year test results: settled baseline and V2's 5 seeds (seed order 200000..200004)."""
    settled = read_rows(TEST_YEARS_DIR / "baseline_test_years.csv")
    v2 = [read_rows(TEST_YEARS_DIR / f"dqn_v2_seed_index_{i}_test_years.csv") for i in range(5)]
    return settled, v2


def rewards(rows: Rows) -> np.ndarray:
    return np.array([r["total_reward"] for r in rows], dtype=float)


def paired(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Same-year comparison of a against b."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    std = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    return {"mean_difference": float(d.mean()), "std_difference": std,
            "std_error": std / float(np.sqrt(len(d))), "years_better": int((d > 0).sum()), "n_years": len(d)}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---------------------------------------------------------------- the comparison
METRICS = [  # key, label, format, scale
    ("mean_total_reward", "365-day reward", "{:,.0f}", 1),
    ("fill_rate_a", "Fill rate Store A", "{:.1f}%", 100),
    ("fill_rate_b", "Fill rate Store B", "{:.1f}%", 100),
    ("fill_rate", "Fill rate overall", "{:.1f}%", 100),
    ("avg_stock_depot", "Average stock depot", "{:.2f}", 1),
    ("avg_stock_a", "Average stock Store A", "{:.2f}", 1),
    ("avg_stock_b", "Average stock Store B", "{:.2f}", 1),
    ("mean_lost_a", "Lost sales per year, Store A", "{:,.1f}", 1),
    ("mean_lost_b", "Lost sales per year, Store B", "{:,.1f}", 1),
]
# Per-year column whose spread over years goes with each summary metric.
YEAR_COLUMN = {"mean_total_reward": "total_reward", "fill_rate_a": "fill_rate_a", "fill_rate_b": "fill_rate_b",
               "fill_rate": "fill_rate", "avg_stock_depot": "avg_stock_depot", "avg_stock_a": "avg_stock_a",
               "avg_stock_b": "avg_stock_b", "mean_lost_a": "lost_a", "mean_lost_b": "lost_b"}


def three_way(settled: Rows, echelon: Rows, v2: Sequence[Rows], v2_seeds: Sequence[int]) -> dict[str, Any]:
    """Settled vs echelon vs V2 on the same years: summaries, spreads and paired differences.

    Baselines: summary value (fill rates pooled, D30) and std over years.
    V2: mean and std over seeds of each seed's summary value, and the std over
    years of the seed-averaged per-year values.
    """
    seeds = [r["seed"] for r in settled]
    for rows in [echelon, *v2]:
        if [r["seed"] for r in rows] != seeds:
            raise ValueError("the policies were not evaluated on the same years in the same order")
    out: dict[str, Any] = {"years": [seeds[0], seeds[-1]], "n_years": len(seeds), "metrics": {}}
    v2_summaries = [summarize(rows) for rows in v2]
    for name, rows in (("settled", settled), ("echelon", echelon)):
        s = summarize(rows)
        out["metrics"][name] = {key: {"value": float(s[key]),
                                      "std_over_years": float(np.std([r[YEAR_COLUMN[key]] for r in rows], ddof=1))}
                                for key, *_ in METRICS}
    out["metrics"]["v2"] = {}
    for key, *_ in METRICS:
        per_seed = np.array([s[key] for s in v2_summaries], dtype=float)
        per_year = np.mean([[r[YEAR_COLUMN[key]] for r in rows] for rows in v2], axis=0)
        out["metrics"]["v2"][key] = {"value": float(per_seed.mean()), "std_over_seeds": float(per_seed.std(ddof=1)),
                                     "std_over_years": float(per_year.std(ddof=1)),
                                     "per_seed": dict(zip(map(str, v2_seeds), per_seed.tolist()))}
    r_settled, r_echelon = rewards(settled), rewards(echelon)
    r_v2 = np.mean([rewards(rows) for rows in v2], axis=0)
    out["paired"] = {"v2_minus_settled": paired(r_v2, r_settled), "v2_minus_echelon": paired(r_v2, r_echelon),
                     "echelon_minus_settled": paired(r_echelon, r_settled)}
    out["per_seed"] = {str(seed): {"vs_settled": paired(rewards(rows), r_settled),
                                   "vs_echelon": paired(rewards(rows), r_echelon)}
                       for seed, rows in zip(v2_seeds, v2)}
    return out


def markdown(result: dict[str, Any], title: str, targets: dict[str, list[int]]) -> str:
    m = result["metrics"]
    st, ec = targets["settled"], targets["echelon"]
    lines = [f"### {title}", "",
             f"| Metric | Settled baseline ({st[0]} / {st[1]} / {st[2]}) | Echelon baseline ({ec[0]} / {ec[1]} / {ec[2]}) "
             f"| V2 DQN, 5 seeds |", "|---|---|---|---|"]
    for key, label, fmt, scale in METRICS:
        cells = []
        for name in ("settled", "echelon"):
            cells.append(f"{fmt.format(m[name][key]['value'] * scale)} (± {fmt.format(m[name][key]['std_over_years'] * scale)})")
        cells.append(f"{fmt.format(m['v2'][key]['value'] * scale)} ± {fmt.format(m['v2'][key]['std_over_seeds'] * scale)}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["",
              "Baselines: value (± std over years). V2: mean ± std over the 5 seeds of each seed's value. "
              "Fill rates are pooled over years (D30); lost sales are per year.", "",
              "| Paired, same year | Mean difference per year | Std over years | Std error | Years better |",
              "|---|---|---|---|---|"]
    names = {"v2_minus_settled": "V2 − settled", "v2_minus_echelon": "V2 − echelon",
             "echelon_minus_settled": "Echelon − settled"}
    for key, label in names.items():
        p = result["paired"][key]
        lines.append(f"| {label} | {p['mean_difference']:+,.1f} | {p['std_difference']:,.1f} | {p['std_error']:,.1f} "
                     f"| {p['years_better']} of {p['n_years']} |")
    lines += ["", "| V2 seed | 365-day reward | vs settled: mean diff, years better | vs echelon: mean diff, years better |",
              "|---|---|---|---|"]
    for seed, p in result["per_seed"].items():
        reward = m["v2"]["mean_total_reward"]["per_seed"][seed]
        lines.append(f"| {seed} | {reward:,.1f} | {p['vs_settled']['mean_difference']:+,.1f}, "
                     f"{p['vs_settled']['years_better']} of {p['vs_settled']['n_years']} "
                     f"| {p['vs_echelon']['mean_difference']:+,.1f}, {p['vs_echelon']['years_better']} of "
                     f"{p['vs_echelon']['n_years']} |")
    return "\n".join(lines) + "\n"


def targets_of(config: dict[str, Any], echelon_config: dict[str, Any]) -> dict[str, list[int]]:
    return {"settled": [int(config["baseline"][k]) for k in TARGET_KEYS],
            "echelon": [int(echelon_config["echelon"][k]) for k in TARGET_KEYS]}


def check_same_environment(*configs: dict[str, Any]) -> None:
    for key in ENV_KEYS:
        if any(c[key] != configs[0][key] for c in configs[1:]):
            raise RuntimeError(f"policies would be evaluated with different '{key}' settings")


# ---------------------------------------------------------------- commands
def run_echelon_test(archive: Path = ARCHIVE, evaluate_fn: Evaluate = evaluate) -> dict[str, Any]:
    """D28: the echelon baseline on the test years, once. Only the echelon policy is evaluated."""
    out_dir = archive / "echelon_test"
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists: the echelon baseline was already evaluated on the test years")
    config, echelon_config = load_config(), load_echelon_config()
    check_same_environment(config, echelon_config)
    seeds = seed_range(echelon_config, "test")
    settled, v2 = saved_test_year_rows()
    if [r["seed"] for r in settled] != seeds:
        raise RuntimeError("saved test-year results are not on the configured test years")
    targets = targets_of(config, echelon_config)
    result = evaluate_fn(EchelonOrderUpToPolicy(*targets["echelon"], config=echelon_config), seeds, echelon_config)
    echelon = result["episodes"]
    comparison = three_way(settled, echelon, v2, sorted(V2_CHECKPOINTS))
    out_dir.mkdir(parents=True)
    save_rows(echelon, out_dir / "echelon_test_years.csv")
    record = {"evaluated_at": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
              "what": "echelon baseline evaluated once on the test years (D28); settled and V2 from saved results",
              "echelon_targets": targets["echelon"], "settled_targets": targets["settled"],
              "targets_selected_on": "tuning years (D12 grid search, job 2124228)",
              "test_seeds": [seeds[0], seeds[-1]], "echelon_summary": result["summary"],
              "saved_results_used": "notes/data/test-years/ (baseline and V2 seed_index_0..4)",
              "comparison": comparison}
    (out_dir / "echelon_test.json").write_text(json.dumps(record, indent=2, default=float))
    (out_dir / "comparison_test_years.md").write_text(
        markdown(comparison, "Test years (900000–900049): settled vs echelon vs V2", targets))
    return record


def verify_checkpoints(checkpoint_dir: Path, checkpoints: dict[int, tuple[str, str]]) -> dict[int, Path]:
    paths = {}
    for seed, (name, digest) in checkpoints.items():
        path = checkpoint_dir / name
        if not path.is_file():
            raise SystemExit(f"missing checkpoint {path}")
        if sha256(path) != digest:
            raise SystemExit(f"{path}: SHA-256 differs from the results-v1 release")
        paths[seed] = path
    return paths


def load_v2_policy(path: Path, config: dict[str, Any]):
    import torch
    from stable_baselines3 import DQN

    from src.train_dqn import GreedyDQNPolicy

    torch.set_num_threads(1)
    return GreedyDQNPolicy(DQN.load(path, device="cpu"), config)


def run_holdout(checkpoint_dir: Path, archive: Path = ARCHIVE, evaluate_fn: Evaluate = evaluate,
                checkpoints: dict[int, tuple[str, str]] = V2_CHECKPOINTS,
                load_policy: Callable[[Path, dict[str, Any]], Any] = load_v2_policy) -> dict[str, Any]:
    """D29: all three policies on the fresh holdout years, once (notes/q29-plan.md)."""
    out_dir = archive / "holdout"
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists: the holdout years were already used")
    paths = verify_checkpoints(checkpoint_dir, checkpoints)
    config, echelon_config, v2_config = load_config(), load_echelon_config(), load_run_config(V2_CONFIG)
    check_same_environment(config, echelon_config, v2_config)
    seeds = holdout_seeds(config)
    targets = targets_of(config, echelon_config)
    # Evaluate everything first; nothing about the results is printed before all runs are done.
    settled = evaluate_fn(tuned_policy(config), seeds, config)
    echelon = evaluate_fn(EchelonOrderUpToPolicy(*targets["echelon"], config=echelon_config), seeds, echelon_config)
    v2 = {seed: evaluate_fn(load_policy(paths[seed], v2_config), seeds, v2_config) for seed in sorted(paths)}
    comparison = three_way(settled["episodes"], echelon["episodes"], [v2[s]["episodes"] for s in sorted(v2)], sorted(v2))
    out_dir.mkdir(parents=True)
    save_rows(settled["episodes"], out_dir / "settled_holdout_years.csv")
    save_rows(echelon["episodes"], out_dir / "echelon_holdout_years.csv")
    for seed in sorted(v2):
        save_rows(v2[seed]["episodes"], out_dir / f"dqn_v2_seed{seed}_holdout_years.csv")
    record = {"evaluated_at": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
              "plan": "notes/q29-plan.md", "holdout_seeds": [seeds[0], seeds[-1]],
              "settled_targets": targets["settled"], "echelon_targets": targets["echelon"],
              "checkpoints": {str(s): {"file": checkpoints[s][0], "sha256": checkpoints[s][1]} for s in sorted(paths)},
              "summaries": {"settled": settled["summary"], "echelon": echelon["summary"],
                            "v2": {str(s): v2[s]["summary"] for s in sorted(v2)}},
              "comparison": comparison}
    (out_dir / "holdout.json").write_text(json.dumps(record, indent=2, default=float))
    (out_dir / "holdout.md").write_text(
        markdown(comparison, "Holdout years (950000–950049): settled vs echelon vs V2", targets))
    return record


ARCHIVED_TUNING = {  # where the selected checkpoints' stored tuning-year scores are archived
    200000: ("tuning1/20261123-113951/runs/v2/seed_index_0/best_checkpoint.json", None),
    200001: ("tuning1/20261123-113951/runs/v2/seed_index_1/best_checkpoint.json", None),
    200002: ("tuning1/20261123-113951/runs/v2/seed_index_2/best_checkpoint.json", None),
    200003: ("tuning1/20261115-125536_test_extra_seeds/test_all_seeds.json", 200003),
    200004: ("tuning1/20261115-125536_test_extra_seeds/test_all_seeds.json", 200004),
}


def archived_tuning_reward(seed: int, archive: Path = ARCHIVE) -> float:
    rel, key = ARCHIVED_TUNING[seed]
    data = json.loads((archive / rel).read_text())
    if key is None:
        return float(data["best"]["mean_total_reward"])
    return float(next(c["tuning_reward"] for c in data["new_checkpoints"] if c["seed"] == key))


def score_tuning(paths: Sequence[Path], evaluate_fn: Evaluate = evaluate,
                 load_policy: Callable[[Path, dict[str, Any]], Any] = load_v2_policy) -> list[dict[str, Any]]:
    """Greedy tuning-year score of each release checkpoint, next to its archived score."""
    config = load_run_config(V2_CONFIG)
    seeds = seed_range(config, "tuning")
    out = []
    for path in paths:
        match = re.fullmatch(r"dqn_v2_seed(\d+)_\d+_steps\.zip", Path(path).name)
        if not match:
            raise SystemExit(f"{path}: not a results-v1 checkpoint file name")
        seed = int(match.group(1))
        score = float(evaluate_fn(load_policy(Path(path), config), seeds, config)["summary"]["mean_total_reward"])
        stored = archived_tuning_reward(seed)
        out.append({"seed": seed, "file": Path(path).name, "tuning_reward": score, "archived": stored,
                    "matches": abs(score - stored) < 1e-6})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("echelon-test", help="D28: echelon baseline on the test years, once")
    ho = sub.add_parser("holdout", help="D29: all policies on the holdout years, once")
    ho.add_argument("--checkpoint-dir", type=Path, required=True, help="folder with the results-v1 checkpoint files")
    sc = sub.add_parser("score-tuning", help="re-score release checkpoints on the tuning years")
    sc.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()
    if args.cmd == "echelon-test":
        record = run_echelon_test()
        print((ARCHIVE / "echelon_test" / "comparison_test_years.md").read_text())
        print(f"saved to {ARCHIVE / 'echelon_test'} (commit {record['git_commit'][:7]})")
    elif args.cmd == "holdout":
        record = run_holdout(args.checkpoint_dir)
        print((ARCHIVE / "holdout" / "holdout.md").read_text())
        print(f"saved to {ARCHIVE / 'holdout'} (commit {record['git_commit'][:7]})")
    else:
        results = score_tuning(args.checkpoints)
        for r in results:
            print(f"{r['file']}: tuning {r['tuning_reward']:,.2f}, archived {r['archived']:,.2f}, "
                  f"{'match' if r['matches'] else 'DIFFERS'}")
        if not all(r["matches"] for r in results):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
