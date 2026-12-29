"""Tests for the exploratory echelon order-up-to policy (issue #9, Q28)."""

import copy
import json

import numpy as np
import pytest

from src import echelon_baseline as eb
from src.baseline import OrderUpToPolicy
from src.env import RestockEnv


@pytest.fixture(scope="module")
def config():
    return eb.load_echelon_config()


def _obs(depot, a, b, pipe_depot, pipe_b1, pipe_b2):
    # Layout with the settled lead times: depot, A, B, depot arriving next day, B in 1 day, B in 2 days.
    return np.array([depot, a, b, pipe_depot, pipe_b1, pipe_b2], dtype=np.float32)


def test_exploration_config_keeps_settled_setup(config):
    from src.env import load_config

    settled = load_config()
    for key in settled:
        if key != "grid_search":
            assert config[key] == settled[key], key
    assert config["grid_search"] == settled["grid_search"]  # starts from the D12 ranges


def test_echelon_position_counts_whole_downstream_system():
    s = {"depot": 50, "store_a": 5, "store_b": 7, "pipe_depot": [20], "pipe_a": [], "pipe_b": [4, 8]}
    # Today's shipments (20 to A, 12 to B) move from depot to pipeline: position unchanged.
    assert eb.EchelonOrderUpToPolicy.echelon_position(s, 20, 12) == 50 + 20 + 5 + 7 + 4 + 8
    assert eb.EchelonOrderUpToPolicy.echelon_position(s, 0, 0) == 94


def test_hand_traced_decision_differs_from_settled_only_at_depot(config):
    obs = _obs(50, 5, 7, 20, 4, 8)
    echelon = eb.EchelonOrderUpToPolicy(100, 24, 32, config)
    settled = OrderUpToPolicy(100, 24, 32, config)
    # Stores: A needs 19 -> 20, B needs 32 - (7 + 12) = 13 -> 12 (D10). Depot has enough, ships both.
    # Echelon: position 50 + 20 + 5 + 7 + 12 = 94, need 6 -> 10.
    assert echelon.decide(obs) == (10, 20, 12)
    # Settled: depot after shipping 18 + pipeline 20 = 38, need 62 -> capped at 40.
    assert settled.decide(obs) == (40, 20, 12)


def test_store_rule_identical_to_settled(config):
    rng = np.random.default_rng(0)
    for _ in range(500):
        obs = _obs(*rng.integers(0, 80, size=6))
        e = eb.EchelonOrderUpToPolicy(120, 28, 36, config).decide(obs)
        s = OrderUpToPolicy(120, 28, 36, config).decide(obs)
        assert e[1:] == s[1:]


def test_equals_settled_when_nothing_is_downstream(config):
    # Store targets 0: no shipments; empty stores and pipelines: both depot rules see the same position.
    for depot in range(0, 120, 7):
        for pipe in range(0, 50, 10):
            obs = _obs(depot, 0, 0, pipe, 0, 0)
            assert (eb.EchelonOrderUpToPolicy(90, 0, 0, config).decide(obs)
                    == OrderUpToPolicy(90, 0, 0, config).decide(obs))


def test_runs_a_full_year_with_valid_actions(config):
    env = RestockEnv(config)
    policy = eb.EchelonOrderUpToPolicy(120, 24, 32, config)
    obs, _ = env.reset(seed=100000)
    steps, truncated = 0, False
    while not truncated:
        action = policy(obs)
        assert 0 <= action < env.n_actions
        obs, _, terminated, truncated, _ = env.step(action)
        assert not terminated
        steps += 1
    assert steps == 365


def test_widen_extends_edge_ranges_and_stops_at_zero():
    grids = {"depot_target": [30, 40, 50], "store_a_target": [4, 8, 12], "store_b_target": [20, 24]}
    edges = {"depot_target": "upper edge", "store_a_target": "lower edge", "store_b_target": None}
    out = eb.widen(grids, edges, 3)
    assert out["depot_target"] == [30, 40, 50, 60, 70, 80]
    assert out["store_a_target"] == [0, 4, 8, 12]
    assert out["store_b_target"] == [20, 24]


def _fake_run(peak):
    def run(candidates, config, seeds, workers, niceness):
        return [{"depot_target": d, "store_a_target": a, "store_b_target": b,
                 "mean_total_reward": -((d - peak[0]) ** 2 + (a - peak[1]) ** 2 + (b - peak[2]) ** 2)}
                for d, a, b in candidates]
    return run


def test_grid_search_widens_until_best_is_inside(config):
    cfg = copy.deepcopy(config)
    cfg["grid_search"] = {"depot_target": {"start": 30, "stop": 60, "step": 10},
                          "store_a_target": {"start": 20, "stop": 28, "step": 4},
                          "store_b_target": {"start": 20, "stop": 28, "step": 4}}
    cfg["widen_steps"] = 2
    result = eb.grid_search(cfg, [0], workers=1, run=_fake_run((110, 24, 32)))
    assert [result["best"][k] for k in eb.TARGET_KEYS] == [110, 24, 32]
    assert result["final_ranges"]["depot_target"][1] > 110          # widened past the peak
    assert all(v is None for v in result["history"][-1]["edges"].values())
    keys = [(r["depot_target"], r["store_a_target"], r["store_b_target"]) for r in result["rows"]]
    assert len(keys) == len(set(keys))                                # no candidate evaluated twice


def test_only_tuning_years_are_used(config, monkeypatch):
    seeds = eb.tuning_seeds(config)
    assert seeds == list(range(100000, 100020))
    bad = copy.deepcopy(config)
    bad["seeds"]["tuning"]["start"] = bad["seeds"]["test"]["start"]
    with pytest.raises(RuntimeError, match="overlap"):
        eb.tuning_seeds(bad)
    # No code path asks for the test range.
    asked = []
    real = eb.seed_range
    monkeypatch.setattr(eb, "seed_range", lambda c, name: asked.append(name) or real(c, name))
    eb.tuning_seeds(config)
    assert asked == ["tuning"]


def test_compare_needs_tuned_targets(config):
    unset = copy.deepcopy(config)
    unset["echelon"] = {k: None for k in eb.TARGET_KEYS}
    with pytest.raises(SystemExit, match="grid-search first"):
        eb.compare(unset, [])


def test_tuned_echelon_targets_recorded(config):
    assert [config["echelon"][k] for k in eb.TARGET_KEYS] == [120, 28, 36]


def test_fine_check_searches_both_rules_around_their_optima(config):
    seen = {}

    def run(candidates, cfg, seeds, workers, niceness):
        seen.setdefault(cfg["policy_kind"], []).extend(candidates)
        center = {"settled": (61, 25, 31), "echelon": (117, 29, 36)}[cfg["policy_kind"]]
        return _fake_run(center)(candidates, cfg, seeds, workers, niceness)

    out = eb.fine_check(config, [0], workers=1, run=run)
    assert out["settled"]["center"] == [60, 24, 32]
    assert [out["settled"]["best"][k] for k in eb.TARGET_KEYS] == [61, 25, 31]
    assert [out["echelon"]["best"][k] for k in eb.TARGET_KEYS] == [117, 29, 36]
    depots = sorted({c[0] for c in seen["settled"]})
    assert depots == list(range(50, 71))   # step 1, radius 10


def test_compare_extra_targets_paired_with_settled(config):
    out = eb.compare(config, [], extra=[("settled", (60, 24, 32))])
    same = out["settled_60_24_32_minus_settled"]
    assert same["mean_difference"] == 0 and same["years_better"] == 0 and same["years"] == 20


# ---------------------------------------------------------------- --v2-run-dirs check (review on PR #13)
def _v2_run(path, seed, **changes):
    """A fake run folder; ``changes`` overrides run.json fields or sets selected_on."""
    v2 = eb.load_run_config(eb.V2_CONFIG)
    meta = {"variant": "V2", "seed": seed, "config": v2, "total_timesteps": v2["dqn"]["total_timesteps"]}
    selected_on = changes.pop("selected_on", "tuning")
    meta.update(changes)
    path.mkdir(parents=True)
    (path / "run.json").write_text(json.dumps(meta))
    (path / "best_checkpoint.json").write_text(json.dumps({"selected_on": selected_on, "best": {}}))
    return path


def test_v2_run_check_accepts_v2_runs(tmp_path):
    runs = [_v2_run(tmp_path / f"seed_index_{i}", 200000 + i) for i in range(5)]
    eb.check_v2_runs(runs)


def _other_variant_config():
    return eb.load_run_config(eb.V2_CONFIG.with_name("v1.yaml"))


@pytest.mark.parametrize("changes, message", [
    ({"variant": "V1"}, "variant V1, expected V2"),
    ({"variant": None}, "expected V2"),
    ({"config": "other"}, "config differs"),
    ({"total_timesteps": 50_000}, "50000 steps"),
    ({"selected_on": "test"}, "not selected on the tuning years"),
])
def test_v2_run_check_refuses_other_runs(tmp_path, changes, message):
    if changes.get("config") == "other":
        changes = {"config": _other_variant_config()}
    good = _v2_run(tmp_path / "good", 200000)
    bad = _v2_run(tmp_path / "bad", 200001, **changes)
    with pytest.raises(ValueError, match=message):
        eb.check_v2_runs([good, bad])


def test_v2_run_check_refuses_a_seed_twice(tmp_path):
    runs = [_v2_run(tmp_path / "a", 200000), _v2_run(tmp_path / "b", 200000)]
    with pytest.raises(ValueError, match="more than once"):
        eb.check_v2_runs(runs)


def test_compare_checks_v2_runs_before_evaluating(config, tmp_path, monkeypatch):
    monkeypatch.setattr(eb, "per_year_rewards", lambda *a, **k: pytest.fail("evaluated before the check"))
    bad = _v2_run(tmp_path / "v1_run", 200000, variant="V1")
    with pytest.raises(ValueError, match="expected V2"):
        eb.compare(config, [bad])
