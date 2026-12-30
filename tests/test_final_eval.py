"""Tests for src/final_eval.py. Evaluation is always stubbed here: the test suite
never runs a policy on the test or holdout years."""
import json

import numpy as np
import pytest

from src import final_eval as fe
from src.echelon_baseline import EchelonOrderUpToPolicy
from src.env import load_config
from src.evaluate import seed_range, summarize


def _fake_evaluate(calls, shift=0.0):
    """Stand-in for evaluate(): returns the saved baseline rows relabelled with the requested seeds."""
    template, _ = fe.saved_test_year_rows()

    def run(policy, seeds, config):
        calls.append((policy, list(seeds)))
        rows = [dict(template[i % len(template)], seed=s, total_reward=template[i % len(template)]["total_reward"] + shift)
                for i, s in enumerate(seeds)]
        return {"episodes": rows, "summary": summarize(rows)}
    return run


def test_holdout_range_is_fresh():
    config = load_config()
    seeds = fe.holdout_seeds(config)
    assert seeds == list(range(950000, 950050))
    for used in fe.used_seed_sets(config).values():
        assert not used & set(seeds)


def test_holdout_overlap_is_refused():
    config = load_config()
    config["seeds"]["holdout"] = {"start": 900040, "count": 50}
    with pytest.raises(RuntimeError, match="test"):
        fe.holdout_seeds(config)


def test_saved_test_year_results_give_the_published_numbers():
    settled, v2 = fe.saved_test_year_rows()
    assert round(summarize(settled)["mean_total_reward"]) == 96614
    assert round(np.mean([summarize(rows)["mean_total_reward"] for rows in v2])) == 97108
    p = fe.paired(np.mean([fe.rewards(r) for r in v2], axis=0), fe.rewards(settled))
    assert round(p["mean_difference"]) == 494 and p["years_better"] == 47


def test_paired():
    p = fe.paired(np.array([3.0, 1.0, 2.0]), np.array([1.0, 2.0, 0.0]))
    assert p["mean_difference"] == pytest.approx(1.0)
    assert p["years_better"] == 2 and p["n_years"] == 3
    assert p["std_error"] == pytest.approx(p["std_difference"] / np.sqrt(3))


def test_three_way_refuses_misaligned_years():
    settled, v2 = fe.saved_test_year_rows()
    shifted = [dict(r, seed=r["seed"] + 1) for r in settled]
    with pytest.raises(ValueError):
        fe.three_way(settled, shifted, v2, list(range(5)))


def test_echelon_test_evaluates_only_the_echelon_policy_on_the_test_years(tmp_path):
    calls = []
    record = fe.run_echelon_test(archive=tmp_path, evaluate_fn=_fake_evaluate(calls, shift=-100.0))
    assert len(calls) == 1
    policy, seeds = calls[0]
    assert type(policy) is EchelonOrderUpToPolicy
    assert (policy.depot_target, policy.store_a_target, policy.store_b_target) == (120, 28, 36)
    assert seeds == seed_range(load_config(), "test")
    out = tmp_path / "echelon_test"
    assert (out / "echelon_test_years.csv").exists() and (out / "comparison_test_years.md").exists()
    comp = json.loads((out / "echelon_test.json").read_text())["comparison"]
    assert comp["paired"]["echelon_minus_settled"]["mean_difference"] == pytest.approx(-100.0)
    assert round(comp["paired"]["v2_minus_settled"]["mean_difference"]) == 494
    assert record["echelon_targets"] == [120, 28, 36]


def test_echelon_test_refuses_a_second_run(tmp_path):
    (tmp_path / "echelon_test").mkdir()
    calls = []
    with pytest.raises(SystemExit):
        fe.run_echelon_test(archive=tmp_path, evaluate_fn=_fake_evaluate(calls))
    assert calls == []


def _fake_checkpoints(tmp_path):
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    checkpoints = {}
    for seed in range(200000, 200005):
        path = ckpt_dir / f"dqn_v2_seed{seed}_100_steps.zip"
        path.write_bytes(f"fake {seed}".encode())
        checkpoints[seed] = (path.name, fe.sha256(path))
    return ckpt_dir, checkpoints


def test_holdout_runs_every_policy_on_the_holdout_years_only(tmp_path):
    ckpt_dir, checkpoints = _fake_checkpoints(tmp_path)
    calls = []
    fe.run_holdout(ckpt_dir, archive=tmp_path / "archive", evaluate_fn=_fake_evaluate(calls),
                   checkpoints=checkpoints, load_policy=lambda path, config: f"policy {path.name}")
    assert len(calls) == 7  # settled, echelon, 5 V2 checkpoints
    for _, seeds in calls:
        assert seeds == list(range(950000, 950050))
    out = tmp_path / "archive" / "holdout"
    assert len(list(out.glob("*_holdout_years.csv"))) == 7
    record = json.loads((out / "holdout.json").read_text())
    assert record["holdout_seeds"] == [950000, 950049] and record["plan"] == "notes/q29-plan.md"


def test_holdout_refuses_a_wrong_checkpoint_before_evaluating(tmp_path):
    ckpt_dir, checkpoints = _fake_checkpoints(tmp_path)
    (ckpt_dir / checkpoints[200002][0]).write_bytes(b"tampered")
    calls = []
    with pytest.raises(SystemExit, match="SHA-256"):
        fe.run_holdout(ckpt_dir, archive=tmp_path / "archive", evaluate_fn=_fake_evaluate(calls),
                       checkpoints=checkpoints, load_policy=lambda path, config: None)
    assert calls == []


def test_holdout_refuses_a_second_run(tmp_path):
    ckpt_dir, checkpoints = _fake_checkpoints(tmp_path)
    (tmp_path / "archive" / "holdout").mkdir(parents=True)
    calls = []
    with pytest.raises(SystemExit, match="already"):
        fe.run_holdout(ckpt_dir, archive=tmp_path / "archive", evaluate_fn=_fake_evaluate(calls),
                       checkpoints=checkpoints, load_policy=lambda path, config: None)
    assert calls == []


def test_release_hashes_match_the_plan():
    plan = (fe.ROOT / "notes" / "q29-plan.md").read_text()
    for name, digest in fe.V2_CHECKPOINTS.values():
        assert name in plan and digest in plan


def test_score_tuning_uses_the_tuning_years_and_archived_scores(tmp_path):
    calls = []
    path = tmp_path / "dqn_v2_seed200001_1000000_steps.zip"
    path.write_bytes(b"x")

    def fake(policy, seeds, config):
        calls.append(list(seeds))
        return {"summary": {"mean_total_reward": 97061.05}}
    result = fe.score_tuning([path], evaluate_fn=fake, load_policy=lambda p, c: None)
    assert calls == [seed_range(load_config(), "tuning")]
    assert result[0]["archived"] == pytest.approx(97061.05) and result[0]["matches"]
