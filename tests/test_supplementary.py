"""src/supplementary.py. Seed ranges are always patched to the sanity seeds here, so the
test suite never uses the behaviour, robustness, test or holdout years."""
import json

import pytest

from src import final_eval as fe
from src import supplementary as sp
from src.baseline import OrderUpToPolicy
from src.env import load_config
from src.evaluate import seed_range


def test_new_ranges_are_fresh_and_disjoint():
    config = load_config()
    behaviour, robustness = sp.fresh_seeds(config, "behaviour"), sp.fresh_seeds(config, "robustness")
    assert behaviour == list(range(960000, 960020)) and robustness == list(range(970000, 970050))
    for name in ("sanity", "tuning", "test", "holdout"):
        used = set(seed_range(config, name))
        assert not used & set(behaviour) and not used & set(robustness)


def test_overlap_is_refused():
    config = load_config()
    config["seeds"]["robustness"] = {"start": 950010, "count": 5}
    with pytest.raises(RuntimeError, match="holdout"):
        sp.fresh_seeds(config, "robustness")


def _fake_checkpoints(tmp_path):
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    checkpoints = {}
    for seed in range(200000, 200005):
        path = ckpt_dir / f"dqn_v2_seed{seed}_100_steps.zip"
        path.write_bytes(f"fake {seed}".encode())
        checkpoints[seed] = (path.name, fe.sha256(path))
    return ckpt_dir, checkpoints


def _stand_in_policy(path, config):
    return OrderUpToPolicy(50, 28, 36, config)  # a deterministic stand-in for a DQN checkpoint


def test_behaviour_runs_on_its_own_seeds_and_writes_everything(tmp_path, monkeypatch):
    seen = []

    def fake_fresh(config, name):
        seen.append(name)
        return [0, 1]
    monkeypatch.setattr(sp, "fresh_seeds", fake_fresh)
    monkeypatch.setattr(sp, "STOCK_WINDOWS", [(5, 12)])
    ckpt_dir, checkpoints = _fake_checkpoints(tmp_path)
    record = sp.run_behaviour(ckpt_dir, archive=tmp_path / "archive", material=tmp_path / "material",
                              checkpoints=checkpoints, load_policy=_stand_in_policy)
    assert seen == ["behaviour"]
    out = tmp_path / "archive" / "behaviour"
    assert len(list(out.glob("*_decisions.csv"))) == 7
    a = record["analysis"]
    assert set(a) == {"settled", "echelon", "v2"}
    assert a["v2"]["n_decisions"] == 5 * 2 * 365
    assert sum(a["settled"]["distributions"]["order"]["share"].values()) == pytest.approx(1.0)
    # the settled rule's implied store A level is its target, apart from rounding and the cap
    assert abs(a["settled"]["implied_level"]["store_a"]["mean"] - 24) < 3
    for name in ("behaviour.md", "fig_stock_weeks.png", "fig_action_distributions.png", "fig_implied_depot_level.png"):
        assert (tmp_path / "material" / "behaviour" / name).exists()
    with pytest.raises(SystemExit, match="already"):
        sp.run_behaviour(ckpt_dir, archive=tmp_path / "archive", material=tmp_path / "material",
                         checkpoints=checkpoints, load_policy=_stand_in_policy)


def test_robustness_changes_only_the_demand_means(tmp_path, monkeypatch):
    monkeypatch.setattr(sp, "fresh_seeds", lambda config, name: [0, 1, 2])
    ckpt_dir, checkpoints = _fake_checkpoints(tmp_path)
    calls = []
    template, _ = fe.saved_test_year_rows()

    def fake_evaluate(policy, seeds, config):
        calls.append((dict(config["demand_mean"]), config["lead_time"], config["holding_cost"], list(seeds)))
        rows = [dict(template[i], seed=s) for i, s in enumerate(seeds)]
        from src.evaluate import summarize
        return {"episodes": rows, "summary": summarize(rows)}
    record = sp.run_robustness(ckpt_dir, archive=tmp_path / "archive", material=tmp_path / "material",
                               checkpoints=checkpoints, load_policy=_stand_in_policy, evaluate_fn=fake_evaluate)
    assert len(calls) == 4 * 7
    demands = {(c[0]["store_a"], c[0]["store_b"]) for c in calls}
    assert demands == {(20, 10), (16, 8), (24, 12), (20, 15)}
    base = load_config()
    assert all(c[1] == base["lead_time"] and c[2] == base["holding_cost"] and c[3] == [0, 1, 2] for c in calls)
    saved = json.loads((tmp_path / "archive" / "robustness" / "robustness.json").read_text())
    assert saved["trained_and_tuned_on"].startswith("original demand only")
    assert "trained only on the original demand" in (tmp_path / "material" / "robustness.md").read_text()
    assert set(record["settings"]) == {"original", "minus20", "plus20", "b15"}
    # re-rendering from the saved record gives the same page, without running any policy
    again = sp.rerender_robustness(archive=tmp_path / "archive", material=tmp_path / "again")
    assert again.read_text() == (tmp_path / "material" / "robustness.md").read_text()


def test_robustness_labels_name_the_demand_mean_not_the_lead_time():
    for name, (label, _, _) in sp.ROBUSTNESS_SETTINGS.items():
        assert "lead" not in label.lower()
        assert name == "original" or "demand mean" in label
    # the one-time run stored the shorter label; the display title replaces it
    old = {"label": "Store B mean 15", "demand_mean": {"store_a": 20, "store_b": 15}}
    assert sp.setting_title("b15", old) == "Store B demand mean 15 (demand means: A 20, B 15)"


def test_committed_robustness_page_matches_the_archived_record():
    """Reads archive/robustness/robustness.json only; no policy is run and no seed is used."""
    from src.echelon_baseline import load_echelon_config
    record = json.loads((sp.ARCHIVE / "robustness" / "robustness.json").read_text())
    page = (sp.MATERIAL / "robustness.md").read_text()
    assert page == sp.robustness_material(record, fe.targets_of(load_config(), load_echelon_config()))
    assert "Store B demand mean 15" in page and "its lead time is still 3 days" in page
    assert "Store B mean 15" not in page
