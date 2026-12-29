"""Checks on the per-year test results copied into notes/data/test-years/.

The files are copies of saved evaluation output (results/ is not committed).
These tests make sure they are complete, internally consistent, and still
reproduce the numbers published in notes/tuning-round-1.md.
"""

import csv
import statistics
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parent.parent / "notes" / "data" / "test-years"
BASELINE = "baseline_test_years.csv"
DQN = [f"dqn_v2_seed_index_{i}_test_years.csv" for i in range(5)]
TEST_SEEDS = list(range(900000, 900050))


def _load(name):
    with open(DATA_DIR / name, newline="") as f:
        return list(csv.DictReader(f))


def _rewards(name):
    return [float(row["total_reward"]) for row in _load(name)]


@pytest.mark.parametrize("name", [BASELINE] + DQN)
def test_file_covers_the_50_test_years_in_order(name):
    rows = _load(name)
    assert [int(row["seed"]) for row in rows] == TEST_SEEDS
    assert {row["days_counted"] for row in rows} == {"365"}


@pytest.mark.parametrize("name", [BASELINE] + DQN)
def test_rows_are_internally_consistent(name):
    for row in _load(name):
        sales_a, sales_b = int(row["sales_a"]), int(row["sales_b"])
        demand_a, demand_b = int(row["demand_a"]), int(row["demand_b"])
        assert float(row["total_reward"]) == int(row["revenue"]) - int(row["holding_cost"])
        assert int(row["revenue"]) == 10 * (sales_a + sales_b)
        assert int(row["lost_a"]) == demand_a - sales_a
        assert int(row["lost_b"]) == demand_b - sales_b
        assert float(row["fill_rate_a"]) == pytest.approx(sales_a / demand_a)
        assert float(row["fill_rate_b"]) == pytest.approx(sales_b / demand_b)
        assert float(row["fill_rate"]) == pytest.approx((sales_a + sales_b) / (demand_a + demand_b))


def test_same_seed_means_same_demand_for_every_policy():
    demands = [[(row["demand_a"], row["demand_b"]) for row in _load(name)] for name in [BASELINE] + DQN]
    assert all(d == demands[0] for d in demands)


def test_files_reproduce_the_published_numbers():
    base = _rewards(BASELINE)
    dqn = [_rewards(name) for name in DQN]
    seed_means = [statistics.mean(r) for r in dqn]
    assert round(statistics.mean(base)) == 96614
    assert round(statistics.mean(seed_means)) == 97108
    assert round(statistics.stdev(seed_means)) == 72

    per_year = [statistics.mean(values) - b for *values, b in zip(*dqn, base)]
    assert round(statistics.mean(per_year)) == 494
    assert round(statistics.stdev(per_year)) == 316
    assert sum(d > 0 for d in per_year) == 47

    years_better = [sum(x > b for x, b in zip(r, base)) for r in dqn]
    assert years_better == [44, 49, 47, 44, 46]
