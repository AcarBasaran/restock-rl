"""Integrity checks for archive/ (permanent copy of report-critical results)."""
import hashlib
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "archive"
TEST_YEARS = ROOT / "notes" / "data" / "test-years"


def _sums() -> dict[str, str]:
    lines = (ARCHIVE / "SHA256SUMS").read_text().splitlines()
    return {name: digest for digest, name in (line.split("  ", 1) for line in lines if line)}


def test_checksum_list_matches_every_file():
    sums = _sums()
    files = {p.relative_to(ARCHIVE).as_posix() for p in ARCHIVE.rglob("*") if p.is_file()}
    assert files - {"SHA256SUMS", "README.md"} == set(sums)
    for name, digest in sums.items():
        assert hashlib.sha256((ARCHIVE / name).read_bytes()).hexdigest() == digest, name


def test_no_model_files_in_git():
    assert not list(ARCHIVE.rglob("*.zip"))


@pytest.mark.parametrize("name, archived", [
    ("baseline_test_years.csv", "tuning1/20261115-114254_test/baseline_test_years.csv"),
    ("dqn_v2_seed_index_0_test_years.csv", "tuning1/20261115-114254_test/dqn_v2_seed_index_0_test_years.csv"),
    ("dqn_v2_seed_index_1_test_years.csv", "tuning1/20261115-114254_test/dqn_v2_seed_index_1_test_years.csv"),
    ("dqn_v2_seed_index_2_test_years.csv", "tuning1/20261115-114254_test/dqn_v2_seed_index_2_test_years.csv"),
    ("dqn_v2_seed_index_3_test_years.csv", "tuning1/20261115-125536_test_extra_seeds/dqn_v2_seed_index_3_test_years.csv"),
    ("dqn_v2_seed_index_4_test_years.csv", "tuning1/20261115-125536_test_extra_seeds/dqn_v2_seed_index_4_test_years.csv"),
])
def test_final_per_year_csvs_match_notes_data(name, archived):
    assert (ARCHIVE / archived).read_bytes() == (TEST_YEARS / name).read_bytes()


def test_headline_numbers():
    final = json.loads((ARCHIVE / "tuning1/20261115-125536_test_extra_seeds/test_all_seeds.json").read_text())
    assert final["selected_on"] == "tuning"
    assert round(final["baseline_test"]["mean_total_reward"]) == 96614
    means = [v["mean_total_reward"] for v in final["dqn_test_per_seed"].values()]
    assert len(means) == 5 and round(sum(means) / 5) == 97108
    assert round(final["paired_all_seeds"]["mean_difference_per_year"]) == 494
    assert final["paired_all_seeds"]["years_dqn_better"] == 47
    grid = json.loads((ARCHIVE / "grid_search/20261115-052007_best.json").read_text())["best"]
    assert (grid["depot_target"], grid["store_a_target"], grid["store_b_target"]) == (60, 24, 32)


def test_paths_are_scrubbed():
    for p in ARCHIVE.rglob("*"):
        if p.suffix in {".json", ".md", ".csv"}:
            text = p.read_text()
            assert not re.search(r"\bai\d\d\.[a-z]", text), p  # node names only, no host domain
            for prefix in ("/home/", "/scratch/"):
                for chunk in text.split(prefix)[1:]:
                    assert chunk.startswith("$USER"), (p, prefix + chunk[:30])
