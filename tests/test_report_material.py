"""src/report_material.py builds every table, figure and the facts sheet from committed data."""
import numpy as np

from src import report_material as rm


def test_build_writes_everything_with_the_published_numbers(tmp_path):
    files = rm.build(out=tmp_path / "material", fig_dir=tmp_path / "figures")
    for path in files.values():
        assert path.exists() and path.stat().st_size > 0
    facts = files["facts"].read_text()
    for expected in ("60 / 24 / 32", "4,608", "264.4512", "120 / 28 / 36", "67,764 ± 21,110", "97,027 ± 31",
                     "96,614.1", "97,108.3 ± 72", "+494.1", "47 of 50", "+693.2", "50 of 50", "96,851.6 ± 48",
                     "+428.6", "+685.7"):
        assert expected in facts, expected
    main = files["main_test"].read_text()
    assert "96,614 (± 1,156)" in main and "97,108 ± 72" in main


def test_decomposition_adds_up():
    test = rm.test_rows()
    dec = rm.decomposition(*test)
    for name in ("v2", "echelon"):
        assert np.isclose(dec[name]["revenue"] - dec[name]["holding_cost"], dec[name]["profit"])
    assert round(dec["v2"]["profit"]) == 494 and round(dec["v2"]["revenue"]) == 834
