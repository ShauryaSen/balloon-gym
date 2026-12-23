"""The paper's fidelity-transfer and training-winds results, recomputed from the data in paper/."""
import importlib.util
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from balloongym import splits

PAPER = Path(__file__).resolve().parents[1] / "paper"
if not PAPER.is_dir():
    pytest.skip("paper evidence requires the full checkout", allow_module_level=True)

spec = importlib.util.spec_from_file_location("paper_tables", PAPER / "tables.py")
tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tables)


@pytest.mark.parametrize("name,key,arms", [
    ("training_days", "days", tables.DAYS), ("training_sources", "source", tables.SOURCES)])
def test_every_policy_flew_all_four_years_once(name, key, arms):
    month = {seed: str(w.start.month) for w in splits.TEST.windows for seed in w.seeds}
    rows = tables.rows(name)
    assert all(0 <= float(r["score"]) <= 1 and r["month"] == month[int(r["launch"])] for r in rows)
    flights = Counter((r[key], int(r["year"]), int(r["seed"]), int(r["launch"])) for r in rows)
    assert set(flights) == {(str(a), y, s, i) for a in arms for y in tables.YEARS for s in range(1, 6) for i in month}
    assert set(flights.values()) == {1}


@pytest.mark.parametrize("controller,varied,setting,expected", [
    ("qrdqn", "none", "", 31.5), ("qrdqn", "hours", 6, 31.1), ("qrdqn", "degrees", 8, 31.1), ("qrdqn", "levels", 2, 16.7),
    ("mpc", "levels", 2, 11.0), ("mpc_measurements", "levels", 2, 26.1)])
def test_july_fidelity(controller, varied, setting, expected):
    x = tables.scores("july_fidelity", controller=controller, varied=varied, setting=setting)
    assert x.shape == (5 if controller == "qrdqn" else 1, 32)
    assert round(100 * x.mean(), 1) == expected


def test_july_study_has_fourteen_simplified_copies():
    copies = {(r["varied"], r["setting"]) for r in tables.rows("july_fidelity")} - {("none", "")}
    assert len(copies) == 14
    for controller in ("qrdqn", "mpc", "mpc_measurements"):
        for varied, setting in copies:
            assert tables.scores("july_fidelity", controller=controller, varied=varied, setting=setting).shape[1] == 32


@pytest.mark.parametrize("source,test_year,four_years,exits", [
    ("era5", "11.29 +/- 0.39", "10.73 +/- 0.20", 34), ("ble", "11.46 +/- 0.28", "10.68 +/- 0.21", 17),
    ("random_field", "11.19 +/- 0.20", "10.53 +/- 0.12", 26), ("cbottle_adapted", "10.96 +/- 0.17", "10.19 +/- 0.10", 48),
    ("cbottle_original", "7.43 +/- 0.36", "6.89 +/- 0.34", 62)])
def test_training_sources(source, test_year, four_years, exits):
    assert tables.text(tables.scores("training_sources", source=source, year=2022), 48, 2) == test_year
    assert tables.text(tables.four_years("training_sources", source=source), 1, 2) == four_years
    assert round(100 * tables.exit_share(source)) == exits


def test_training_days():
    hours = [round(48 * tables.scores("training_days", days=d, year=2022).mean(), 1) for d in tables.DAYS]
    assert hours == [12.1, 12.3, 12.5, 12.5, 12.4]
    reference = tables.scores("station_keeping", controller="qrdqn")
    assert np.allclose(tables.scores("training_days", days=30, year=2022), reference, atol=1e-6)


def test_four_year_differences():
    gaps = {name: np.round(gap, 2).tolist() for name, gap in tables.training_gaps().items()}
    assert gaps == {"3120 days": [0.21, -0.12, 0.58], "ble": [-0.05, -0.45, 0.34], "random_field": [-0.20, -0.56, 0.18],
                    "cbottle_adapted": [-0.54, -0.93, -0.15], "cbottle_original": [-3.84, -4.56, -3.14]}
