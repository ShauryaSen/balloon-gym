"""The paper's reported numbers, recomputed from the data in paper/."""
import importlib.util
import json
import re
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


@pytest.mark.parametrize("split,name,n", [(splits.VALID, "era5_val", 128), (splits.TEST, "era5_test_coarse", 384)])
def test_published_launch_lists(split, name, n):
    manifest = tables.read_json(f"weather/{name}.json")
    assert len(split.seeds) == len(set(split.seeds)) == n
    assert len(manifest["segments"]) == len(split.windows) == 12
    for record, window in zip(manifest["segments"], split.windows, strict=True):
        assert record["file"] == window.file
        assert record["start_time"] == window.start.isoformat()
        assert record["launch_seeds"] == list(window.seeds)
        assert len(record["start_hours"]) == len(window.seeds)
        assert all(24 <= h <= 180 for h in record["start_hours"])


@pytest.mark.parametrize("name,keys,split", [
    ("station_keeping", ("controller", "seed"), splits.TEST),
    ("area_coverage", ("controller", "seed"), splits.TEST),
    ("targeted_observation", ("controller", "seed"), splits.TEST),
    ("training_levels", ("levels", "seed"), splits.TEST),
    ("forecast_error", ("controller", "training_forecast", "seed", "error_ms"), splits.VALID)])
def test_every_controller_flew_the_whole_split_once(name, keys, split):
    month = {seed: str(w.start.month) for w in split.windows for seed in w.seeds}
    rows = tables.rows(name)
    assert all(0 <= float(r["score"]) <= 1 and r["month"] == month[int(r["launch"])] for r in rows)
    flights = Counter((*(r[k] for k in keys), int(r["launch"])) for r in rows)
    controllers = {k[:-1] for k in flights}
    assert set(flights) == {(*c, seed) for c in controllers for seed in split.seeds}
    assert set(flights.values()) == {1}


@pytest.mark.parametrize("mission,controller,expected", [
    ("station_keeping", "drift", "5.7"), ("station_keeping", "fompc", "23.1"),
    ("station_keeping", "qrdqn", "25.3 +/- 0.5"), ("station_keeping", "ppo", "25.5 +/- 0.4"),
    ("area_coverage", "drift", "6.9"), ("area_coverage", "greedy_steering", "11.5"),
    ("area_coverage", "ppo", "9.3 +/- 0.5"),
    ("targeted_observation", "drift", "4.8"), ("targeted_observation", "greedy_steering", "10.9"),
    ("targeted_observation", "ppo", "5.7 +/- 0.2")])
def test_baseline_scores(mission, controller, expected):
    x = tables.scores(mission, controller=controller)
    assert x.shape == (5 if "+/-" in expected else 1, 384)
    assert tables.text(x, 100, 1) == expected


def test_throughput():
    steps, batches = tables.throughput()
    assert [round(v) for v in steps.values()] == [68, 2632, 13346, 373345, 2404661, 57816504, 370443, 42820518]
    assert list(batches) == [128, 1024, 4096, 16384]
    hours = [r["gpu_hours"] for r in tables.read_json("benchmark/powered_training.json")["runs"]]
    assert (len(hours), round(np.median(hours), 1), round(min(hours), 1), round(max(hours), 1)) == (10, 1.9, 1.5, 2.6)


def test_training_levels():
    hours = [round(48 * tables.scores("training_levels", levels=n).mean(), 2) for n in (2, 6, 18)]
    assert hours == [6.66, 10.02, 10.87]
    assert np.round(tables.level_gain(paired_seeds=True), 2).tolist() == [0.02, 1.74]
    assert np.round(tables.level_gain(paired_seeds=False), 2).tolist() == [-0.03, 1.80]


@pytest.mark.parametrize("error,fompc,qrdqn", [
    ("1.0", "19.91", "15.28 +/- 0.37"), ("3.2", "15.59", "14.86 +/- 0.38"),
    ("5.0", "13.39", "14.14 +/- 0.40"), ("5.7", "11.73", "13.96 +/- 0.40")])
def test_forecast_error(error, fompc, qrdqn):
    x = tables.scores("forecast_error", controller="fompc", error_ms=error)
    assert tables.text(x, 48, 2) == fompc
    x = tables.scores("forecast_error", controller="qrdqn", training_forecast="day_old", error_ms=error)
    assert tables.text(x, 48, 2) == qrdqn


def test_each_run_kept_its_best_checkpoint():
    curves = {}
    for r in tables.rows("validation_curves"):
        curves.setdefault((r["mission"], r["controller"], r["seed"]), []).append((float(r["score"]), int(r["step"])))
    runs = tables.rows("training_runs")
    assert len(runs) == len(curves) == 20
    for r in runs:
        curve = curves[r["mission"], r["controller"], r["seed"]]
        assert len(curve) == (63 if r["mission"] == "station_keeping" else 40)
        assert (float(r["validation_score"]), int(r["selected_step"])) in curve
        assert float(r["validation_score"]) == max(curve)[0]


def test_data_holds_no_machine_paths():
    for path in [*PAPER.rglob("*.json"), *PAPER.glob("run_scripts/**/*.*")]:
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        text = path.read_text()
        assert not re.search(r"/(home|share|scratch|Users)/", text), path
        if path.suffix == ".json":
            json.loads(text)
