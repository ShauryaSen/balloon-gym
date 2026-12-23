"""Reference or custom, across the three missions: every evaluation condition changed alone makes a run custom,
controller-only settings do not, a split record that contradicts its window or a privileged controller cannot pass
as the reference, and a custom run replays from its provenance to the same scores.

Synthetic records in the test records' form stand in for the split's, with the published hashes set aside, and a
two-window, two-launch-per-window copy under the same name for the 384-launch test split."""

import dataclasses
import datetime as dt
import json

import numpy as np
import pytest

import balloongym as bg
from balloongym import provenance, splits
from balloongym.config import BENCHMARK, METRIC, METRICS, RECIPE, Config, reference, setting_names
from balloongym.wind import with_forecast

pytestmark = pytest.mark.fast

MINI = splits.Split("test2022", tuple(splits.Window(w.start, w.seeds[:2]) for w in splits.TEST.windows[:2]))
SHORT = {"station_keeping": {}, "area_coverage": {"episode_hours": 12.0}, "targeted_observation": {"episode_hours": 12.0}}
FLEET_SITES = tuple((float(i), 20.0 + i) for i in range(8))

# One valid change per evaluation condition. A tuple of names changes those together where one needs the other.
CHANGED = {
    "station_keeping": {
        "station": (0.0, 10.0), "arrival_km": 100.0, "episode_hours": 24.0, "n_balloons": 2, "physics": "ble",
        "launch": ((0.0, 10.0, 15.0),), "starts": "zero", "day_of_year": 30.0, "launch_hours": 12.0,
        ("launch_utc", "record_utc"): ("2022-01-17T00:00:00", "2022-01-16T00:00:00"), "lat_band": (-5.0, 5.0),
        "weather": "cbottle", "sigma_ms": 1.0, "sharing": "own", "kernel": "fitted.json", "step_minutes": 6.0,
        "forecast": "truth", ("physics", "physics_features"): ("ble", False),
    },
    "fleet": {
        "episode_hours": 24.0, "region_radius_km": 400.0, "cell_km": 50.0, "area_footprint_km": 50.0, "n_sites": 4,
        "target_footprint_km": 25.0, "period_hours": 6.0, "open_hours": 3.0, "centre": (0.0, 20.0), "sites": FLEET_SITES,
        "windows": ((0.0, 6.0),), ("physics", "energy_weight"): ("ble", 1.0), ("physics", "soc_floor"): ("ble", 0.2),
        ("physics", "start_soc"): ("ble", 0.5), "step_minutes": 6.0, "n_balloons": 2, "spread_km": 100.0,
        "climb_km_per_3h": 2.2, "physics": "ble", "formation": "colocated", "launch_centre": (0.0, 20.0),
        ("formation", "launch"): ("explicit", tuple((0.0, 20.0 + i, 15.0) for i in range(4))), "lat_min": -5.0, "lat_max": 5.0,
        "day_of_year": 30.0, "launch_hours": 12.0, ("launch_utc", "record_utc"): ("2022-01-17T00:00:00", "2022-01-16T00:00:00"),
        "weather": "cbottle", "sigma_ms": 1.0, "features": "drift", "sharing": "own", "latency_hours": 1.0,
        "measure_minutes": 30.0, "window_hours": 6.0, ("physics", "physics_features"): ("ble", False), "forecast": "truth", "decide_minutes": 30.0, "memory": 96, "action": "target",
    },
}
RECIPE_CHANGED = {"planning": "own", "lookahead_hours": 6.0, "plan_step_minutes": 15.0, "n_altitudes": 4,
                  "proximity_km": 100.0, "proximity_weight": 0.0}


def _changes(mission):
    table = CHANGED["station_keeping" if mission == "station_keeping" else "fleet"]
    for names, values in table.items():
        yield (dict(zip(names, values)) if isinstance(names, tuple) else {names: values})


# --- every setting --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mission", BENCHMARK)
def test_every_condition_changed_alone_is_custom(mission):
    ref = reference(mission)
    tried = set(RECIPE[mission])
    for change in _changes(mission):
        cfg = ref.replace(**change)
        tried |= set(change)
        assert cfg.label == "custom", change
        assert {k.split(".", 1)[1] for k in cfg.changes()} == set(change), change
        assert Config.of(cfg.build()) == cfg.replace(weather="era5"), change  # the task alone carries every change
    assert tried == set(setting_names(mission)), f"settings without a label check: {set(setting_names(mission)) - tried}"


@pytest.mark.parametrize("mission", BENCHMARK)
def test_controller_only_settings_stay_reference(mission):
    ref = reference(mission)
    for name in RECIPE[mission]:
        cfg = ref.replace(**{name: RECIPE_CHANGED[name]})
        assert cfg.label == "reference" and set(cfg.diff(ref)) == {f"controller.{name}"}, name


@pytest.mark.parametrize("mission", BENCHMARK)
def test_seeds_and_metric(mission):
    ref = reference(mission)
    assert ref.replace(seeds=list(reversed(splits.TEST.seeds))).label == "reference"  # the whole split, any order
    assert ref.replace(seeds=list(reversed(splits.TEST.seeds))).evaluation["seeds"] is None
    assert ref.replace(seeds=splits.TEST.seeds[:-1]).label == "custom"
    assert ref.replace(seeds=splits.TEST.seeds + [0]).label == "custom"  # a launch twice
    assert ref.replace(split="valid2021").label == "reference"
    assert ref.replace(split=None).label == "custom"
    for metric in set(METRICS[mission]) - {METRIC[mission]}:
        assert ref.replace(metric=metric).label == "custom", metric


def test_privileged_forecast_is_a_custom_information_condition():
    for mission in ("area_coverage", "targeted_observation"):
        cfg = reference(mission).replace(forecast="truth")
        assert cfg.changes() == {"information.forecast": ("truth", "given")}


def test_task_settings_outside_the_configuration_cannot_pass_as_reference(tmp_path):
    station = bg.task("station_keeping")
    wider = dataclasses.replace(station, balloon=dataclasses.replace(station.balloon, climb_cap_km=2 * station.balloon.climb_cap_km))
    with pytest.raises(ValueError):
        Config.of(wider)
    bg.evaluate(wider, bg.synthetic(seed=0), "drift", seeds=[0], out=tmp_path / "p.json")
    prov = provenance.read(tmp_path / "p.json")
    assert prov["label"] == "custom" and prov["notes"]
    with pytest.raises(ValueError, match="no configuration to replay"):
        Config.load(tmp_path / "p.json")


# --- split records ----------------------------------------------------------------------------------------------------


@pytest.fixture
def mini(monkeypatch):
    """test2022 cut to two windows of two launches, so a run of the whole split is quick, on records of any contents"""
    monkeypatch.setattr(splits, "RECORD_SHA256", {})
    monkeypatch.setitem(splits.SPLITS, "test2022", MINI)
    return MINI


def _write(folder, wind, window, **extra):
    extra = {"start_time": window.start.isoformat(), "source": "ERA5 HEALPix NEST nside64", **extra}
    bg.save(str(folder / window.file), wind, **{k: v for k, v in extra.items() if v is not None})


def _records(folder, **extra):
    folder.mkdir(exist_ok=True)
    for i, window in enumerate(MINI.windows):
        wind = bg.synthetic(seed=i, hours=splits.WINDOW_HOURS, step_hours=splits.STEP_HOURS, levels=18, lat=(-30.0, 30.0),
                            resolution_deg=10.0)
        _write(folder, wind, window, **extra)
    return folder


@pytest.mark.parametrize("mission", BENCHMARK)
def test_whole_split_on_its_records_is_reference(mission, mini, tmp_path):
    folder = _records(tmp_path / "r")
    out = bg.evaluate_config(reference(mission), "drift", records=folder)
    prov = out["provenance"]
    assert prov["label"] == "reference" and not prov["notes"], prov["notes"]
    assert prov["config"]["evaluation"] == {"split": "test2022", "seeds": None, "metric": reference(mission).metric}
    assert [r["forecast"] for r in prov["records"]] == ["persistence24"] * 2
    assert prov["seeds"] == MINI.seeds


@pytest.mark.parametrize("problem", ["start_time", "source", "forecast", "no start_time", "no source"])
def test_a_record_that_contradicts_its_window_is_custom(problem, mini, tmp_path):
    folder = _records(tmp_path / "r")
    window = MINI.windows[1]
    wind = bg.load(str(folder / window.file))
    if problem == "start_time":
        _write(folder, wind, window, start_time="2021-02-16T00:00:00")
    elif problem == "source":
        _write(folder, wind, window, source="cBottle-3d sample")
    elif problem.startswith("no "):
        _write(folder, wind, window, **{problem[3:]: None})
    else:
        _write(folder, with_forecast(wind, "truth"), window)  # perfect information smuggled into the record
    out = bg.evaluate_config(reference("station_keeping"), "drift", records=folder)
    prov = out["provenance"]
    assert prov["label"] == "custom" and any(window.file in n for n in prov["notes"]), prov["notes"]
    assert prov["config"]["settings"]["environment"]["weather"] == "user" and prov["config"]["evaluation"]["split"] is None
    assert prov["records"][0]["mismatch"] == [] and prov["records"][1]["mismatch"]
    clean = bg.evaluate_config(reference("station_keeping"), "drift", records=_records(tmp_path / "clean"))
    np.testing.assert_array_equal(out["results"]["score"][:2], clean["results"]["score"][:2])  # scores untouched


def test_a_record_with_other_contents_than_the_published_is_custom(mini, tmp_path, monkeypatch):
    folder = _records(tmp_path / "r")
    published = {w.file: provenance.sha256_file(folder / w.file) for w in MINI.windows}
    monkeypatch.setattr(splits, "RECORD_SHA256", published)
    run = lambda: bg.evaluate_config(reference("station_keeping"), "drift", records=folder)["provenance"]
    assert run()["label"] == "reference"
    published[MINI.windows[1].file] = "0" * 64
    prov = run()
    assert prov["label"] == "custom" and any("published" in n and MINI.windows[1].file in n for n in prov["notes"])


def test_every_split_record_has_a_published_hash():
    files = {w.file for split in splits.SPLITS.values() for w in split.windows}
    assert files == set(splits.RECORD_SHA256) and len(set(splits.RECORD_SHA256.values())) == 24


def test_privileged_controller_is_custom(mini, tmp_path):
    folder = _records(tmp_path / "r")
    task = bg.task("station_keeping")
    wind = bg.load(str(folder / MINI.windows[0].file))
    res = {"score": np.zeros(2)}
    pieces = [provenance.piece(task, wind, MINI.windows[0].seeds, res, record=folder / MINI.windows[0].file, start=MINI.windows[0].start),
              provenance.piece(task, bg.load(str(folder / MINI.windows[1].file)), MINI.windows[1].seeds, res,
                               record=folder / MINI.windows[1].file, start=MINI.windows[1].start)]
    for name, label in (("mpc", "reference"), ("mpc_blind", "reference"), ("mpc_truth", "custom"), ("hindsight", "custom")):
        prov = provenance.make(task, name, pieces, list(MINI.windows))
        assert prov["label"] == label, name
        assert bool(prov["controller"]["privileged"]) == (label == "custom"), name
    # in memory, a perfect forecast is recorded as such and the run is custom
    out = bg.evaluate(bg.task("area_coverage", episode_hours=12.0), with_forecast(wind, "truth"), "drift", seeds=[0], out=tmp_path / "p.json")
    prov = provenance.read(tmp_path / "p.json")
    assert prov["label"] == "custom" and prov["records"][0]["forecast"] == "other"
    assert out["score"].shape == (1,)


def test_record_utc_that_misses_the_record_is_noted(mini, tmp_path):
    folder = _records(tmp_path / "r")
    cfg = reference("station_keeping").replace(launch_utc="2022-01-17T00:00:00", record_utc="2022-01-16T00:00:00")
    prov = bg.evaluate_config(cfg, "drift", records=folder)["provenance"]
    assert prov["label"] == "custom"
    timing = [n for n in prov["notes"] if "record_utc" in n]
    assert len(timing) == 1 and MINI.windows[1].start.isoformat() in timing[0]  # February's record, January's hour 0


# --- replay -----------------------------------------------------------------------------------------------------------


CUSTOM = {"station_keeping": {"step_minutes": 6.0, "lat_band": (-5.0, 5.0)},
          "area_coverage": {"n_balloons": 2, "decide_minutes": 30.0, "sharing": "own"},
          "targeted_observation": {"open_hours": 3.0, "period_hours": 6.0, "features": "drift"}}


@pytest.mark.parametrize("mission", BENCHMARK)
def test_custom_run_replays_from_its_provenance(mission, mini, tmp_path):
    folder = _records(tmp_path / "r")
    cfg = reference(mission).replace(**SHORT[mission], **CUSTOM[mission], seeds=[MINI.seeds[0], MINI.seeds[3]])
    first = bg.evaluate_config(cfg, "drift", records=folder, out=tmp_path / "p.json")
    prov = provenance.read(tmp_path / "p.json")
    again = Config.load(tmp_path / "p.json")
    assert again == cfg and prov["label"] == again.label == "custom"
    assert set(prov["config"]["changes"]) == set(cfg.changes())
    second = bg.evaluate_config(again, "drift", records=folder)
    for key in set(first["results"]) - {"seconds"}:
        np.testing.assert_array_equal(first["results"][key], second["results"][key])
    rows = prov["launches"]
    assert [r["seed"] for r in rows] == [MINI.seeds[0], MINI.seeds[3]] and [r["record"] for r in rows] == [w.file for w in MINI.windows]
    for row, window in zip(rows, MINI.windows):
        assert dt.datetime.fromisoformat(row["start_utc"]) == window.start + dt.timedelta(hours=row["start_hours"])
    assert json.loads(json.dumps(prov)) == prov
