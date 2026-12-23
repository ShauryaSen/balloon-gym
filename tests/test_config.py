"""One configuration across the three missions: references equal bg.task's, every setting has a category,
saved configurations replay, any changed condition is custom, and every scored run carries its provenance."""

import dataclasses
import datetime as dt
import inspect
import json

import numpy as np
import pytest

import balloongym as bg
from balloongym import missions, provenance, splits
from balloongym.config import BENCHMARK, CATEGORIES, FLEET_CATEGORY, PINNED, STATION_CATEGORY, STRUCTURAL, Config, reference, setting_names
from balloongym.tasks import Task, make_task

pytestmark = pytest.mark.fast

TINY = splits.Split("tiny", splits.TEST.windows[:2])  # January and February 2022, 64 launches


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Two synthetic 2022 windows in the test records' form (240 h, 6-hourly, 18 levels)"""
    folder = tmp_path_factory.mktemp("records")
    for i, window in enumerate(TINY.windows):
        wind = bg.synthetic(seed=i, hours=splits.WINDOW_HOURS, step_hours=splits.STEP_HOURS, levels=18, lat=(-30.0, 30.0), resolution_deg=10.0)
        bg.save(str(folder / window.file), wind, start_time=window.start.isoformat(), source="ERA5")
    return folder


@pytest.fixture
def published(folder, monkeypatch):
    """The folder's records, taken as the published ones"""
    for window in TINY.windows:
        monkeypatch.setitem(splits.RECORD_SHA256, window.file, provenance.sha256_file(folder / window.file))
    return folder


# --- references ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mission", BENCHMARK)
def test_reference_builds_the_task(mission):
    ref = reference(mission)
    assert ref.build() == bg.task(mission)
    assert ref.label == "reference" and not ref.changes()
    assert Config.of(bg.task(mission)) == ref
    assert bg.config(mission) == ref and bg.reference(mission) == ref


def test_reference_values_are_the_papers():
    """The paper's reference values, read from what the code builds"""
    station = bg.task("station_keeping")
    assert (station.n_balloons, station.episode_hours, station.step_minutes, station.radius_km) == (1, pytest.approx(48.0), pytest.approx(3.0), 50.0)
    for mission in ("area_coverage", "targeted_observation"):
        cfg = bg.task(mission).cfg
        assert (cfg.n_balloons, cfg.spread_km, cfg.region_radius_km, cfg.episode_hours, cfg.decide_minutes) == (4, 250.0, 500.0, 48.0, 60.0)
    assert bg.task("area_coverage").cfg.area_footprint_km == 100.0
    t = bg.task("targeted_observation").cfg
    assert (t.n_sites, t.open_hours, t.period_hours, t.target_footprint_km) == (8, 6.0, 12.0, 50.0)
    assert len(splits.TEST.seeds) == 384 and len(splits.VALID.seeds) == 128
    assert {w.start.year for w in splits.TEST.windows} == {2022} and len(splits.TEST.windows) == 12
    assert {w.start.year for w in splits.VALID.windows} == {2021}
    for mission, pinned in PINNED.items():
        assert {k: reference(mission)[k] for k in pinned} == pinned
    assert reference("station_keeping").resolve()["derived"]["launches"] == 384


# --- categories ---------------------------------------------------------------------------------------------------


def test_every_field_has_a_category():
    """A new field of FleetConfig, Mission, Task or make_task must be given a category (config.*_CATEGORY)"""
    fleet = [f.name for f in dataclasses.fields(missions.FleetConfig)]
    fleet += [f.name for f in dataclasses.fields(missions.Mission) if f.name not in ("task", "cfg")]
    station = [p for p in inspect.signature(make_task).parameters if p not in ("name", "task_overrides")]
    station += [f.name for f in dataclasses.fields(Task) if f.name not in STRUCTURAL]
    missing = sorted({n for n in fleet if n not in FLEET_CATEGORY} | {n for n in station if n not in STATION_CATEGORY})
    assert not missing, f"uncategorised settings, add them to config.FLEET_CATEGORY / STATION_CATEGORY: {missing}"
    for mission in BENCHMARK:
        ref = reference(mission)
        assert set(ref.settings) == set(CATEGORIES), ref.settings.keys()
        assert set(ref.flat()) == set(setting_names(mission))
        assert set(fleet if mission != "station_keeping" else station) <= set(ref.flat())
    assert set(FLEET_CATEGORY.values()) | set(STATION_CATEGORY.values()) == set(CATEGORIES)


# --- changing, comparing, saving ----------------------------------------------------------------------------------


def test_two_balloons_is_a_visible_custom_diff():
    ref = reference("area_coverage")
    two = bg.config("area_coverage", n_balloons=2)
    assert two.label == "custom"
    assert two.diff(ref) == {"balloon.n_balloons": (2, 4)} == two.changes()
    assert two.build() == bg.task("area_coverage", n_balloons=2)
    assert ref.replace(balloon={"n_balloons": 2}) == two
    assert two.resolve()["changes"] == {"balloon.n_balloons": [2, 4]}


@pytest.mark.parametrize("mission,settings", [
    ("station_keeping", {"n_balloons": 3, "episode_hours": 24.0, "physics": "powered", "sharing": "private", "forecast": "truth",
                         "station": (2.0, 120.0), "launch_hours": 60.0, "planning": "independent", "physics_features": False}),
    ("area_coverage", {"n_balloons": 2, "episode_hours": 24.0, "physics": "powered", "sharing": "private", "forecast": "truth",
                       "planning": "independent", "memory": 24, "physics_features": False}),
    ("targeted_observation", {"window_hours": 3.0, "sharing": "none", "physics": "ble"})])
def test_config_and_task_take_the_same_settings(mission, settings, tmp_path):
    cfg = bg.config(mission, **settings)
    assert cfg.build() == bg.task(mission, **settings) and cfg.label == "custom"
    cfg.save(tmp_path / "c.json")
    assert Config.load(tmp_path / "c.json") == cfg == Config.of(cfg.build())


def test_both_names_of_a_value_are_one_configuration():
    for name, one, other in (("physics", "powered", "ble"), ("planning", "independent", "own"), ("sharing", "private", "own")):
        for mission in BENCHMARK:
            assert bg.config(mission, **{name: one}) == bg.config(mission, **{name: other}), (mission, name)
    for mission in BENCHMARK:
        assert bg.config(mission, sharing="shared").label == bg.config(mission, sharing="fleet").label == "reference"
        assert bg.config(mission, planning="independent").label == "reference"  # the reference planner's own setting


def test_label_follows_the_evaluation_conditions():
    ref = reference("targeted_observation")
    assert ref.replace(lookahead_hours=6.0).label == "reference"  # the steering rule's own setting: not a condition
    assert ref.replace(lookahead_hours=6.0).diff(ref) == {"controller.lookahead_hours": (6.0, 12.0)}
    assert ref.replace(split="valid2021").label == "reference"  # the paper's validation launches
    assert ref.replace(seeds=range(8)).label == "custom"  # a subset of the test launches
    assert ref.replace(metric="sites_seen").label == "custom"
    assert ref.replace(decide_minutes=30.0).label == "custom"  # action cadence
    assert ref.replace(weather="synthetic").label == "custom"
    assert reference("station_keeping").replace(arrival_km=100.0).changes() == {"mission.arrival_km": (100.0, 50.0)}
    assert reference("station_keeping").replace(planning="own").label == "reference"
    with pytest.raises(ValueError):
        ref.replace(n_ballons=2)
    with pytest.raises(ValueError):
        ref.replace(seeds=[999_999])
    with pytest.raises(ValueError):
        ref.replace(n_balloons=0)  # checked by build()


@pytest.mark.parametrize("mission", BENCHMARK)
def test_saved_configuration_replays(mission, tmp_path):
    changes = {"station_keeping": {"step_minutes": 6.0, "lat_band": (-5.0, 5.0), "seeds": [0, 1, 40]},
               "area_coverage": {"n_balloons": 2, "spread_km": 100.0, "split": "valid2021"},
               "targeted_observation": {"open_hours": 2.0, "features": "drift", "metric": "visits"}}[mission]
    cfg = bg.config(mission, **changes)
    cfg.save(tmp_path / "c.json")
    back = Config.load(tmp_path / "c.json")
    assert back == cfg and back.build() == cfg.build() and back.label == cfg.label
    assert bg.config(tmp_path / "c.json") == cfg
    assert json.loads((tmp_path / "c.json").read_text())["label"] == cfg.label
    stale = json.loads((tmp_path / "c.json").read_text()) | {"version": "0"}
    assert Config.load(stale).label == "custom"


def test_task_keeps_working():
    assert bg.task("area_coverage", n_balloons=2).cfg.n_balloons == 2
    assert bg.task("station_keeping", step_minutes=6.0).n_moves == 480
    assert bg.config("station_keeping", step_minutes=6.0).build() == bg.task("station_keeping", step_minutes=6.0)


# --- provenance ---------------------------------------------------------------------------------------------------


def test_split_run_carries_its_provenance(published, tmp_path):
    cfg = reference("station_keeping").replace(seeds=[0, 1, 32])
    out = bg.evaluate_config(cfg, "drift", records=published, out=tmp_path / "p.json")
    prov = provenance.read(tmp_path / "p.json")
    assert prov == json.loads(json.dumps(out["provenance"]))
    assert prov["label"] == "custom" and prov["config"]["changes"] == {"evaluation.seeds": [[0, 1, 32], None]}
    assert prov["seeds"] == [0, 1, 32]
    assert [r["sha256"] for r in prov["records"]] == [provenance.sha256_file(published / w.file) for w in TINY.windows]
    full = bg.evaluate_split(bg.task("station_keeping"), "drift", TINY, records=published)
    pick = [list(full["seed"]).index(s) for s in (0, 1, 32)]
    np.testing.assert_array_equal(out["results"]["score"], full["score"][pick])
    for row, window, score in zip(prov["launches"], (TINY.windows[0], TINY.windows[0], TINY.windows[1]), out["results"]["score"]):
        assert row["record"] == window.file and row["results"]["score"] == score
        assert dt.datetime.fromisoformat(row["start_utc"]) == window.start + dt.timedelta(hours=row["start_hours"])
        assert len(row["balloons"]) == 1 and abs(row["balloons"][0]["lat"] - row["station"]["lat"]) < 0.01
    assert prov["controller"]["name"] == "drift" and prov["controller"]["version"] == f"balloongym {bg.__version__}"
    assert Config.load(tmp_path / "p.json") == cfg


def test_evaluate_split_writes_provenance_and_returns_the_same(published, tmp_path):
    task = bg.task("station_keeping")
    plain = bg.evaluate_split(task, "drift", TINY, records=published)
    written = bg.evaluate_split(task, "drift", TINY, records=published, out=tmp_path / "p.json", controller_version="v7")
    assert plain.keys() == written.keys()
    for k in set(plain) - {"seconds"}:  # wall time differs
        np.testing.assert_array_equal(plain[k], written[k])
    prov = provenance.read(tmp_path / "p.json")
    assert prov["label"] == "custom"  # two of the twelve windows
    assert prov["config"]["evaluation"]["split"] == "test2022" and len(prov["launches"]) == 64
    assert prov["controller"]["version"] == "v7"


def test_fleet_run_on_a_wind_is_custom_with_its_launches(tmp_path):
    wind = bg.synthetic(seed=1)
    mission = bg.task("area_coverage", episode_hours=12.0)
    policy = lambda obs: 0.3 + 0.0 * obs[:, 0]
    res = bg.evaluate(mission, wind, policy, seeds=[5, 6], out=tmp_path / "p.json")
    prov = provenance.read(tmp_path / "p.json")
    assert prov["label"] == "custom"
    assert prov["config"]["changes"]["environment.weather"] == ["user", "era5"]
    assert prov["config"]["changes"]["mission.episode_hours"] == [12.0, 48.0]
    assert prov["records"][0]["kind"] == "arrays" and prov["records"][0]["sha256"] == provenance.sha256_arrays(wind)
    assert prov["controller"]["name"].endswith("<lambda>") and prov["controller"]["version"] is None
    for row, seed, score in zip(prov["launches"], (5, 6), res["score"]):
        drawn = missions.draw(seed, mission.cfg, wind)
        assert row["seed"] == seed and row["results"]["coverage"] == pytest.approx(score)
        assert row["region_centre"] == {"lat": pytest.approx(drawn.lat0), "lon": pytest.approx(drawn.lon0)}
        assert len(row["balloons"]) == 4 and row["start_utc"] is None


def test_published_record_hashes_are_checked(folder, tmp_path, monkeypatch):
    monkeypatch.setitem(splits.RECORD_SHA256, TINY.windows[0].file, "0" * 64)
    out = bg.evaluate_config(reference("station_keeping").replace(seeds=[0]), "drift", records=folder)
    assert out["provenance"]["label"] == "custom" and out["provenance"]["notes"]
    assert out["provenance"]["config"]["settings"]["environment"]["weather"] == "user"

