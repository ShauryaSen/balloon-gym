"""The public API scores a controller exactly as the paper's evaluators do (scripts/transfer_eval.py for station keeping,
scripts/transfer_fleet_eval.py for the fleet tasks), and the splits are the launches the records were built with."""

import dataclasses
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import balloongym as bg
from balloongym import missions, records, splits
from balloongym.env import StationEnv, missions_for
from balloongym.missions import Mission
from balloongym.sim import qrdqn, rl, station_env
from balloongym.tasks import FORECAST_SIGMA_MS, Task
from balloongym.train import FLEET_RL, SETUP_C
from scripts import transfer_eval as te
from scripts import transfer_records as tr

pytestmark = pytest.mark.fast  # pytest -m fast: the contributors' subset

TINY = splits.Split("tiny", splits.TEST.windows[:2])  # January and February 2022, 64 launches


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Two synthetic 2022 windows in the test records' form (240 h, 6-hourly, 18 levels), with a transfer_eval manifest"""
    folder = tmp_path_factory.mktemp("records")
    segments = []
    for i, window in enumerate(TINY.windows):
        wind = bg.synthetic(seed=i, hours=splits.WINDOW_HOURS, step_hours=splits.STEP_HOURS, levels=18, lat=(-30.0, 30.0), resolution_deg=10.0)
        bg.save(str(folder / window.file), wind, start_time=window.start.isoformat())
        hours = np.asarray(wind.truth.hours, float)
        segments.append({"file": window.file, "start_time": window.start.isoformat(), "year": 2022, "month": window.start.month,
                         "launch_seeds": list(window.seeds), "start_hours": [records.start_hours(s, 48.0, hours) for s in window.seeds]})
    manifest = {"source": "synthetic", "grid_deg": 10.0, "step_hours": splits.STEP_HOURS,
                "altitude_km": np.asarray(wind.truth.altitude_km).tolist(), "segments": segments}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return folder


def test_splits_are_the_launches_the_records_were_built_with():
    assert len(splits.TEST.seeds) == 384 and splits.TEST.seeds == list(range(384))
    assert len(splits.VALID.seeds) == 128 and splits.VALID.seeds == list(range(200_000, 200_128))
    for split, name in ((splits.TEST, "era5_test_coarse"), (splits.VALID, "era5_val")):
        built = list(tr.entries(name))
        assert [w.file for w in split.windows] == [e["file"] for e in built]
        assert [w.start.isoformat() for w in split.windows] == [e["start_time"] for e in built]
        assert [list(w.seeds) for w in split.windows] == [e["launch_seeds"] for e in built]
    assert [w.seeds for w in splits.TEST.windows] == [tuple(te.month_seeds(m)) for m in range(1, 13)]


def test_saved_wind_loads_back_unchanged(tmp_path):
    wind = bg.synthetic(hours=48, levels=4, resolution_deg=10.0)
    bg.save(str(tmp_path / "w.npz"), wind)
    back = bg.load(str(tmp_path / "w.npz"))
    for a, b in zip(jax.tree.leaves(wind), jax.tree.leaves(back)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_station_policy_scores_equal_the_paper_evaluator(folder, tmp_path):
    params = qrdqn.init_params(jax.random.key(0), station_env.obs_size(18), SETUP_C)
    np.savez(tmp_path / "p.npz", **{f"{i}_{j}": np.asarray(x) for i, layer in enumerate(params) for j, x in enumerate(layer)})
    te.run(str(folder / "manifest.json"), {"p": str(tmp_path / "p.npz")}, str(tmp_path / "rows.jsonl"), coast=True, log=lambda m: None)
    rows = [json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines()]
    paper = {(r["policy"], r["launch_seed"]): r["twr50"] for r in rows}
    task = bg.task("station_keeping")
    mine = bg.evaluate_split(task, lambda obs: qrdqn.act(params, obs, SETUP_C), TINY, records=folder)
    named = bg.evaluate_split(task, "qrdqn", TINY, records=folder, params=params, qr_config=SETUP_C)
    drift = bg.evaluate_split(task, "drift", TINY, records=folder)
    assert mine["seed"].tolist() == list(range(64))
    np.testing.assert_array_equal(mine["score"], [paper["p", s] for s in mine["seed"]])
    np.testing.assert_array_equal(named["score"], mine["score"])
    np.testing.assert_array_equal(drift["score"], [paper["coast", s] for s in drift["seed"]])


def test_qrdqn_scores_equal_the_simulators_own_evaluation():
    wind = bg.synthetic(seed=2, hours=240, step_hours=6, levels=18, lat=(-30.0, 30.0), resolution_deg=10.0)
    task = bg.task("station_keeping")
    params = qrdqn.init_params(jax.random.key(3), station_env.obs_size(18), SETUP_C)
    config = StationEnv.build(task, wind).config
    assert config.sigma == FORECAST_SIGMA_MS == 3.2
    want = qrdqn.evaluate(params, SETUP_C, config, wind.truth, wind.earlier, missions_for(task, wind, range(3)))
    got = bg.evaluate(task, wind, "qrdqn", seeds=range(3), params=params, qr_config=SETUP_C)["score"]
    np.testing.assert_allclose(got, np.asarray(want, float), rtol=0, atol=1e-7)  # float32 mean against whole steps


@pytest.mark.parametrize("name", ["area_coverage", "targeted_observation"])
def test_fleet_policies_are_scored_as_the_paper_evaluator(name):
    wind = bg.synthetic(seed=3, hours=120, step_hours=6, levels=18, resolution_deg=10.0, lat=(-30.0, 30.0))
    task = bg.task(name)
    launches, drawn = missions.draw_launches(task, wind, [0, 1])
    hours = task.step_hours * np.arange(1, task.samples + 1)

    def paper(lat, lon):  # transfer_fleet_eval: the flown tracks, scored in float64
        return [missions.score(task.task, task.cfg, d, {"lat": np.asarray(lat[i], float), "lon": np.asarray(lon[i], float), "hours": hours})
                [missions.HEADLINE[task.task]] for i, d in enumerate(drawn)]

    params = rl.init_params(jax.random.key(1), missions.make_env(task).obs_size(18), FLEET_RL)
    _, lat, lon = missions.make_evaluate(task)(params, wind.truth, wind.earlier, launches)
    np.testing.assert_array_equal(bg.evaluate(task, wind, "ppo", seeds=[0, 1], params=params)["score"], paper(lat, lon))
    up = bg.evaluate(task, wind, lambda obs: jnp.ones(obs.shape[0]), seeds=[0, 1])["score"]
    _, lat, lon = missions.make_evaluate(task)({**params, "pi": [*params["pi"][:-1], {"w": params["pi"][-1]["w"] * 0, "b": params["pi"][-1]["b"] * 0 + 1e3}]},
                                               wind.truth, wind.earlier, launches)
    np.testing.assert_allclose(up, paper(lat, lon), atol=1e-12)  # tanh(1e3) is the full climb rate
    still = bg.evaluate(task, wind, lambda obs: jnp.zeros(obs.shape[0]), seeds=[0, 1])["score"]
    np.testing.assert_array_equal(still, bg.evaluate(task, wind, "drift", seeds=[0, 1])["score"])


def test_task_names_and_settings():
    assert isinstance(bg.task("station_keeping"), Task)
    area = bg.task("area_coverage", n_balloons=2)
    assert isinstance(area, Mission) and area.task == "area" and area.cfg.n_balloons == 2
    assert bg.task("targeted_observation").task == "targets"
    assert len(bg.station_features(18)) == station_env.obs_size(18)
    with pytest.raises(ValueError, match="no setting 'nonsense'"):
        bg.task("area_coverage", nonsense=1)
    assert dataclasses.asdict(bg.task("area_coverage").cfg) == dataclasses.asdict(missions.FleetConfig())


def test_gym_flies_a_chosen_launch_as_evaluate_does():
    import gymnasium as gym

    wind = bg.synthetic(seed=2, hours=240, step_hours=6, levels=18, lat=(-30.0, 30.0), resolution_deg=10.0)
    env = gym.make("BalloonGym/StationKeeping-v0", wind=wind)
    for launch in (5, 6):
        env.reset(options={"launch": launch})
        done = False
        while not done:
            _, _, terminated, truncated, info = env.step(bg.STAY)
            done = terminated or truncated
        assert info["score"] == pytest.approx(bg.evaluate(bg.task("station_keeping"), wind, "drift", seeds=[launch])["score"][0], abs=1e-6)
