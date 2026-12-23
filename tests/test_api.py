"""The interface: splits by name in gym.make, one time step option for every task, fleet station keeping, and the
vector environment."""

from pathlib import Path

import gymnasium as gym
import jax.numpy as jnp
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import balloongym  # noqa: F401
from balloongym import benchmark, gym_env, records
from balloongym import wind as winds
from balloongym.env import FleetEnv, StationFleetEnv, draw_mission_for, station_config
from balloongym.sim import fleet, rl, station_env
from balloongym.sim.cells import keys
from balloongym.sim.dynamics import State
from balloongym.tasks import make_task


@pytest.fixture(scope="module")
def wind():
    return winds.synthetic(seed=1, resolution_deg=5.0, levels=6)


# --- splits by name ----------------------------------------------------------------------------------------------


def _save(w: winds.Wind, path) -> None:
    t = w.truth
    np.savez(path, u=np.asarray(t.uv[..., :-1, 0]), v=np.asarray(t.uv[..., :-1, 1]), hours=np.asarray(t.hours),
             altitude_km=np.asarray(t.altitude_km), latitude=np.asarray(t.lat), longitude=np.asarray(t.lon[:-1]))


def test_gym_make_takes_a_split_by_name(wind, tmp_path, monkeypatch):
    monkeypatch.setenv("BALLOONGYM_RECORDS", str(tmp_path))
    _save(wind, tmp_path / "era5_global_2022-07_l6_3h.npz")
    _save(wind, tmp_path / "era5_global_jul2021.npz")
    env = gym.make("BalloonGym/Reach-v0", wind="test", task_kwargs={"distance_km": 1000.0}).unwrapped
    assert env.task.starts == "spread" and np.allclose(env.wind.truth.uv, wind.truth.uv, atol=1e-5)
    sweep = gym.make("BalloonGym/Reach-v0", wind="sweep", task_kwargs={"distance_km": 1000.0}).unwrapped
    assert sweep.task.starts == "zero"  # the sweeps' records fly every launch at hour 0
    with pytest.raises(SystemExit):
        gym.make("BalloonGym/StationKeeping-v0", wind="test")  # no tropical record there


def test_any_months_by_name(wind, tmp_path, monkeypatch):
    assert records.months("2020-11:2021-02") == ["2020-11", "2020-12", "2021-01", "2021-02"]
    assert records.months("train,2022-01,train") == ["2021-07", "2022-01"]
    assert records.months("synthetic") is None and records.months("x.npz") is None
    with pytest.raises(ValueError):
        records.months("2021-05:2021-02")
    assert records.day_of_year("2021-03") == 59.0  # 00 UTC on Feb 28
    monkeypatch.setenv("BALLOONGYM_RECORDS", str(tmp_path))
    for month in ("2020-06", "2020-07"):
        _save(wind, tmp_path / f"era5_global_{month}_l6_3h.npz")
    one = gym.make("BalloonGym/Reach-v0", wind="2020-06", task_kwargs={"distance_km": 1000.0}).unwrapped
    assert one.task.starts == "spread"
    both = gym.make("BalloonGym/Reach-v0", wind="2020-06:2020-07", task_kwargs={"distance_km": 1000.0}).unwrapped
    assert both.source.rotates
    with pytest.raises(SystemExit):
        gym.make("BalloonGym/Reach-v0", wind="2020-06:2020-08")  # August was never built


def test_a_missing_record_comes_from_the_hub(wind, tmp_path, monkeypatch):
    import sys
    import types

    monkeypatch.setenv("BALLOONGYM_RECORDS", str(tmp_path / "records"))
    monkeypatch.delenv("BALLOONGYM_HUB", raising=False)
    monkeypatch.setattr(records, "HUB", "")
    with pytest.raises(SystemExit, match="no hub set"):
        records.need("reach", "2020-06")
    hub = tmp_path / "hub"
    hub.mkdir()
    gym_env._cached_wind.cache_clear()  # a name is loaded once a process; another test may have loaded 2020-06
    _save(wind, hub / "era5_global_2020-06_l6_3h.npz")
    asked = []

    class EntryNotFoundError(Exception):
        pass

    def download(repo, name, repo_type, revision, local_dir):
        asked.append((repo, name, repo_type, revision))
        if not (hub / name).exists():
            raise EntryNotFoundError(name)
        (Path(local_dir) / name).write_bytes((hub / name).read_bytes())

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=download))
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", types.SimpleNamespace(EntryNotFoundError=EntryNotFoundError))
    monkeypatch.setenv("BALLOONGYM_HUB", "someone/balloongym-records")
    monkeypatch.setenv("BALLOONGYM_HUB_REVISION", "v1")
    env = gym.make("BalloonGym/Reach-v0", wind="2020-06", task_kwargs={"distance_km": 1000.0}).unwrapped
    assert env.task.starts == "spread"
    assert asked == [("someone/balloongym-records", "era5_global_2020-06_l6_3h.npz", "dataset", "v1")]
    assert (tmp_path / "records" / "era5_global_2020-06_l6_3h.npz").exists()
    with pytest.raises(SystemExit, match="not on the hub"):
        records.need("reach", "2020-07")


# --- one time step option ----------------------------------------------------------------------------------------


def test_step_minutes_keeps_hours_and_rates():
    for name in ("station_keeping", "reach"):
        base, hourly = make_task(name), make_task(name, step_minutes=60)
        assert hourly.episode_hours == base.episode_hours
        assert hourly.balloon.climb_cap_km / hourly.balloon.step_hours == pytest.approx(base.balloon.climb_cap_km / base.balloon.step_hours)
        assert hourly.planner.horizon * hourly.balloon.step_hours == pytest.approx(base.planner.horizon * base.balloon.step_hours)
    assert make_task("reach", step_minutes=60).planner.replan_every == 3  # still every 3 h
    assert make_task("station_keeping", step_minutes=60).planner.replan_every == 1  # 72 min rounds to every step
    for name, bad in (("station_keeping", 180), ("reach", 3), ("reach", 7)):
        with pytest.raises(ValueError):
            make_task(name, step_minutes=bad)


def test_the_default_station_task_is_unchanged(wind):
    """At 3 min the station config is station_env's defaults, as before step_minutes existed"""
    c = station_config(make_task("station_keeping"), wind)
    assert (c.thin, c.memory, c.n_moves) == (6, 48, 960)
    c = station_config(make_task("station_keeping", step_minutes=60), wind)
    assert (c.thin, c.n_moves) == (1, 48) and c.memory == 14  # a reading an hour, the latest 14 h


@pytest.mark.parametrize("name", ["reach", "max_distance"])
def test_an_hourly_fleet_env_is_the_simulators_hourly_flight(wind, name):
    task = make_task(name, step_minutes=60, distance_km=1000.0, n_moves=20)
    env = FleetEnv(task)
    mission = draw_mission_for(task, wind.truth, 3)
    _, k_noise, k_fly = keys(3)
    obs, s = env.reset_to(wind.truth, mission, rl.noise_from_key(task.belief, k_noise))
    total = 0.0
    for _ in range(task.n_moves):
        obs, s, r, *_ = env.step(wind.truth, s, jnp.zeros(1))
        total += float(r)
    flown = fleet.fly(task.balloon, fleet.coast(mission), wind.truth, mission, task.objective, task.n_moves, k_fly, task.radius_km)
    assert total == pytest.approx(-float(flown.cost_km) / 1000.0, rel=1e-4, abs=1e-3)


def test_every_task_runs_at_one_shared_step(wind):
    for name in ("station_keeping", "reach", "max_distance", "waypoints"):
        env = gym.make(f"BalloonGym/{balloongym.ENV_IDS[name]}-v0", wind=wind, step_minutes=60,
                       task_kwargs={"distance_km": 1000.0} if name != "station_keeping" else None)
        env.reset(seed=0)
        n, done = 0, False
        while not done:
            _, _, term, trunc, _ = env.step(env.action_space.sample())
            done, n = term or trunc, n + 1
        assert n <= env.unwrapped.task.n_moves


# --- fleet station keeping ---------------------------------------------------------------------------------------


def test_fleet_station_keeping_scores_as_the_simulator_does(wind):
    """Coast through the env: its score is fleet.fly's covered fraction for the same launch"""
    task = make_task("station_keeping", n_balloons=3, step_minutes=15, n_moves=48)
    env = StationFleetEnv.build(task, wind)
    mission = draw_mission_for(task, wind.truth, 2)
    obs, s = env.reset_to(wind, mission)
    assert obs.shape == (3, env.obs_size(wind.truth.altitude_km.size))
    for _ in range(task.n_moves):
        obs, s, r, term, trunc, info = env.step(wind, s, jnp.full(3, station_env.STAY))
    flown = fleet.fly(task.balloon, fleet.coast(mission), wind.truth, mission, "station", task.n_moves, keys(2)[2], task.radius_km)
    assert float(info["score"]) == pytest.approx(float(flown.covered_fraction), abs=1e-6)
    assert bool(trunc) and int(s.count) == 3 * len(range(0, task.n_moves, env.config.thin))


def test_a_fleet_of_one_sees_what_station_env_shows_one_balloon(wind):
    task = make_task("station_keeping")
    mission = draw_mission_for(task, wind.truth, 4)
    config = station_config(task, wind)
    fleet_obs, _ = StationFleetEnv(task, config).reset_to(wind, mission)
    one = station_env.reset(config, State(*(f[0] for f in mission.starts)), mission.targets_lat[0], mission.targets_lon[0])
    assert np.allclose(fleet_obs[0, :-2], station_env.observe(config, wind.earlier, one), atol=1e-5)
    assert np.allclose(fleet_obs[0, -2:], [1e6 / (1e6 + 250.0), 0.0])


def test_fleet_station_keeping_through_gymnasium_and_the_benchmark(wind):
    env = gym.make("BalloonGym/StationKeepingFleet-v0", wind=wind, step_minutes=30, task_kwargs={"n_moves": 20})
    check_env(env.unwrapped, skip_render_check=True)
    assert env.action_space == gym.spaces.MultiDiscrete([3] * 4)
    task = make_task("station_keeping", n_balloons=2, step_minutes=30, n_moves=20)
    out = benchmark.evaluate(task, wind, "mpc", seeds=[0])
    assert 0.0 <= out["value"][0] <= 1.0


# --- the vector environment --------------------------------------------------------------------------------------


@pytest.mark.parametrize("env_id,kwargs", [("BalloonGym/Reach-v0", {"task_kwargs": {"distance_km": 1000.0, "n_moves": 3}}),
                                           ("BalloonGym/StationKeeping-v0", {"step_minutes": 30, "task_kwargs": {"n_moves": 3}}),
                                           ("BalloonGym/StationKeepingFleet-v0", {"step_minutes": 30, "task_kwargs": {"n_moves": 3}}),
                                           ("BalloonGym/WaypointsFleet-v0", {"action": "discrete", "task_kwargs": {"distance_km": 1000.0, "n_moves": 3}})])
def test_vector_env_steps_a_batch_and_autoresets(wind, env_id, kwargs):
    envs = gym.make_vec(env_id, num_envs=5, vectorization_mode="vector_entry_point", wind=wind, **kwargs)
    obs, _ = envs.reset(seed=0)
    assert obs.shape == envs.observation_space.shape and envs.observation_space.contains(obs)
    for _ in range(3):
        obs, reward, term, trunc, info = envs.step(envs.action_space.sample())
    assert (term | trunc).all()  # every episode is 3 steps, or shorter if it finished
    obs, reward, term, trunc, info = envs.step(envs.action_space.sample())  # next-step autoreset
    assert not (term | trunc).any() and np.all(reward == 0.0) and envs.observation_space.contains(obs)
    obs, reward, *_ = envs.step(envs.action_space.sample())
    assert np.isfinite(reward).all() and envs.observation_space.contains(obs)
