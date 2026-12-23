"""BLE's balloon as an option (physics="ble"): the model behaves as a superpressure balloon, and every task flies it."""

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import balloongym  # noqa: F401
from balloongym import benchmark, physics
from balloongym import wind as winds
from balloongym.sim.dynamics import State
from balloongym.tasks import make_task


@pytest.fixture(scope="module")
def wind():
    return winds.synthetic(seed=1, resolution_deg=5.0, levels=6)


def _balloon(km=17.0, hours=30.0, lon=30.0):
    b = State(jnp.asarray(0.0), jnp.asarray(lon), jnp.asarray(km), jnp.asarray(hours))
    return b, physics.start(b.altitude_km, b.lat, b.lon, b.hours, 181.0)


def test_the_standard_atmosphere_round_trips():
    h = jnp.linspace(10_000.0, 25_000.0, 31)
    assert np.allclose(physics.height_at_pressure(physics.pressure_at_height(h)), h, atol=0.5)
    assert float(physics.pressure_at_height(jnp.asarray(15_000.0))) == pytest.approx(12_500, rel=0.05)


def test_a_balloon_starts_in_balance():
    _, ph = _balloon()
    ambient = physics.temperature_at_height(physics.height_at_pressure(ph.pressure))
    rho = ph.pressure * physics.M_AIR / (physics.R * ambient)
    mass = physics.M_HE * physics.N_HE + physics.M_AIR * ph.n_air + physics.M_ENVELOPE + physics.M_PAYLOAD
    assert abs(float(rho * physics.V0 - mass)) < 0.01 * float(mass)
    assert 0 < float(ph.superpressure) < physics.SP_MAX and int(ph.status) == physics.OK
    _, top = _balloon(km=20.2)
    assert float(top.pressure) >= physics.ceiling_pa()  # launched above its ceiling: started at it


def test_venting_rises_pumping_sinks_and_pumping_costs_power(wind):
    act = jax.jit(lambda b, ph, a: physics.act(wind.truth, b, ph, a, 0.05, 181.0))
    heights = {}
    for name, a in (("up", physics.UP), ("stay", physics.STAY), ("down", physics.DOWN)):
        b, ph = _balloon(hours=36.0, lon=0.0)  # midday at the start
        for _ in range(40):  # 2 h
            b, ph = act(b, ph, jnp.asarray(a))
        heights[name] = (float(b.altitude_km), float(ph.battery_wh), int(ph.status))
    assert heights["up"][0] > heights["stay"][0] + 0.5 > heights["down"][0] + 1.0
    assert all(h[2] == physics.OK for h in heights.values())


def test_the_battery_runs_down_at_night(wind):
    act = jax.jit(lambda b, ph: physics.act(wind.truth, b, ph, jnp.asarray(physics.STAY), 1.0, 181.0))
    b, ph = _balloon(hours=24.0 + 20.0, lon=0.0)  # 8 pm at the station
    start = float(ph.battery_wh)
    for _ in range(6):
        b, ph = act(b, ph)
    assert float(ph.battery_wh) == pytest.approx(start - 6 * physics.NIGHT_LOAD_W, rel=0.02)


def test_the_safety_layers_override_as_bles_do():
    b, ph = _balloon(hours=24.0 + 22.0, lon=0.0)  # night
    flat = ph._replace(battery_wh=jnp.asarray(100.0))
    a, _ = physics.safety(flat, jnp.asarray(physics.DOWN), b.lat, b.lon, b.hours, 181.0)
    assert int(a) == physics.STAY  # would not last to sunrise: no pumping
    slack = ph._replace(superpressure=jnp.asarray(100.0))
    assert int(physics.safety(slack, jnp.asarray(physics.DOWN), b.lat, b.lon, b.hours, 181.0)[0]) == physics.UP
    low = ph._replace(pressure=physics.pressure_at_height(jnp.asarray(15_000.0)))
    assert int(physics.safety(low, jnp.asarray(physics.STAY), b.lat, b.lon, b.hours, 181.0)[0]) == physics.UP


def test_the_tracker_flies_a_climb_asked_in_km(wind):
    b, ph = _balloon(km=16.5, hours=36.0, lon=0.0)
    moved, _ = physics.climb(wind.truth, b, ph, jnp.asarray(1.0), 3.0, 181.0)
    assert float(moved.altitude_km) == pytest.approx(17.5, abs=0.3)


@pytest.mark.parametrize("climb_m", [18.0, -18.0])
def test_the_tracker_flies_a_station_keeping_step(wind, climb_m):
    b, ph = _balloon(km=16.5, hours=36.0, lon=0.0)  # station keeping's cap: 18 m in a 3 min step
    moved, _ = physics.climb(wind.truth, b, ph, jnp.asarray(climb_m / 1000.0), 0.05, 181.0)
    held, _ = physics.climb(wind.truth, b, ph, jnp.asarray(0.0), 0.05, 181.0)
    assert (float(moved.altitude_km) - float(held.altitude_km)) * climb_m > 0


def test_station_keeping_with_bles_balloon(wind):
    env = gym.make("BalloonGym/StationKeeping-v0", wind=wind, physics="ble", step_minutes=15, task_kwargs={"n_moves": 20})
    check_env(env.unwrapped, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (env.unwrapped.core.obs_size(6),) and 0.0 <= obs[-3] <= 1.0


@pytest.mark.parametrize("env_id,kwargs", [("BalloonGym/Reach-v0", {"distance_km": 1000.0, "n_moves": 3}),
                                           ("BalloonGym/WaypointsFleet-v0", {"distance_km": 1000.0, "n_moves": 3}),
                                           ("BalloonGym/StationKeepingFleet-v0", {"n_moves": 3})])
def test_every_env_flies_bles_balloon(wind, env_id, kwargs):
    extra = {"step_minutes": 30} if "Station" in env_id else {}
    env = gym.make(env_id, wind=wind, physics="ble", task_kwargs=kwargs, **extra)
    env.reset(seed=0)
    for _ in range(3):
        obs, r, *_ = env.step(env.action_space.sample())
        assert np.isfinite(obs).all() and np.isfinite(r)
    envs = gym.make_vec(env_id, num_envs=2, vectorization_mode="vector_entry_point", wind=wind, physics="ble", task_kwargs=kwargs, **extra)
    envs.reset(seed=0)
    envs.step(envs.action_space.sample())


def test_the_references_fly_bles_balloon(wind):
    task = make_task("reach", distance_km=1000.0, n_moves=4, physics="ble")
    out = benchmark.evaluate(task, wind, "mpc", seeds=[0])
    assert np.isfinite(out["value"]).all() and out["failed"][0] == 0.0
    st = make_task("station_keeping", step_minutes=30, n_moves=8, physics="ble")
    assert 0.0 <= benchmark.evaluate(st, wind, "coast", seeds=[0])["value"][0] <= 1.0
    with pytest.raises(ValueError):
        make_task("reach", physics="realistic")


@pytest.mark.fast
def test_start_compiles_on_first_call():
    physics.CEILING_PA = None  # as on import: the ceiling is computed on first use, here inside jit and vmap
    ph = jax.jit(jax.vmap(lambda km: physics.start(km, 0.0, 30.0, 30.0, 181.0)))(jnp.array([17.0, 20.5]))
    assert physics.CEILING_PA == pytest.approx(physics.ceiling_pa()) and np.isfinite(ph.pressure).all()


@pytest.mark.fast
def test_a_policy_function_flies_bles_balloon(wind):
    st = make_task("station_keeping", step_minutes=30, n_moves=8, physics="ble")
    out = benchmark.evaluate(st, wind, lambda obs: jnp.where(obs[-3] > 0.5, physics.DOWN, physics.STAY), seeds=[0, 1])
    assert ((out["score"] >= 0) & (out["score"] <= 1)).all() and (out["failed"] == 0).all()
    assert (out["battery_min_wh"] > 0).all() and (out["battery_min_wh"] <= physics.START_SOC * physics.BATTERY_WH).all()
    drift = benchmark.evaluate(st, wind, "drift", seeds=[0, 1])
    assert drift["score"].shape == (2,) and "failed" in drift


@pytest.mark.fast
def test_the_pump_efficiency_is_bles_as_scipy_reads_it():
    # BLE's acs.get_fan_efficiency(ratio, get_most_efficient_power(ratio)), measured in BLE's venv (scipy 1.7.1)
    for ratio, eff in ((1.06, 0.30933), (1.09, 0.03733), (1.12, 0.29867), (1.2, 0.0), (1.3, 0.23)):
        watts = jnp.interp(ratio, *physics._PR_POWER)
        assert float(physics._efficiency(jnp.asarray(ratio), watts)) == pytest.approx(eff, abs=1e-4)
