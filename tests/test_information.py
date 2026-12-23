"""The fleet missions' information settings (Mission.sharing, latency_hours, measure_minutes, forecast and
wind.with_forecast): the defaults reproduce recorded flights, permissions are enforced before any policy input,
the measurement cadence, and the physical wind held fixed while the forecast changes. Small synthetic winds."""

import dataclasses
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from balloongym import missions as ms
from balloongym import wind as winds
from balloongym.sim import rl
from balloongym.train import FLEET_RL

RECORDED = json.loads((Path(__file__).parent / "information_golden.json").read_text())
END_DEG = 1e-4  # degrees, about 10 m: float32 rounding over an episode differs that much between platforms


@pytest.fixture(scope="module")
def wind():
    return winds.synthetic(seed=3, hours=120, step_hours=6, levels=18, resolution_deg=10.0, lat=(-30.0, 30.0))


def climbing(m: ms.Mission, seed: int = 1):
    """A random fleet PPO policy scaled so it climbs and sinks"""
    params = rl.init_params(jax.random.key(seed), ms.make_env(m).obs_size(18), FLEET_RL)
    params["pi"][-1]["w"] = params["pi"][-1]["w"] * 300.0
    return params


def episode(m: ms.Mission, wind, launch, params, steps=10, forecast=None):
    """Observations (steps + 1, N, F), rewards and the final state of `steps` decisions by params' mean action"""
    env, forecast = ms.make_env(m), wind.earlier if forecast is None else forecast
    obs, s = env.reset(wind.truth, forecast, launch)
    seen, rewards = [np.asarray(obs)], []
    for _ in range(steps):
        rate = ms.ppo_rates(m, params, obs, s.balloons.altitude_km, forecast.altitude_km)
        obs, s, reward, _ = env.advance(wind.truth, forecast, launch, s, rate)
        seen.append(np.asarray(obs))
        rewards.append(float(reward))
    return np.stack(seen), np.array(rewards), s


# --- defaults --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("task", ms.TASKS)
def test_the_default_settings_reproduce_the_recorded_flights(task, wind):
    for features in ("base", "drift"):
        m = ms.Mission(task, features=features)
        launches, _ = ms.draw_launches(m, wind, [0, 1])
        params = climbing(m)
        values, lat, _ = ms.make_evaluate(m)(params, wind.truth, wind.earlier, launches)
        key = f"{task}_{features}"
        for name, want in RECORDED.items():
            if name.startswith(f"{key}_v_"):
                np.testing.assert_allclose(np.asarray(values[name[len(key) + 3:]], float), want, rtol=1e-6, atol=1e-7, err_msg=name)
        np.testing.assert_allclose(np.asarray(lat)[:, -1], RECORDED[f"{key}_lat_last"], rtol=1e-6, atol=END_DEG)
        obs, rewards, _ = episode(m, wind, ms.take(launches, 1), params)
        np.testing.assert_allclose(rewards, RECORDED[f"{key}_rew"], rtol=1e-6, atol=1e-7)
        if features == "base":
            np.testing.assert_allclose(obs[[0, 5, 10]], RECORDED[f"{key}_obs"], rtol=1e-6, atol=1e-5)
    cfg = ms.FleetConfig(episode_hours=12.0)
    for controller in ms.CONTROLLERS:
        flight = ms.fly(task, controller, cfg, wind, ms.draw(4, cfg, wind))
        np.testing.assert_allclose(flight["lat"][-1], RECORDED[f"fly_{task}_{controller}_lat_last"], rtol=1e-6, atol=END_DEG)
        np.testing.assert_allclose(flight["lon"][-1], RECORDED[f"fly_{task}_{controller}_lon_last"], rtol=1e-6, atol=END_DEG)


def test_the_settings_are_validated():
    for bad in ({"sharing": "all"}, {"forecast": "persistence"}, {"latency_hours": -1.0}, {"latency_hours": 1.0, "sharing": "own"},
                {"measure_minutes": 10.0}, {"measure_minutes": 0.0}, {"measure_minutes": 1.5}):
        with pytest.raises(ValueError):
            ms.Mission("area", **bad).check()
    for good in ({"sharing": "own"}, {"sharing": "none"}, {"latency_hours": 2.0}, {"measure_minutes": 3.0}, {"measure_minutes": 180.0},
                 {"forecast": "truth"}):
        ms.Mission("area", **good).check()


# --- communication ---------------------------------------------------------------------------------------------


def inject(s, balloon: int, residual=(30.0, -20.0)):
    """s with balloon's latest reading in the buffer replaced by a large residual"""
    slot = int(np.flatnonzero(np.asarray(s.source) == balloon)[-1])
    return s._replace(residual=s.residual.at[slot].set(jnp.array(residual, jnp.float32)))


def after_one_decision(m, wind, launch, s):
    env = ms.make_env(m)
    obs, s, reward, track = env.advance(wind.truth, wind.earlier, launch, s, jnp.zeros(m.cfg.n_balloons))
    return np.asarray(obs), s, float(reward), np.asarray(track[0])


def belief(m, obs):
    """The belief's columns (mean and sd) of each balloon's observation"""
    start = 5 + 2 * (m.cfg.n_balloons - 1)
    return obs[:, start: start + 3 * 18]


def test_a_reading_injected_at_one_balloon_reaches_the_others_only_when_shared(wind):
    launches, _ = ms.draw_launches(ms.Mission("area"), wind, [0])
    launch = ms.take(launches, 0)
    seen = {}
    for sharing in ms.SHARING:
        m = ms.Mission("area", sharing=sharing)
        _, s = ms.make_env(m).reset(wind.truth, wind.earlier, launch)
        plain, _s_plain, r_plain, track_plain = after_one_decision(m, wind, launch, s)
        injected, _s_inj, r_inj, track_inj = after_one_decision(m, wind, launch, inject(s, 0))
        changed = np.abs(belief(m, injected) - belief(m, plain)).max(axis=1) > 1e-4  # (N,) whose belief moved
        seen[sharing] = changed
        assert r_plain == r_inj and np.array_equal(track_plain, track_inj)  # readings never move a balloon
    assert seen["fleet"].all()  # A and every other balloon
    assert seen["own"][0] and not seen["own"][1:].any()  # A only
    assert not seen["none"].any()  # nobody: forecast only


def test_sharing_changes_only_what_balloons_know(wind):
    """The same launches flown by drift under each sharing setting fly identically; an observation-driven policy
    differs only through its observations"""
    launches, _ = ms.draw_launches(ms.Mission("targets"), wind, [2, 3])
    flown = {}
    for sharing in ms.SHARING:
        m = ms.Mission("targets", sharing=sharing)
        values, lat, lon = ms.make_evaluate(m)(None, wind.truth, wind.earlier, launches)
        flown[sharing] = (np.asarray(values["visit_fraction"]), np.asarray(lat), np.asarray(lon))
        obs, _, _ = episode(m, wind, ms.take(launches, 0), None, steps=3)
        flown[sharing] += (obs,)
    for sharing in ("own", "none"):
        for a, b in zip(flown["fleet"][:3], flown[sharing][:3]):
            np.testing.assert_array_equal(a, b)
        assert not np.array_equal(flown["fleet"][3], flown[sharing][3])


def test_one_balloon_alone_sees_the_same_under_every_sharing_but_none(wind):
    cfg = ms.FleetConfig(n_balloons=1)
    launches, _ = ms.draw_launches(ms.Mission("area", cfg=cfg), wind, [4])
    launch = ms.take(launches, 0)
    params = climbing(ms.Mission("area", cfg=cfg))
    fleet, _, _ = episode(ms.Mission("area", cfg=cfg), wind, launch, params, steps=4)
    own, _, _ = episode(ms.Mission("area", cfg=cfg, sharing="own"), wind, launch, params, steps=4)
    np.testing.assert_array_equal(fleet, own)
    none, _, _ = episode(ms.Mission("area", cfg=cfg, sharing="none"), wind, launch, params, steps=4)
    assert not np.array_equal(fleet, none)


def test_latency_delays_other_balloons_readings_but_not_a_balloons_own(wind):
    launches, _ = ms.draw_launches(ms.Mission("area"), wind, [0])
    launch = ms.take(launches, 0)
    m = ms.Mission("area", latency_hours=2.0)
    env = ms.make_env(m)
    _, s = env.reset(wind.truth, wind.earlier, launch)
    plain, injected = s, inject(s, 0)
    moved = []
    for _ in range(3):
        a, plain, _, _ = after_one_decision(m, wind, launch, plain)
        b, injected, _, _ = after_one_decision(m, wind, launch, injected)
        moved.append(np.abs(belief(m, a) - belief(m, b)).max(axis=1) > 1e-4)
    assert moved[0][0] and not moved[0][1:].any()  # 1 h after the reading only A has it
    assert moved[1].all() and moved[2].all()  # from 2 h every balloon has it


# --- measurement cadence ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("task", ms.TASKS)
def test_measuring_once_per_decision_is_the_default(task, wind):
    base, cadence = ms.Mission(task), ms.Mission(task, measure_minutes=60.0)
    launches, _ = ms.draw_launches(base, wind, [1])
    params = climbing(base)
    a, ra, sa = episode(base, wind, ms.take(launches, 0), params, steps=6)
    b, rb, sb = episode(cadence, wind, ms.take(launches, 0), params, steps=6)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ra, rb)
    np.testing.assert_array_equal(np.asarray(sa.residual), np.asarray(sb.residual))


@pytest.mark.parametrize("minutes", [15.0, 120.0, 45.0])
def test_readings_are_taken_on_the_cadence_along_the_flown_track(minutes, wind):
    m = ms.Mission("area", measure_minutes=minutes, memory=400)
    n = m.cfg.n_balloons
    launches, _ = ms.draw_launches(m, wind, [0])
    launch = ms.take(launches, 0)
    _, _, s = episode(m, wind, launch, climbing(m), steps=6)
    flown_minutes = 6 * m.cfg.decide_minutes
    readings = 1 + int(flown_minutes // minutes)  # at launch, then on the cadence
    assert int(s.count) == n * readings
    t0 = float(launch.start.hours[0])
    hours = np.sort(np.asarray(s.hours)[: int(s.count)]) - t0
    want = np.repeat(np.arange(readings) * minutes / 60.0, n)
    np.testing.assert_allclose(hours, want, atol=2e-3)
    assert set(np.asarray(s.source)[: int(s.count)].tolist()) == set(range(n))


# --- forecast --------------------------------------------------------------------------------------------------


def test_the_forecast_never_enters_what_a_balloon_without_readings_sees(wind):
    """With sharing "none" the observation depends on the forecast and the positions, not on the true wind: a
    different truth at launch gives the same first observation; with readings it does not"""
    other = winds.synthetic(seed=8, hours=120, step_hours=6, levels=18, resolution_deg=10.0, lat=(-30.0, 30.0))
    launches, _ = ms.draw_launches(ms.Mission("area"), wind, [0])
    launch = ms.take(launches, 0)
    for sharing, same in (("none", True), ("own", False), ("fleet", False)):
        env = ms.make_env(ms.Mission("area", sharing=sharing))
        a, _ = env.reset(wind.truth, wind.earlier, launch)
        b, _ = env.reset(other.truth, wind.earlier, launch)
        assert np.array_equal(np.asarray(a), np.asarray(b)) == same, sharing


@pytest.mark.parametrize("controller", ["steer", "drift", "ppo"])
def test_the_forecast_is_swapped_with_the_physical_wind_held(controller, wind):
    seeds = [0, 1]
    truth = ms.Mission("targets", forecast="truth", cfg=ms.FleetConfig(episode_hours=12.0))
    given = dataclasses.replace(truth, forecast="given")
    params = climbing(given) if controller == "ppo" else None
    _, a = ms.flights(truth, wind, controller, seeds, params)
    _, b = ms.flights(given, winds.with_forecast(wind, "truth"), controller, seeds, params)
    _, c = ms.flights(given, wind, controller, seeds, params)
    for x, y, z in zip(a, b, c):
        np.testing.assert_array_equal(x["lat"], y["lat"])
        if controller == "drift":
            np.testing.assert_array_equal(x["lat"], z["lat"])  # drift reads no forecast
    if controller != "drift":
        assert any(not np.array_equal(x["lat"], z["lat"]) for x, z in zip(a, c))


def test_with_a_perfect_forecast_every_reading_is_zero(wind):
    m = ms.Mission("area")
    launches, _ = ms.draw_launches(m, wind, [0])
    _, _, s = episode(m, winds.with_forecast(wind, "truth"), ms.take(launches, 0), None, steps=3)
    assert float(jnp.abs(s.residual).max()) == 0.0


def test_a_supplied_forecast_on_its_own_grid_is_checked_and_used(wind):
    t = wind.truth
    coarse = {"u": np.asarray(t.uv[::2, :, ::2, :-1:2, 0]) + 3.0, "v": np.asarray(t.uv[::2, :, ::2, :-1:2, 1]), "hours": np.asarray(t.hours[::2]),
              "altitude_km": np.asarray(t.altitude_km), "latitude": np.asarray(t.lat[::2]), "longitude": np.asarray(t.lon[:-1:2])}
    supplied = winds.with_forecast(wind, coarse)
    assert supplied.truth is wind.truth and supplied.earlier.uv.shape[2] == len(coarse["latitude"])
    np.testing.assert_allclose(np.asarray(supplied.earlier.uv[0, 0, 0, 0]), np.asarray(t.uv[0, 0, 0, 0]) + [3.0, 0.0], atol=1e-5)
    lag = winds.with_forecast(wind, 12.0)
    np.testing.assert_array_equal(np.asarray(lag.earlier.uv[4]), np.asarray(t.uv[2]))  # 6-hourly frames: 12 h is two
    with pytest.raises(ValueError, match="altitude"):
        winds.with_forecast(wind, {**coarse, "u": coarse["u"][:, 1:], "v": coarse["v"][:, 1:], "altitude_km": coarse["altitude_km"][1:]})
    with pytest.raises(ValueError, match="hours"):
        winds.with_forecast(wind, {**coarse, "u": coarse["u"][:-3], "v": coarse["v"][:-3], "hours": coarse["hours"][:-3]})
    with pytest.raises(ValueError, match="latitudes"):
        winds.with_forecast(wind, {**coarse, "u": coarse["u"][:, :, 1:], "v": coarse["v"][:, :, 1:], "latitude": coarse["latitude"][1:]})
    with pytest.raises(ValueError):
        winds.with_forecast(wind, "persistence")
    _, flown = ms.flights(ms.Mission("area", cfg=ms.FleetConfig(episode_hours=12.0)), supplied, "steer", [0])
    assert np.isfinite(flown[0]["lat"]).all()
