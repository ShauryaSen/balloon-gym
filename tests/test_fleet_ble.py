"""The powered superpressure balloon in the fleet missions (physics="powered", stored as "ble"): the
environment's tracker, its energy metrics and energy-aware settings (energy_weight, soc_floor, start_soc), the
drift and steer path's energy, a depleted battery and a sunset. Small synthetic winds, short episodes."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from balloongym import benchmark, make_task, physics
from balloongym import missions as ms
from balloongym import wind as winds
from balloongym.sim import rl
from balloongym.sim.dynamics import State
from balloongym.train import FLEET_RL, train_fleet

BLE = ms.FleetConfig(physics="powered", episode_hours=6.0, period_hours=6.0, open_hours=3.0)


@pytest.fixture(scope="module")
def wind():
    return winds.synthetic(seed=3, hours=120, step_hours=6, levels=18, resolution_deg=10.0, lat=(-30.0, 30.0))


def sinking(obs):
    return -jnp.ones(obs.shape[0])


def holding(obs):
    return jnp.zeros(obs.shape[0])


def evaluate(m, wind, policy, seeds):
    launches, drawn = ms.draw_launches(m, wind, seeds)
    values, lat, lon = ms.make_evaluate(m, ms.policy_rates(policy))(None, wind.truth, wind.earlier, launches)
    return {k: np.asarray(v) for k, v in values.items()}, np.asarray(lat), np.asarray(lon), drawn


def day_when(launch: ms.Launch, wanted) -> float:
    """A day_of_year (181 plus a fraction: the UTC time of day at the record's hour 0) for which wanted(elevations
    (quarter hours over 6 h, balloons)) holds at every balloon's launch position"""
    t0 = float(launch.start.hours[0])
    hours = t0 + 0.25 * np.arange(25)
    lat, lon = np.asarray(launch.start.lat), np.asarray(launch.start.lon)
    for frac in np.arange(0.0, 1.0, 1.0 / 96):
        el, _, _ = physics.sun(lat[None], lon[None], hours[:, None], 181.0 + frac)
        if wanted(np.asarray(el)):
            return 181.0 + float(frac)
    raise AssertionError("no such time of day")


# --- the physics' metered steps ----------------------------------------------------------------------------------


def test_metered_steps_fly_exactly_as_before_and_count_the_pumps_energy(wind):
    starts = State(*(jnp.asarray(a, jnp.float32) for a in ([1.0, -3.0, 5.0], [10.0, 40.0, 200.0], [16.0, 17.5, 18.5], [30.0, 30.0, 30.0])))
    b, ph = physics.start_fleet(starts, 181.0)
    for action in (physics.UP, physics.STAY, physics.DOWN):
        a = jnp.full(3, action)
        old = jax.vmap(lambda s, p, x: physics.act(wind.truth, s, p, x, 0.05, 181.0))(b, ph, a)
        new = jax.vmap(lambda s, p, x: physics.act_metered(wind.truth, s, p, x, 0.05, 181.0))(b, ph, a)
        for x, y in zip(jax.tree.leaves(old), jax.tree.leaves(new[:2])):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
        wh = np.asarray(new[2])
        assert (wh > 0).all() if action == physics.DOWN else (wh == 0).all()
        if action == physics.DOWN:  # 100 to 400 W for 3 min
            assert ((wh >= 100 * 0.05 - 1e-3) & (wh <= 400 * 0.05 + 1e-3)).all()
    for climb in (-0.2, 0.0, 0.2):
        c = jnp.full(3, climb)
        old = jax.vmap(lambda s, p, x: physics.climb(wind.truth, s, p, x, 0.05, 181.0))(b, ph, c)
        new = jax.vmap(lambda s, p, x: physics.climb_metered(wind.truth, s, p, x, 0.05, 181.0))(b, ph, c)
        for x, y in zip(jax.tree.leaves(old), jax.tree.leaves(new[:2])):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
        assert (np.asarray(new[2]) >= 0).all()
    floored = jax.vmap(lambda s, p, x: physics.climb_metered(wind.truth, s, p, x, 0.05, 181.0, 0.99))(b, ph, jnp.full(3, -0.2))
    assert (np.asarray(floored[2]) == 0).all()  # a 95% battery is under a 99% floor: no pumping


# --- the environment ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("task", ms.TASKS)
def test_the_ble_fleet_is_scored_like_mission_scores_and_reports_its_energy(task, wind):
    m = ms.Mission(task, cfg=BLE)
    values, lat, lon, drawn = evaluate(m, wind, sinking, [0, 1])
    hours = m.step_hours * np.arange(1, m.samples + 1)
    for i, launch in enumerate(drawn):
        ref = ms.score(task, m.cfg, launch, {"lat": lat[i].astype(float), "lon": lon[i].astype(float), "hours": hours})
        for k in ms.METRICS[task]:
            assert float(values[k][i]) == pytest.approx(ref[k], abs=1e-5)
    np.testing.assert_allclose(values["return"], values[ms.HEADLINE[task]], atol=1e-6)  # no energy weight: the headline
    assert (values["pump_wh"] > 0).all() and (values["failed"] == 0).all() and (values["failed_hours"] == 0).all()
    assert ((values["min_soc"] > 0) & (values["min_soc"] <= physics.START_SOC + 1e-6)).all()
    env = ms.make_env(m)
    launches, _ = ms.draw_launches(m, wind, [0])
    obs, _s = env.reset(wind.truth, wind.earlier, ms.take(launches, 0))
    assert obs.shape == (m.cfg.n_balloons, env.obs_size(18)) == (m.cfg.n_balloons, ms.make_env(ms.Mission(task)).obs_size(18) + physics.FEATURES)
    np.testing.assert_allclose(np.asarray(obs[:, -3]), physics.START_SOC, atol=1e-6)  # battery, superpressure, daylight
    drift, _, _, _ = evaluate(m, wind, holding, [0, 1])
    assert (drift["pump_wh"] < values["pump_wh"]).all()  # holding a level pumps less than sinking at the cap


def test_the_ble_tracker_follows_the_asked_climb(wind):
    m = ms.Mission("area", cfg=BLE)
    env = ms.make_env(m)
    launches, _ = ms.draw_launches(m, wind, [3])
    launch = ms.take(launches, 0)
    launch = launch._replace(start=launch.start._replace(altitude_km=jnp.array([17.0, 18.0, 17.0, 18.0])))  # mid-band
    _, s = env.reset(wind.truth, wind.earlier, launch)
    start = np.asarray(s.balloons.altitude_km)
    rate = jnp.array([m.rate_cap, -m.rate_cap, 0.0, 0.0])
    for _ in range(2):
        _, s, _, _ = env.advance(wind.truth, wind.earlier, launch, s, rate)
    moved = np.asarray(s.balloons.altitude_km) - start
    np.testing.assert_allclose(moved, np.asarray(rate) * 2 * m.decide_hours, atol=0.12)  # the 50 m dead band and a step's lag
    pumped = np.asarray(s.pump_wh)
    assert pumped[1] > 10 * pumped[0]  # sinking pumps air in; climbing vents it (pumping only to trim an overshoot)


def test_energy_weight_charges_the_fleets_pump_energy_to_the_reward(wind):
    plain, _, _, _ = evaluate(ms.Mission("targets", cfg=BLE), wind, sinking, [0, 1])
    w = 1e-4
    charged, _, _, _ = evaluate(ms.Mission("targets", cfg=BLE, energy_weight=w), wind, sinking, [0, 1])
    np.testing.assert_array_equal(charged["visit_fraction"], plain["visit_fraction"])  # the score is untouched
    want = plain["visit_fraction"] - w * charged["pump_wh"] * BLE.n_balloons
    np.testing.assert_allclose(charged["return"], want, rtol=1e-4, atol=1e-6)


def test_a_battery_floor_stops_the_pumps(wind):
    launch = ms.draw_launches(ms.Mission("area", cfg=BLE), wind, [0, 1])[1]
    night = dataclasses.replace(BLE, day_of_year=day_when(launch[0], lambda el: (el < -10).all()))
    floored, _, _, _ = evaluate(ms.Mission("area", cfg=night, soc_floor=0.99), wind, sinking, [0])
    plain, _, _, _ = evaluate(ms.Mission("area", cfg=night), wind, sinking, [0])
    assert floored["pump_wh"][0] == 0 and plain["pump_wh"][0] > 0  # no sun to lift a 95% battery over a 99% floor
    assert floored["min_soc"][0] > plain["min_soc"][0]
    _, steer = ms.flights(ms.Mission("area", cfg=night, soc_floor=0.99), wind, "steer", [0])
    assert steer[0]["pump_wh"] == 0.0


def test_a_depleted_battery_at_night_fails_and_the_balloon_drifts_on(wind):
    m = ms.Mission("area", cfg=BLE)
    launch = ms.draw_launches(m, wind, [0])[1][0]
    night = day_when(launch, lambda el: (el < -10).all())
    m = ms.Mission("area", cfg=dataclasses.replace(BLE, day_of_year=night), start_soc=0.02)
    values, lat, _lon, _ = evaluate(m, wind, sinking, [0])
    n = m.cfg.n_balloons
    assert int(values["failed"][0]) == n  # 61 Wh lasts about 20 min of the night's 184 W
    assert values["failed_hours"][0] > n * (m.cfg.episode_hours - 0.5)
    assert values["min_soc"][0] == 0.0
    assert values["pump_wh"][0] == 0.0  # the power layer holds the pump off: the battery cannot last the night
    assert values["paused_hours"][0] > 0
    assert np.isfinite(lat).all() and (np.abs(np.diff(lat[0, -40:], axis=0)) > 0).any()  # failed, still drifting


def test_a_sunset_stops_the_charging(wind):
    m = ms.Mission("area", cfg=BLE)
    launch = ms.draw_launches(m, wind, [0])[1][0]
    dusk = day_when(launch, lambda el: (el[0] > 10).all() and (el[0] < 30).all() and (el[-1] < -10).all())
    m = ms.Mission("area", cfg=dataclasses.replace(BLE, day_of_year=dusk))
    env = ms.make_env(m)
    launches, _ = ms.draw_launches(m, wind, [0])
    one = ms.take(launches, 0)
    obs, s = env.reset(wind.truth, wind.earlier, one)
    daylight, battery, altitude = [np.asarray(obs[:, -1])], [np.asarray(s.ph.battery_wh)], [np.asarray(s.balloons.altitude_km)]
    for _ in range(m.n_decisions):
        obs, s, _, _ = env.advance(wind.truth, wind.earlier, one, s, jnp.zeros(m.cfg.n_balloons))
        daylight.append(np.asarray(obs[:, -1]))
        battery.append(np.asarray(s.ph.battery_wh))
        altitude.append(np.asarray(s.balloons.altitude_km))
    daylight, battery, altitude = np.array(daylight), np.array(battery), np.array(altitude)
    assert (daylight[0] == 1).all() and (daylight[-1] == 0).all()
    dark = np.argmax((daylight == 0).all(axis=1))
    assert (np.diff(battery[dark:], axis=0) <= -physics.NIGHT_LOAD_W * m.decide_hours * 0.99).all()  # no charging after dark
    assert int(env.metrics(one, s)["failed"]) == 0
    assert np.abs(altitude - altitude[0]).max() < 0.3  # holding its level through the cooling


# --- the drift and steer path, evaluation, training ------------------------------------------------------------


def test_drift_and_steer_report_their_energy(wind):
    m = ms.Mission("targets", cfg=BLE)
    _, drift = ms.flights(m, wind, "drift", [0])
    _, steer = ms.flights(m, wind, "steer", [0])
    for f in drift + steer:
        assert set(ms.ENERGY) <= set(f) and f["failed"] == 0 and f["failed_hours"] == 0
    assert drift[0]["pump_wh"] == 0.0  # drift commands stay: the safety layers only ever vent
    assert steer[0]["pump_wh"] >= 0.0
    out = benchmark.evaluate(m, wind, "ppo", seeds=[0, 1], params=rl.init_params(jax.random.key(0), ms.make_env(m).obs_size(18), FLEET_RL))
    assert set(ms.ENERGY) <= set(out) and out["pump_wh"].shape == (2,)


def test_station_keeping_with_the_powered_balloon_reports_its_pump_energy(wind):
    st = make_task("station_keeping", step_minutes=30, n_moves=8, physics="ble")
    pump = benchmark.evaluate(st, wind, lambda obs: jnp.int32(physics.DOWN), seeds=[0, 1])
    stay = benchmark.evaluate(st, wind, "drift", seeds=[0, 1])
    assert (pump["pump_wh"] > 0).all() and (stay["pump_wh"] == 0).all()
    assert (pump["battery_change_wh"] <= stay["battery_change_wh"]).all()  # equal when the sun tops a full battery up
    assert (pump["battery_change_wh"] < stay["battery_change_wh"]).any()


def test_ppo_trains_on_the_ble_fleet(wind):
    m = ms.Mission("area", cfg=dataclasses.replace(BLE, episode_hours=4.0, period_hours=4.0, open_hours=2.0), energy_weight=1e-5)
    training = [(wind, ms.draw_launches(m, wind, range(100_000, 100_004))[0])]
    validation = [(wind, ms.draw_launches(m, wind, range(200_000, 200_002))[0])]
    _best, curve = train_fleet(m, training, validation, dataclasses.replace(FLEET_RL, envs=2), seed=0, iterations=2, eval_every=2,
                              log=lambda _: None)
    assert len(curve) == 2 and np.isfinite(curve[-1]["validation_coverage"])


def test_unsupported_combinations_are_refused(wind):
    for bad in ({"energy_weight": 1e-4}, {"soc_floor": 0.2}, {"start_soc": 0.5}):
        with pytest.raises(ValueError, match="physics='powered'"):
            ms.Mission("area", **bad).check()
    for bad in ({"energy_weight": -1.0}, {"soc_floor": 1.0}, {"start_soc": 0.0}, {"start_soc": 1.5}):
        with pytest.raises(ValueError):
            ms.Mission("area", cfg=BLE, **bad).check()
    cfg = ms.FleetConfig(episode_hours=6.0, period_hours=6.0, open_hours=3.0)
    with pytest.raises(ValueError, match="physics='powered'"):
        ms.fly("area", "drift", cfg, wind, ms.draw(0, cfg, wind), soc_floor=0.5)
