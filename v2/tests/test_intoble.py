"""Training setup C with BLE's balloon (station_env.ble_fns, qrdqn.make(env_fns=...), train_transfer(physics='ble'))."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from balloongym import physics
from balloongym import wind as winds
from balloongym.env import StationEnv, missions_for
from balloongym.sim import qrdqn, station_env
from balloongym.tasks import make_task
from balloongym.train import train_transfer


@pytest.fixture(scope="module")
def wind():
    return winds.synthetic(seed=1, resolution_deg=5.0, levels=6)


def _one(m, i):
    return jax.tree.map(lambda a: a[i:i + 1], m)


@pytest.mark.fast
def test_the_trainers_ble_env_is_station_env_with_bles_balloon(wind):
    """One rollout of the trainer's environment equals StationEnv(physics='ble') stepped with the same actions"""
    day = 77.0
    task = make_task("station_keeping", physics="ble", day_of_year=day, n_moves=60)
    env = StationEnv.build(task, wind)
    m = missions_for(task, wind, [100_003])
    fns = station_env.ble_fns()
    pm = station_env.PhysMissions(m.start, m.station_lat, m.station_lon, jnp.full((1,), day, jnp.float32))
    actions = jnp.asarray(np.random.default_rng(0).integers(0, 3, 60))

    obs_a, s_a = env.reset(wind, m, jax.random.key(0))
    s_b = jax.jit(lambda: fns.reset_mission(env.config, pm, jnp.array(0)))()
    obs_b = jax.jit(lambda s: fns.observe(env.config, wind.earlier, s))(s_b)
    # equal to float32 rounding: the trainer passes the day as a traced float32, StationEnv as a Python float
    same = lambda x, y: np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-5, atol=1e-5)
    same(obs_a, obs_b)
    step_a = jax.jit(lambda s, a: env.step(wind, s, a))
    step_b = jax.jit(lambda s, a: fns.env_step(env.config, wind.truth, wind.earlier, s, a))
    for a in actions:
        obs_a, s_a, r_a, term_a, trunc_a, _ = step_a(s_a, a)
        s_b, obs_b, r_b, done_b, term_b = step_b(s_b, a)
        same(obs_a, obs_b)
        assert float(r_a) == pytest.approx(float(r_b), abs=1e-6)
        assert bool(term_a) == bool(term_b) and bool(term_a | trunc_a) == bool(done_b)
        for x, y in zip(jax.tree.leaves(s_a.physics), jax.tree.leaves(s_b.ph)):
            np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-5)
    assert obs_b.shape == (fns.obs_size(len(wind.truth.altitude_km)),)


@pytest.mark.fast
def test_a_failed_balloon_is_terminal_and_not_bootstrapped():
    c = qrdqn.QRConfig(envs=2, replay=40, n_step=3, batch=64)
    r = qrdqn.replay_init(c, 1, terminal=True)
    for t in range(5):
        end = jnp.array([t == 2, False])
        r = qrdqn.replay_add(r, jnp.ones((2, 1)) * t, jnp.zeros(2, int), jnp.ones(2), jnp.ones((2, 1)), end, end)
    (_, _, rewards, _, discount, _), (t, e) = qrdqn.replay_sample(jax.random.key(0), r, c)
    t, e = np.asarray(t), np.asarray(e)
    hit = (e == 0) & (t <= 2) & (t + 2 >= 2)  # windows that reach the terminal step
    assert hit.any() and np.all(np.asarray(discount)[hit] == 0.0)
    assert np.all(np.asarray(discount)[e == 1] > 0)
    # the default replay keeps no terminal flags and bootstraps through every end
    assert qrdqn.replay_init(c, 1).terminal is None


@pytest.mark.fast
def test_bles_power_penalty():
    from balloongym.sim.dynamics import State
    b = State(jnp.asarray(0.0), jnp.asarray(180.0), jnp.asarray(17.0), jnp.asarray(0.0))  # local noon at 180 E, 00 UTC
    ph = physics.start(b.altitude_km, b.lat, b.lon, b.hours, 80.0)
    f = lambda cmd, applied, p=ph: float(physics.ble_reward_factor(p, b, jnp.asarray(cmd), jnp.asarray(applied), 80.0))
    assert f(physics.STAY, physics.STAY) == 1.0 and f(physics.UP, physics.UP) == 1.0
    assert f(physics.DOWN, physics.STAY) == pytest.approx(0.95)  # commanded down, the safety layer held the pump off
    assert 0.65 <= f(physics.DOWN, physics.DOWN) <= 0.95
    full = ph._replace(battery_wh=jnp.asarray(physics.BATTERY_WH))
    assert f(physics.DOWN, physics.DOWN, full) == 1.0  # excess energy at noon with a full battery: no penalty


@pytest.mark.fast
def test_a_fractional_day_is_the_time_of_day():
    lat, lon = jnp.asarray(0.0), jnp.asarray(30.0)
    whole = physics.sun(lat, lon, jnp.asarray(6.0), 100.0)
    shifted = physics.sun(lat, lon, jnp.asarray(0.0), jnp.asarray(100.25))
    assert float(shifted[0]) == pytest.approx(float(whole[0]), abs=0.05)
    # an integer day keeps the original arithmetic exactly
    a = physics.sun(lat, lon, jnp.asarray(5.0), 100.0)
    b = physics.sun(lat, lon, jnp.asarray(5.0), jnp.asarray(100.0))
    np.testing.assert_allclose(np.asarray(a[0]), np.asarray(b[0]), atol=1e-6)


def test_train_transfer_flies_bles_balloon(wind):
    task = make_task("station_keeping", physics="ble", day_of_year=181.0)
    c = qrdqn.QRConfig(layers=2, hidden=32, envs=8, replay=4096, warmup=64)
    params, curve = train_transfer(task, [wind], [wind], c, seed=0, steps=40, chunk=20, eval_every=40, train_missions=8,
                                   valid_missions=4, days=([181.0], [181.0]), ble_reward=True, log=lambda r: None)
    assert curve[-1]["vector_steps"] == 40 and 0.0 <= curve[-1]["validation_twr50"] <= 1.0
    assert params[0][0].shape[0] == station_env.obs_size(len(wind.truth.altitude_km)) + physics.FEATURES


@pytest.mark.fast
@pytest.mark.parametrize("sigma", [3.2, 1.0])
def test_the_adapters_numpy_observation_is_station_envs(wind, sigma):
    """scripts/intoble_adapter.Observer, fed the balloon's state, the forecast column and the readings, rebuilds
    StationEnv's observation (physics='ble') along a rollout"""
    import json

    from balloongym.env import MEASURED_KERNEL
    from balloongym.sim.wind import wind_at
    from scripts import intoble_adapter as ad

    day = 140.0
    task = make_task("station_keeping", physics="ble", day_of_year=day, n_moves=40)
    env = StationEnv.build(task, wind)
    env = StationEnv(task, env.config._replace(sigma=sigma))
    m = missions_for(task, wind, [100_011])
    levels = np.asarray(wind.truth.altitude_km)
    ob = ad.Observer(levels, json.load(open(MEASURED_KERNEL)), sigma, True, station=(float(m.station_lat[0]), float(m.station_lon[0])))
    ob.reset()
    obs, s = env.reset(wind, m, jax.random.key(0))
    step = jax.jit(lambda s, a: env.step(wind, s, a))
    column = jax.jit(lambda b: jax.vmap(lambda z: wind_at(wind.earlier, b.lat, b.lon, z, b.hours))(jnp.asarray(levels)))
    at = jax.jit(lambda f, b: wind_at(f, b.lat, b.lon, b.altitude_km, b.hours))
    worst = 0.0
    for t, a in enumerate(np.random.default_rng(1).integers(0, 3, 40)):
        b = s.env.balloon
        if t:
            ob.record(float(b.lat), float(b.lon), float(b.altitude_km), float(b.hours),
                      np.asarray(at(wind.truth, b)) - np.asarray(at(wind.earlier, b)), last)
        el = float(physics.sun(b.lat, b.lon, b.hours, day)[0])
        mine = ob.observe(float(b.lat), float(b.lon), float(b.altitude_km), float(b.hours), np.asarray(column(b), float),
                          float(s.physics.battery_wh), float(s.physics.superpressure), el > physics.MIN_SOLAR_EL)
        diff = np.abs(mine - np.asarray(obs))
        if diff.max() > 1e-4 and worst <= 1e-4:
            print("step", t, np.nonzero(diff > 1e-4)[0][:20], mine[np.nonzero(diff > 1e-4)[0][:6]], np.asarray(obs)[np.nonzero(diff > 1e-4)[0][:6]])
        worst = max(worst, float(diff.max()))
        obs, s, *_ = step(s, jnp.asarray(a))
        last = int(a)
    assert worst < 1e-4, worst
