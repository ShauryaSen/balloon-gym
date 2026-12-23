"""A fleet with and without the cooperative belief, and planned jointly or balloon by balloon."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from balloongym import benchmark, cooperation
from balloongym import wind as winds
from balloongym.cooperation import fleet_mpc, ppo_controller
from balloongym.env import FleetEnv, StationEnv, StationFleetEnv, draw_mission_for
from balloongym.sim import fleet, rl, station_env
from balloongym.sim.belief import GPBelief, KernelBelief, forecast
from balloongym.sim.cells import keys
from balloongym.sim.config import RLConfig
from balloongym.sim.dynamics import State
from balloongym.tasks import make_task


@pytest.fixture(scope="module")
def wind():
    return winds.synthetic(seed=1, resolution_deg=5.0, levels=6)


def _reach(n, sharing="shared", planning="joint", moves=6):
    return make_task("reach", n_balloons=n, distance_km=1000.0, n_moves=moves, sharing=sharing, planning=planning)


def test_modes_are_checked():
    with pytest.raises(ValueError):
        make_task("reach", sharing="pooled")
    with pytest.raises(ValueError):
        make_task("reach", planning="central")


def test_one_balloon_is_the_same_either_way(wind):
    task, mission = _reach(1), draw_mission_for(_reach(1), wind.truth, 0)
    noise = rl.noise_from_key(task.belief, keys(0)[1])
    a, sa = FleetEnv(task).reset_to(wind.truth, mission, noise)
    b, sb = FleetEnv(_reach(1, "own")).reset_to(wind.truth, mission, noise)
    for _ in range(3):
        a, sa, *_ = FleetEnv(task).step(wind.truth, sa, jnp.ones(1))
        b, sb, *_ = FleetEnv(_reach(1, "own")).step(wind.truth, sb, jnp.ones(1))
    assert np.allclose(a, b)


def test_an_own_belief_hears_only_its_own_readings(wind):
    """Row i of the own-belief observation is rl.observe given balloon i's readings alone"""
    shared, own = FleetEnv(_reach(3)), FleetEnv(_reach(3, "own"))
    mission = draw_mission_for(shared.task, wind.truth, 2)
    noise = rl.noise_from_key(shared.task.belief, keys(2)[1])
    _, s = own.reset_to(wind.truth, mission, noise)
    _, t = shared.reset_to(wind.truth, mission, noise)
    act = jnp.array([1.0, -1.0, 0.0])
    for _ in range(3):
        obs, s, *_ = own.step(wind.truth, s, act)
        shared_obs, t, *_ = shared.step(wind.truth, t, act)
    assert int(s.readings.count[0]) == 4 and int(t.readings.count) == 12
    for i in range(3):
        mine = jax.tree.map(lambda x, i=i: x[i], s.readings)
        want = rl.observe(own.spec, wind.truth, s.noise, s.sigma, s.mission, s.balloons, mine, s.flags, s.residual, s.move)[i]
        assert np.allclose(obs[i], want, atol=1e-5)
    assert not np.allclose(obs, shared_obs)  # the beliefs differ once readings are pooled


def test_the_own_belief_env_and_controller_fly_the_same_flight(wind):
    """A policy flown through FleetEnv(sharing="own") and through ppo_controller(sharing="own") in fleet.fly"""
    task = _reach(2, "own", moves=5)
    env = FleetEnv(task)
    params = rl.init_params(jax.random.key(0), env.obs_size(6), RLConfig())
    mission = draw_mission_for(task, wind.truth, 1)
    _, k_noise, k_fly = keys(1)
    noise = rl.noise_from_key(task.belief, k_noise)
    obs, s = env.reset_to(wind.truth, mission, noise)
    total = 0.0
    for _ in range(task.n_moves):
        mean, _ = rl.policy(params, obs)
        obs, s, r, *_ = env.step(wind.truth, s, jnp.tanh(mean))
        total += float(r)
    c = ppo_controller(env.spec, wind.truth, params, mission, noise, jnp.asarray(task.belief.sigma), "own")
    flown = fleet.fly(task.balloon, c, wind.truth, mission, task.objective, task.n_moves, k_fly, task.radius_km)
    assert total == pytest.approx(-float(flown.cost_km) / 1000.0, rel=1e-4, abs=1e-3)


def test_station_fleet_own_belief_is_each_balloon_alone(wind):
    """Balloon 0 of an own-belief station fleet sees exactly what a lone balloon given the same moves sees"""
    task = make_task("station_keeping", n_balloons=2, step_minutes=15, n_moves=12, sharing="own")
    env = StationFleetEnv.build(task, wind)
    mission = draw_mission_for(task, wind.truth, 3)
    obs, s = env.reset_to(wind, mission)
    lone = StationEnv.build(make_task("station_keeping", step_minutes=15, n_moves=12), wind)
    e = station_env.reset(lone.config, State(*(f[0] for f in mission.starts)), mission.targets_lat[0], mission.targets_lon[0])
    for a in (0, 0, 1, 2, 1, 0):
        obs, s, *_ = env.step(wind, s, jnp.array([a, 2]))
        e, one, *_ = station_env.env_step(lone.config, wind.truth, wind.earlier, e, jnp.array(a))
    assert np.allclose(obs[0, :-2], one, atol=1e-5)
    assert s.count.shape == (2,)


@pytest.mark.parametrize("n,planning", [(1, "joint"), (2, "joint"), (4, "own")])
def test_shared_station_mpc_keeps_each_balloon_at_every_sixth_move(wind, monkeypatch, n, planning):
    """Encode (move, balloon) into readings and inspect exactly what reaches the correction."""
    task = make_task("station_keeping", n_balloons=n, planning=planning, n_moves=13)
    mission = draw_mission_for(task, wind.truth, 0)
    key = jax.random.key(0)
    observations = []

    def capture(self, key, count, readings):
        kept = self._thinned(readings)
        observations.append(np.asarray(kept.uv[:int(kept.count)]))
        return self.mean

    # Replan on each step without running the optimizer.
    monkeypatch.setattr(KernelBelief, "winds", capture)
    monkeypatch.setattr(fleet if planning == "joint" else cooperation, "plan", lambda *args: args[7])
    planner = dataclasses.replace(task.planner, replan_every=1)
    controller = benchmark._controller(dataclasses.replace(task, planner=planner), wind, "mpc", mission, key)
    memory = controller.begin(key, mission.starts)
    for move in range(8):
        uv = jnp.array([[move, i] for i in range(n)], dtype=float)
        _, memory = controller.act(memory, key, mission.starts, jnp.array(move), uv)
        want = [[step, i] for step in range(0, move + 1, 6) for i in range(n)]
        np.testing.assert_array_equal(observations[-1], want)


@pytest.mark.parametrize("sharing,planning", [("shared", "joint"), ("shared", "own"), ("own", "joint"), ("own", "own")])
def test_every_mode_of_the_reference_mpc_flies(wind, sharing, planning):
    task = _reach(2, sharing, planning, moves=4)
    out = benchmark.evaluate(task, wind, "mpc", seeds=[0])
    assert np.isfinite(out["value"]).all()
    st = make_task("station_keeping", n_balloons=2, step_minutes=30, n_moves=8, sharing=sharing, planning=planning)
    assert 0.0 <= benchmark.evaluate(st, wind, "mpc", seeds=[0])["value"][0] <= 1.0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_lone_balloon_planning_alone_is_the_simulators_mpc(wind, seed):
    task = _reach(1, moves=4)
    mission = draw_mission_for(task, wind.truth, seed)
    _, k_noise, k_fly = keys(seed)
    belief = GPBelief(task.belief, forecast(task.belief, k_noise, wind.truth))
    costs = []
    for planning in ("joint", "own"):
        c = fleet_mpc(task.balloon, task.planner, belief, task.objective, mission, 0, task.n_moves, task.radius_km, True, "own", planning)
        costs.append(float(fleet.fly(task.balloon, c, wind.truth, mission, task.objective, task.n_moves, k_fly, task.radius_km).cost_km))
    c = fleet.mpc(task.balloon, task.planner, belief, task.objective, mission, 0, task.n_moves, task.radius_km)
    simulator = float(fleet.fly(task.balloon, c, wind.truth, mission, task.objective, task.n_moves, k_fly, task.radius_km).cost_km)
    assert costs == pytest.approx([simulator, simulator], rel=1e-5)
