"""How much a fleet cooperates: whether the balloons pool what they measure, and whether they plan together.

Two switches on a fleet task (`make_task(..., belief=, planning=)`; the Gymnasium env's `belief=`):

    belief    "shared"  every balloon's readings go into one belief that every balloon uses (the simulator's
                        fleet, and the default)
              "own"     each balloon's belief is the forecast corrected by its own readings only
    planning  "joint"   the reference MPC plans every balloon's climbs together against the fleet's objective, so
                        a coupled objective (the station is held if any balloon is on it; a waypoint is visited
                        if any balloon reaches it) is planned as one thing (the default)
              "own"     each balloon plans its own climbs alone, as if it were the only balloon, against the same
                        objective: N copies of the single-balloon controller flying side by side

Positions are known to every balloon in every mode: the observation's offset to the other balloons, and which
waypoints are already visited. "shared" + "joint" is the simulator's own fleet.mpc, unchanged. The other three
are built here from the simulator's planner (fleet.plan) and beliefs, one balloon at a time:

    own belief, joint planning     balloon i plans the whole fleet with its own belief and flies its own row
    shared belief, own planning    balloon i plans itself alone with the fleet's belief
    own belief, own planning       N independent balloons: no cooperation at all

The gap between "shared"/"joint" and "own"/"own" is what cooperation is worth on a task; the two mixed modes
split it into the part from pooling measurements and the part from planning together. A learned policy sees
the belief switch only: with "own", each balloon's observation is built from its own readings.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from balloongym.sim.belief import KernelBelief, Readings
from balloongym.sim.config import BalloonConfig, PlannerConfig
from balloongym.sim.controllers import Controller
from balloongym.sim.dynamics import State
from balloongym.sim.fleet import Mission, mpc, plan, reached

BELIEFS = ("shared", "own")
PLANNING = ("joint", "own")


def stacked_readings(n: int, capacity: int) -> Readings:
    """n empty reading buffers, one per balloon, stacked on a leading axis"""
    return jax.tree.map(lambda x: jnp.stack([x] * n), Readings.empty(capacity))


def add_each(readings: Readings, state: State, uv: jax.Array) -> Readings:
    """Each balloon's reading into its own buffer: readings stacked (N, ...), state (N,), uv (N, 2)"""
    return jax.vmap(lambda r, la, lo, al, h, w: r.add(State(la, lo, al, h), w))(readings, state.lat, state.lon, state.altitude_km,
                                                                                 state.hours, uv)


def _row(tree, i: int):
    return jax.tree.map(lambda x: x[i : i + 1], tree)


class Memory(NamedTuple):
    previous: jax.Array  # (N, horizon) each balloon's last plan for itself, shifted by one move
    readings: Any  # one shared Readings, or stacked (N, ...) with "own" belief
    visited: jax.Array  # (K,)


class _SharedStationBelief(NamedTuple):
    """Keep each balloon's reading on the same moves before correcting the forecast."""

    kernel: KernelBelief
    n_balloons: int

    def winds(self, key: jax.Array, n: int, readings: Readings):
        # Both planners append a complete group per move. Striding over individual
        # rows would silently discard balloon 1 in a two-balloon fleet at stride 6.
        size = self.n_balloons
        starts = jnp.arange(0, readings.lat.shape[0], size * self.kernel.thin)
        indices = (starts[:, None] + jnp.arange(size)).ravel()
        selected = Readings(*(a[indices] for a in readings[:-1]), count=jnp.sum(indices < readings.count))
        return self.kernel._replace(thin=1).winds(key, n, selected)


def fleet_mpc(balloon: BalloonConfig, planner: PlannerConfig, belief: Any, objective: str, mission: Mission, n_winds: int,
              n_moves: int, radius_km: float, learns: bool = True, sharing: str = "shared", planning: str = "joint") -> Controller:
    """The reference MPC for a fleet in any of the four modes; "shared"/"joint" is fleet.mpc itself"""
    if sharing not in BELIEFS or planning not in PLANNING:
        raise ValueError(f"belief is one of {BELIEFS} and planning one of {PLANNING}")
    n, k = mission.starts.lat.shape[0], mission.targets_lat.shape[0]
    own = sharing == "own"
    if not own and n > 1 and isinstance(belief, KernelBelief):
        belief = _SharedStationBelief(belief, n)
    # With a single balloon there is nothing to share or coordinate. Use the
    # same key for candidate plans in every mode, without a second random split.
    if n == 1 or (not own and planning == "joint"):
        return mpc(balloon, planner, belief, objective, mission, n_winds, n_moves, radius_km, learns)

    def begin(key: jax.Array, state: State) -> Memory:
        readings = stacked_readings(n, n_moves) if own else Readings.empty(n_moves * n)
        return Memory(jnp.zeros((n, planner.horizon)), readings, jnp.zeros(k, bool))

    def act(memory: Memory, key: jax.Array, state: State, move: jax.Array, reading: jax.Array):
        if own:
            readings = add_each(memory.readings, state, reading)
        else:
            readings = memory.readings
            for i in range(n):
                readings = readings.add(State(state.lat[i], state.lon[i], state.altitude_km[i], state.hours[i]), reading[i])
        given = readings if learns else memory.readings
        visited = memory.visited | reached(state, mission, radius_km)
        keys = key[None] if n == 1 else jax.random.split(key, n)  # one balloon draws from the key itself, as fleet.mpc does

        def solve(_):
            rows = []
            for i in range(n):
                k_winds, k_plan = jax.random.split(keys[i])
                mine = jax.tree.map(lambda x, i=i: x[i], given) if own else given
                winds = belief.winds(k_winds, n_winds, mine)
                if planning == "joint":
                    climbs = plan(balloon, planner, objective, k_plan, winds, state, mission, memory.previous, n_moves - move, radius_km, visited)
                    rows.append(climbs[i])
                else:
                    alone = Mission(_row(mission.starts, i), mission.targets_lat, mission.targets_lon)
                    climbs = plan(balloon, planner, objective, k_plan, winds, _row(state, i), alone, memory.previous[i : i + 1],
                                  n_moves - move, radius_km, visited)
                    rows.append(climbs[0])
            return jnp.stack(rows)

        climbs = solve(None) if planner.replan_every == 1 else jax.lax.cond(move % planner.replan_every == 0, solve, lambda _: memory.previous, None)
        shifted = jnp.concatenate([climbs[:, 1:], jnp.zeros((n, 1))], axis=1)
        return climbs[:, 0], Memory(shifted, readings, visited)

    return Controller(begin, act)


def ppo_controller(spec, truth, params, mission: Mission, noise, sigma: jax.Array, sharing: str = "shared") -> Controller:
    """A trained PPO policy through fleet.fly; "shared" is rl.controller itself, "own" builds each balloon's
    observation row from its own readings, as FleetEnv does with sharing="own" """
    from balloongym.sim import rl

    if sharing == "shared" or spec.n_agents == 1:
        return rl.controller(spec, truth, params, mission, noise, sigma)
    n, k = spec.n_agents, mission.targets_lat.shape[0]

    def begin(key: jax.Array, state: State):
        return rl.RLMemory(stacked_readings(n, spec.n_moves if spec.learns else 1), rl.Flags(jnp.zeros(n, bool), jnp.zeros(k, bool)))

    def act(memory, key: jax.Array, state: State, move: jax.Array, reading: jax.Array):
        flags = rl.update_flags(spec, mission, state, memory.flags)
        forecast = jax.vmap(lambda la, lo, al, h: rl.forecast_at(truth, spec.belief, noise, sigma, la, lo, al, h))(
            state.lat, state.lon, state.altitude_km, state.hours)
        residual = reading - forecast
        readings = add_each(memory.readings, state, residual) if spec.learns else memory.readings
        obs = jax.vmap(lambda r, i: rl.observe(spec, truth, noise, sigma, mission, state, r, flags, residual, move)[i])(readings, jnp.arange(n))
        mean, _ = rl.policy(params, obs)
        return spec.balloon.climb_cap_km * jnp.tanh(mean), rl.RLMemory(readings, flags)

    return Controller(begin, act)
