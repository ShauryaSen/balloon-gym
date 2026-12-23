"""The planner on a wind simple enough that the right plan is known: one balloon, its goal downwind at one level"""

import dataclasses

import jax
import jax.numpy as jnp
import pytest

from balloongym.sim import fleet
from balloongym.sim.config import BalloonConfig, PlannerConfig
from balloongym.sim.dynamics import State, distance_km, rollout
from balloongym.sim.planner import candidates
from balloongym.sim.wind import WindField

BALLOON = BalloonConfig()
SMALL = PlannerConfig(horizon=8, candidates=30, iterations=50)  # small enough to run fast
START = State(jnp.array(30.0), jnp.array(150.0), jnp.array(17.5), jnp.array(0.0))
GOAL = (jnp.array(30.0), jnp.array(156.0))  # about 580 km east


def east_low_west_high() -> WindField:
    """15 m/s east at 15 km, 15 m/s west at 20 km: to go east, the balloon has to sink"""
    hours, altitude, lat, lon = jnp.array([0.0, 100.0]), jnp.array([15.0, 20.0]), jnp.array([0.0, 70.0]), jnp.array([100.0, 200.0])
    uv = jnp.zeros((2, 2, 2, 2, 2)).at[:, 0, ..., 0].set(15.0).at[:, 1, ..., 0].set(-15.0)
    return WindField(hours, altitude, lat, lon, uv)


def batch_of(field: WindField, n: int) -> WindField:
    """n copies of one wind, stacked the way the planner expects a batch"""
    return field._replace(uv=jnp.stack([field.uv] * n))


def cost_of(field: WindField, climbs_km: jax.Array) -> jax.Array:
    """The distance to the goal summed over the moves"""
    visited = rollout(field, START, climbs_km, BALLOON.step_hours)
    return jnp.sum(distance_km(visited.lat, visited.lon, *GOAL))


STARTS = jax.tree.map(lambda x: x[None], START)
MISSION = fleet.Mission(STARTS, GOAL[0][None], GOAL[1][None])
UNVISITED = jnp.zeros(1, bool)


def plan(planner: PlannerConfig, winds: WindField) -> jax.Array:
    """The climbs of a fleet of one"""
    return fleet.plan(BALLOON, planner, "reach", jax.random.key(0), winds, STARTS, MISSION, jnp.zeros((1, 8)), jnp.array(8), 0.0, UNVISITED)[0]


def expected_cost(a: jax.Array, winds: WindField, remaining: int) -> jax.Array:
    return fleet.expected_cost(BALLOON, SMALL, "reach", a[None], winds, STARTS, MISSION, jnp.array(remaining), 0.0, UNVISITED)


@pytest.mark.parametrize("optimizer", ["normalised", "lbfgs"])
def test_sinks_to_ride_the_eastward_wind(optimizer):
    planner = dataclasses.replace(SMALL, optimizer=optimizer)
    climbs = plan(planner, batch_of(east_low_west_high(), 1))
    assert climbs[0] < -0.5 * BALLOON.climb_cap_km  # heads down at once
    assert jnp.all(jnp.abs(climbs) <= BALLOON.climb_cap_km + 1e-6)


def test_lbfgs_beats_every_random_plan():
    """The default refinement finds a better plan than the best of many random ones"""
    field = east_low_west_high()
    climbs = plan(SMALL, batch_of(field, 1))
    cap = BALLOON.climb_cap_km
    random_plans = jax.random.uniform(jax.random.key(1), (2000, 8), minval=-cap, maxval=cap)
    best_random = jnp.min(jax.vmap(lambda c: cost_of(field, c))(random_plans))
    assert cost_of(field, climbs) <= best_random


def test_normalised_descent_beats_coasting():
    """Much better than not steering, though under a 6 h step it stalls above L-BFGS"""
    field = east_low_west_high()
    planner = dataclasses.replace(SMALL, optimizer="normalised")
    climbs = plan(planner, batch_of(field, 1))
    assert cost_of(field, climbs) < 0.6 * cost_of(field, jnp.zeros(8))


def test_a_batch_of_identical_winds_plans_like_one_wind():
    field = east_low_west_high()
    one = plan(SMALL, batch_of(field, 1))
    four = plan(SMALL, batch_of(field, 4))
    # L-BFGS's line search turns last-digit rounding differences into slightly different plans of nearly the
    # same cost, so compare what the plans score, not the climbs themselves
    assert jnp.allclose(cost_of(field, one), cost_of(field, four), rtol=0.05)


def test_moves_after_the_episode_ends_do_not_count():
    """With 3 moves left, climbs beyond the third change nothing, and the plan ignores a wind it would only
    meet after the episode: the cost of the first three moves alone is what it minimises"""
    field = east_low_west_high()
    a = jnp.array([-1.0, 0.5, 0.2, 0.9, -0.9, 0.9, -0.9, 0.9])
    changed_tail = a.at[3:].set(0.0)
    cost = lambda plan_a: expected_cost(plan_a, batch_of(field, 1), 3)
    assert jnp.allclose(cost(a), cost(changed_tail))
    assert jnp.allclose(cost(a), cost_of(field, BALLOON.climb_cap_km * a[:3]), rtol=1e-5)


def test_refinement_never_returns_a_worse_plan_and_more_iterations_never_hurt():
    """The refined plan costs no more than the best candidate it started from, and 500 iterations cost no more
    than 100: a line search that wanders uphill is not allowed to hand back where it ended"""
    field = east_low_west_high()
    winds = batch_of(field, 1)
    pool = candidates(BALLOON, SMALL, jax.random.key(0), START, jnp.zeros(8), winds.altitude_km[0], winds.altitude_km[-1])
    best_candidate = jnp.min(jax.vmap(lambda a: expected_cost(a, winds, 8))(pool))
    few = plan(SMALL, winds)
    many = plan(dataclasses.replace(SMALL, iterations=500), winds)
    assert cost_of(field, few) <= best_candidate + 1e-3
    assert cost_of(field, many) <= cost_of(field, few) + 1e-3
