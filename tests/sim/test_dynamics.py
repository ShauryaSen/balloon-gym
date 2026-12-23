"""Moving a balloon: distances on the sphere, the step, the edges of the record and the arrival rule"""

import jax
import jax.numpy as jnp
import numpy as np

from balloongym.sim.dynamics import EARTH_RADIUS_M, State, clip, counted, distance_km, rollout, step
from balloongym.sim.wind import WindField

STEP_HOURS = 3.0
DT_S = STEP_HOURS * 3600.0


def uniform_field(u: float, v: float) -> WindField:
    """The same wind everywhere, on a box from 0 to 70N and 100 to 200E"""
    hours, altitude, lat, lon = jnp.array([0.0, 100.0]), jnp.array([15.0, 20.0]), jnp.array([0.0, 70.0]), jnp.array([100.0, 200.0])
    uv = jnp.broadcast_to(jnp.array([u, v]), (2, 2, 2, 2, 2))
    return WindField(hours, altitude, lat, lon, uv)


def start(lat: float = 30.0) -> State:
    return State(jnp.array(lat), jnp.array(150.0), jnp.array(17.0), jnp.array(0.0))


def test_still_air_only_climbs():
    after = step(uniform_field(0.0, 0.0), start(), jnp.array(0.8), STEP_HOURS)
    assert jnp.allclose(jnp.array(after), jnp.array([30.0, 150.0, 17.8, 3.0]))


def test_northward_wind_moves_latitude_by_v_dt_over_r():
    after = step(uniform_field(0.0, 10.0), start(), jnp.array(0.0), STEP_HOURS)
    assert jnp.allclose(after.lat - 30.0, np.degrees(10.0 * DT_S / EARTH_RADIUS_M), atol=1e-5)
    assert jnp.allclose(after.lon, 150.0)


def test_eastward_step_in_degrees_doubles_at_60n():
    """A degree of longitude at 60N is half as long as at the equator"""
    field = uniform_field(10.0, 0.0)
    at_equator = step(field, start(0.0), jnp.array(0.0), STEP_HOURS).lon - 150.0
    at_60n = step(field, start(60.0), jnp.array(0.0), STEP_HOURS).lon - 150.0
    assert jnp.allclose(at_equator, np.degrees(10.0 * DT_S / EARTH_RADIUS_M), atol=1e-5)
    assert jnp.allclose(at_60n, 2.0 * at_equator, atol=1e-5)


def test_known_distances():
    one_degree_of_latitude = EARTH_RADIUS_M / 1000.0 * np.pi / 180.0  # 111.19 km
    assert jnp.allclose(distance_km(10.0, 150.0, 11.0, 150.0), one_degree_of_latitude, atol=0.05)
    assert jnp.allclose(distance_km(0.0, 100.0, 0.0, 190.0), EARTH_RADIUS_M / 1000.0 * np.pi / 2, atol=0.5)


def test_rollout_records_every_move():
    climbs = jnp.array([0.5, 0.5, -1.0])
    visited = rollout(uniform_field(0.0, 0.0), start(), climbs, STEP_HOURS)
    assert jnp.allclose(visited.altitude_km, jnp.array([17.5, 18.0, 17.0]))
    assert jnp.allclose(visited.hours, jnp.array([3.0, 6.0, 9.0]))
    assert jnp.allclose(visited.lat, 30.0) and jnp.allclose(visited.lon, 150.0)


def test_gradient_matches_finite_differences():
    """Wind that turns with altitude, so where the balloon climbs changes where it ends up"""
    with jax.enable_x64(True):
        hours, altitude = jnp.array([0.0, 100.0]), jnp.array([15.0, 20.0])
        lat, lon = jnp.array([0.0, 70.0]), jnp.array([100.0, 200.0])
        uv = jnp.zeros((2, 2, 2, 2, 2)).at[:, 0, ..., 0].set(15.0).at[:, 1, ..., 1].set(-8.0)  # east low, south high
        field = WindField(hours, altitude, lat, lon, uv)
        begin = State(jnp.array(30.0), jnp.array(150.0), jnp.array(17.0), jnp.array(0.0))

        def cost(climbs):
            visited = rollout(field, begin, climbs, STEP_HOURS)
            return jnp.sum(distance_km(visited.lat, visited.lon, 28.0, 153.0))

        climbs = jnp.array([0.3, -0.4, 0.7, 0.1])
        analytic = jax.grad(cost)(climbs)
        eps = 1e-5
        numeric = jnp.array([(cost(climbs.at[i].add(eps)) - cost(climbs.at[i].add(-eps))) / (2 * eps) for i in range(4)])
        assert jnp.allclose(analytic, numeric, rtol=1e-5, atol=1e-6)


def test_clip_holds_the_balloon_inside_the_box():
    outside = State(jnp.array(80.0), jnp.array(90.0), jnp.array(17.0), jnp.array(6.0))
    held = clip(uniform_field(0.0, 0.0), outside)
    assert jnp.allclose(jnp.array(held), jnp.array([70.0, 100.0, 17.0, 6.0]))


def test_step_holds_altitude_inside_the_levels():
    """The levels run 15 to 20 km: a climb past the ceiling stops at it, and so does a sink past the floor"""
    field = uniform_field(0.0, 0.0)
    assert jnp.allclose(step(field, start(), jnp.array(5.0), STEP_HOURS).altitude_km, 20.0)
    assert jnp.allclose(step(field, start(), jnp.array(-5.0), STEP_HOURS).altitude_km, 15.0)


def test_longitude_wraps_round_the_globe():
    """A balloon at 359.9E blown east comes out just past 0E, not at 360-something"""
    after = step(uniform_field(50.0, 0.0), State(jnp.array(0.0), jnp.array(359.9), jnp.array(17.0), jnp.array(0.0)), jnp.array(0.0), STEP_HOURS)
    assert 0.0 <= after.lon < 10.0


def test_the_eastern_edge_of_a_region_ending_at_360_holds_a_balloon():
    """360E is the region's edge: a balloon that drifts to it stays there instead of reappearing at the western edge"""
    field = uniform_field(50.0, 0.0)._replace(lon=jnp.array([300.0, 360.0]))
    begin = State(jnp.array(30.0), jnp.array(359.5), jnp.array(17.0), jnp.array(0.0))
    after = clip(field, step(field, begin, jnp.array(0.0), STEP_HOURS))
    assert float(distance_km(after.lat, after.lon, 30.0, 360.0)) < 1.0


def test_the_western_edge_of_a_region_starting_at_0_holds_a_balloon():
    field = uniform_field(-50.0, 0.0)._replace(lon=jnp.array([0.0, 60.0]))
    begin = State(jnp.array(30.0), jnp.array(0.5), jnp.array(17.0), jnp.array(0.0))
    after = clip(field, step(field, begin, jnp.array(0.0), STEP_HOURS))
    assert float(distance_km(after.lat, after.lon, 30.0, 0.0)) < 1.0


def test_moves_count_up_to_the_first_arrival_and_within_the_episode():
    distance = jnp.array([500.0, 150.0, 300.0, 100.0])
    assert counted(distance, 200.0, 4).tolist() == [True, True, False, False]
    assert counted(distance, 0.0, 3).tolist() == [True, True, True, False]
