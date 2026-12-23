"""The kinematic balloon: one move in the wind, a run of moves, and distance on the sphere"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from balloongym.sim.wind import WindField, on_axis, wind_at

EARTH_RADIUS_M = 6_371_000.0


class State(NamedTuple):
    lat: jax.Array  # degrees
    lon: jax.Array  # degrees, 0 to 360
    altitude_km: jax.Array
    hours: jax.Array  # since the record starts


def step(field: WindField, state: State, climb_km: jax.Array, step_hours: float, substeps: int = 1) -> State:
    """One move: the balloon drifts with the wind for step_hours and climbs climb_km (negative sinks).

    Each substep reads the wind once at its start and moves in a straight line (Euler):
        lat += v dt / R
        lon += u dt / (R cos lat), wrapped round at 360
        altitude += climb_km / substeps, then held inside the record's levels
    Position is not held here, so a planner's gradient survives at a regional record's edge; the simulator holds it
    with `clip`.
    """
    dt_s = step_hours * 3600.0 / substeps
    for _ in range(substeps):
        u, v = wind_at(field, state.lat, state.lon, state.altitude_km, state.hours)
        dlat = jnp.degrees(v * dt_s / EARTH_RADIUS_M)
        dlon = jnp.degrees(u * dt_s / (EARTH_RADIUS_M * jnp.cos(jnp.radians(state.lat))))
        state = State(
            state.lat + dlat,
            (state.lon + dlon) % 360.0,
            jnp.clip(state.altitude_km + climb_km / substeps, field.altitude_km[0], field.altitude_km[-1]),
            state.hours + step_hours / substeps,
        )
    return state


def rollout(field: WindField, state: State, climbs_km: jax.Array, step_hours: float, substeps: int = 1) -> State:
    """The states after each of the climbs in turn. Each field of the result has shape (n_steps,)"""

    def one_move(current: State, climb_km: jax.Array) -> tuple[State, State]:
        following = step(field, current, climb_km, step_hours, substeps)
        return following, following

    _, visited = jax.lax.scan(one_move, state, climbs_km)
    return visited


def clip(field: WindField, state: State) -> State:
    """The state held inside the record's latitudes and, for a regional record, its longitudes"""
    return state._replace(lat=jnp.clip(state.lat, field.lat[0], field.lat[-1]), lon=on_axis(field.lon, state.lon))


def distance_km(lat1: jax.Array, lon1: jax.Array, lat2: jax.Array, lon2: jax.Array) -> jax.Array:
    """Great-circle distance (haversine).

    A tiny constant inside the square root keeps the gradient finite at zero distance; it adds about 13 m there.
    """
    phi1, phi2 = jnp.radians(lat1), jnp.radians(lat2)
    dphi, dlam = phi2 - phi1, jnp.radians(lon2 - lon1)
    h = jnp.sin(dphi / 2) ** 2 + jnp.cos(phi1) * jnp.cos(phi2) * jnp.sin(dlam / 2) ** 2
    return 2.0 * EARTH_RADIUS_M / 1000.0 * jnp.arcsin(jnp.sqrt(h + 1e-12))


def counted(distance: jax.Array, arrival_km: float, remaining: jax.Array) -> jax.Array:
    """Which of a run of moves count toward the cost: a mask over the moves, shape (H,).

    A move counts if the episode is still running when it is flown: it is one of the first `remaining`, and the
    balloon had not come within arrival_km of the goal on an earlier move. The arrival move itself counts. With
    arrival_km = 0 every move up to `remaining` counts.
    """
    index = jnp.arange(distance.shape[0])
    arrived = distance < arrival_km
    first = jnp.where(jnp.any(arrived), jnp.argmax(arrived), distance.shape[0] - 1)
    return (index < remaining) & (index <= first)
