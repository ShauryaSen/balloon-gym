"""A wind field on a (time, altitude, lat, lon) grid: building one from a record and reading it at any point"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class WindField(NamedTuple):
    """Wind on a grid. The truth, a forecast and every estimate are this same type.

    Every axis is ascending. Longitude runs 0 to 360; a global field carries its first column again 360 degrees on,
    so that reading across the seam blends correctly.
    """

    hours: jax.Array  # (n_t,) hours since the record starts
    altitude_km: jax.Array  # (n_alt,)
    lat: jax.Array  # (n_lat,) degrees
    lon: jax.Array  # (n_lon,) degrees
    uv: jax.Array  # (n_t, n_alt, n_lat, n_lon, 2) eastward and northward wind in m/s


AXES = ("hours", "altitude_km", "latitude", "longitude")


def field_from_arrays(arrays, prefix: str = "") -> WindField:
    """One field of a record's arrays, with every axis made ascending and a global field's seam column added.

    `prefix` names which wind: "" is the truth (u, v); "forecast_" the record's forecast (forecast_u, forecast_v).
    """
    axes = [np.asarray(arrays[k]) for k in AXES]
    parts = []
    for name in (f"{prefix}u", f"{prefix}v"):
        part = np.asarray(arrays[name])
        if part.shape != tuple(a.size for a in axes):
            sizes = ", ".join(f"{k} {a.size}" for k, a in zip(AXES, axes))
            raise ValueError(f"{name} has shape {part.shape}; it must be ordered (hours, altitude_km, latitude, longitude), here ({sizes})")
        parts.append(part)
    uv = np.stack(parts, axis=-1)
    for i, axis in enumerate(axes):
        if axis[0] > axis[-1]:
            axes[i] = axis[::-1]
            uv = np.flip(uv, axis=i)
    hours, altitude_km, lat, lon = axes
    if is_global(lon):
        lon = np.append(lon, lon[0] + 360.0)
        uv = np.concatenate([uv, uv[:, :, :, :1]], axis=3)
    return WindField(*(jnp.asarray(a, dtype=jnp.float32) for a in (hours, altitude_km, lat, lon, uv)))


def load_record(path: str, prefix: str = "") -> WindField:
    """One field of a record file (see field_from_arrays)"""
    with np.load(path) as record:
        return field_from_arrays(record, prefix)


def is_global(lon) -> bool:
    """Whether a longitude axis goes all the way round, with or without its seam column"""
    span = abs(float(lon[-1] - lon[0]))
    return abs(span + float(lon[1] - lon[0]) - 360.0) < 1e-3 or abs(span - 360.0) < 1e-3


def on_axis(axis: jax.Array, lon: jax.Array) -> jax.Array:
    """`lon` as a value on a field's longitude axis: wrapped round a global axis, and held at the nearer edge of a
    regional one"""
    low, high = axis[0], axis[-1]
    middle = 0.5 * (low + high)
    nearest = jnp.clip(middle + (lon - middle + 180.0) % 360.0 - 180.0, low, high)
    return jnp.where(high - low > 360.0 - 1e-3, low + (lon - low) % 360.0, nearest)


def _bracket(coordinate: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The grid index just below x, and how far x sits toward the next one (0 to 1). Outside the grid, x is held at
    the nearest edge"""
    i = jnp.clip(jnp.searchsorted(coordinate, x) - 1, 0, coordinate.shape[0] - 2)
    weight = (x - coordinate[i]) / (coordinate[i + 1] - coordinate[i])
    return i, jnp.clip(weight, 0.0, 1.0)


def wind_at(field: WindField, lat: jax.Array, lon: jax.Array, altitude_km: jax.Array, hours: jax.Array) -> jax.Array:
    """(u, v) in m/s at one point, blended linearly along all four axes from the 16 surrounding grid values.

    Differentiable in the point, so a planner can take gradients through the wind.
    """
    t, wt = _bracket(field.hours, hours)
    a, wa = _bracket(field.altitude_km, altitude_km)
    y, wy = _bracket(field.lat, lat)
    x, wx = _bracket(field.lon, on_axis(field.lon, lon))
    corners = jax.lax.dynamic_slice(field.uv, (t, a, y, x, jnp.zeros_like(t)), (2, 2, 2, 2, 2))
    pair = lambda w: jnp.stack([1.0 - w, w])  # weights of the lower and upper neighbour
    return jnp.einsum("i,j,k,l,ijklc->c", pair(wt), pair(wa), pair(wy), pair(wx), corners)
