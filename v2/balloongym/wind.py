"""Wind for the environments: an ERA5 record, or a synthetic field that needs no download.

A record is an .npz with u, v (time, altitude, lat, lon), hours, altitude_km, latitude, longitude, and
optionally forecast_u, forecast_v: the truth 24 h earlier, a persistence forecast (the project's ERA5 records
carry it). `Wind` holds the truth and, when there is one, that forecast.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from balloongym.sim.wind import WindField, is_global, load_record, wind_at

__all__ = ["RANDOM", "Wind", "WindField", "from_arrays", "load", "persistence", "random_field", "save", "synthetic", "wind_at"]


class Wind(NamedTuple):
    truth: WindField
    earlier: WindField  # the persistence forecast: the truth `lag` hours earlier at the same place


def persistence(truth: WindField, lag_hours: float = 24.0) -> WindField:
    """The truth lag_hours earlier, frame by frame. Frames before the record has lag_hours of history are held
    at the record's first frame."""
    step = float(truth.hours[1] - truth.hours[0])
    shift = int(round(lag_hours / step))
    uv = jnp.concatenate([jnp.repeat(truth.uv[:1], shift, axis=0), truth.uv[:-shift]]) if shift else truth.uv
    return truth._replace(uv=uv)


def load(path: str) -> Wind:
    """A record's truth, and its own persistence forecast if it carries one (else one built by `persistence`)"""
    truth = load_record(path)
    earlier = load_record(path, "forecast_") if "forecast_u" in np.load(path).files else persistence(truth)
    return Wind(truth, earlier)


def save(path: str, wind: Wind, **extra) -> None:
    """Write `wind` as a record that `load` reads back unchanged (truth and forecast); `extra` adds arrays such as
    start_time"""
    def arrays(field: WindField) -> np.ndarray:
        uv, lon = np.asarray(field.uv), np.asarray(field.lon)
        if abs(float(lon[-1] - lon[0]) - 360.0) < 1e-3:  # drop the seam column that loading adds to a global field
            uv, lon = uv[:, :, :, :-1], lon[:-1]
        return uv, lon

    uv, lon = arrays(wind.truth)
    forecast, _ = arrays(wind.earlier)
    t = wind.truth
    np.savez(path, u=uv[..., 0], v=uv[..., 1], forecast_u=forecast[..., 0], forecast_v=forecast[..., 1], hours=np.asarray(t.hours),
             altitude_km=np.asarray(t.altitude_km), latitude=np.asarray(t.lat), longitude=lon, **{k: np.asarray(v) for k, v in extra.items()})


def from_arrays(arrays) -> Wind:
    """A Wind from a record's arrays in memory (a dict with a record's keys, or an np.load result), read exactly as
    `load` reads the file: every axis made ascending, the seam column added to a global field, and the record's own
    forecast if it carries forecast_u and forecast_v, else persistence. What a generator's adapter returns."""

    def field(prefix: str) -> WindField:
        uv = np.stack([np.asarray(arrays[f"{prefix}u"]), np.asarray(arrays[f"{prefix}v"])], axis=-1)
        axes = [np.asarray(arrays[k]) for k in ("hours", "altitude_km", "latitude", "longitude")]
        for i, coordinate in enumerate(axes):
            if coordinate[0] > coordinate[-1]:
                axes[i] = coordinate[::-1]
                uv = np.flip(uv, axis=i)
        hours, altitude_km, lat, lon = axes
        if is_global(lon):
            lon = np.append(lon, lon[0] + 360.0)
            uv = np.concatenate([uv, uv[:, :, :, :1]], axis=3)
        return WindField(*(jnp.asarray(a, dtype=jnp.float32) for a in (hours, altitude_km, lat, lon, uv)))

    truth = field("")
    return Wind(truth, field("forecast_") if "forecast_u" in arrays else persistence(truth))


def synthetic(
    seed: int = 0,
    hours: float = 240.0,
    step_hours: float = 3.0,
    levels: int = 10,
    altitude_km: tuple[float, float] = (14.3, 20.2),
    lat: tuple[float, float] = (-60.0, 60.0),
    resolution_deg: float = 2.5,
    variability_ms: float = 6.0,
) -> Wind:
    """A global, smooth, time-varying field for tests and getting started. Not a model of real weather.

    A mean zonal wind that turns from westerly at the bottom of the band to easterly at the top (so the choice
    of altitude matters, as in the real stratosphere), weaker toward the poles, plus a random field correlated
    over about 1,000 km, 1.5 km and 24 h. The band matches the project's ERA5 records; frames are 3-hourly.
    Deterministic in `seed`. Its forecast is persistence: the field 24 h earlier.
    """
    t = np.arange(0.0, hours + 1e-6, step_hours)
    alt = np.linspace(*altitude_km, levels)
    la = np.arange(lat[0], lat[1] + 1e-6, resolution_deg)
    lo = np.arange(0.0, 360.0, resolution_deg)

    s = (alt - alt[0]) / (alt[-1] - alt[0])
    mean_u = (12.0 - 22.0 * s)[:, None] * np.cos(np.radians(la))[None, :]  # (A, Y)

    rng = np.random.default_rng(seed)
    n = 96
    phi, lam = np.radians(la)[:, None], np.radians(lo)[None, :]
    xyz = 6371.0 * np.stack([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi) * np.ones_like(lam)], -1)
    omega_xyz = rng.standard_normal((n, 3)) / 1000.0
    omega_alt = rng.standard_normal(n) / 1.5
    omega_t = rng.standard_normal(n) / 24.0
    phase = rng.uniform(0, 2 * np.pi, n)
    weights = rng.standard_normal((2, n)) * variability_ms * np.sqrt(2.0 / n)
    place = np.einsum("yxk,nk->yxn", xyz, omega_xyz)  # (Y, X, n)
    rest = t[:, None, None] * omega_t + alt[None, :, None] * omega_alt + phase  # (T, A, n)
    # cos(rest + place) = cos rest cos place - sin rest sin place, so the 5-D angle array is never built
    uv = (np.einsum("tan,yxn,cn->tayxc", np.cos(rest), np.cos(place), weights)
          - np.einsum("tan,yxn,cn->tayxc", np.sin(rest), np.sin(place), weights))
    uv[..., 0] += mean_u[None, :, :, None]
    lo = np.append(lo, 360.0)  # the seam column, as load_record adds to a global record
    uv = np.concatenate([uv, uv[:, :, :, :1]], axis=3)
    truth = WindField(*(jnp.asarray(a, dtype=jnp.float32) for a in (t, alt, la, lo, uv)))
    return Wind(truth, persistence(truth))


RANDOM = {"gp": "gp_fitted", "gp_ble": "gp_ble", "simplex": "simplex"}
"""The random baseline winds (random_field), each named for the simulator's field it draws (sim.degrade):
gp       our Gaussian process, the kernel fitted to a day-old forecast's error on ERA5 (BeliefConfig: Matern 5/2 over
         544 km and 1.3 km, Matern 3/2 over 9.1 h)
gp_ble   BLE's Gaussian process prior (Matern 1/2 over 357 km east and north, 326 Pa, 9.6 h)
simplex  BLE's simplex noise (OpenSimplex harmonics with BLE's weights and spacings)"""


def random_field(
    kind: str = "gp",
    seed: int = 0,
    hours: float = 240.0,
    step_hours: float = 3.0,
    levels: int = 10,
    altitude_km: tuple[float, float] = (14.3, 20.2),
    lat: tuple[float, float] = (-60.0, 60.0),
    resolution_deg: float = 2.5,
    variability_ms: float = 6.0,
    mean: str = "shear",
    **kernel,
) -> Wind:
    """A random wind, the simplest environment the benchmark offers: a mean profile plus one draw of a random
    field (RANDOM), at RMS variability_ms per component. Deterministic in `seed`. Not weather: no fronts, no jets,
    no seasons, but smooth in space, altitude and time at the chosen kernel's lengths, so a balloon can steer in it.

    mean     "shear": synthetic()'s, westerly at the bottom of the band turning easterly at the top, weaker toward
             the poles, so the choice of altitude matters; "zero": the random field alone
    kernel   for kind="gp", BeliefConfig fields to change, e.g. horizontal_km=1000, hours=24
    Its forecast is persistence, the field 24 h earlier (the first day holds the first frame)."""
    from balloongym.sim import degrade
    from balloongym.sim.config import BeliefConfig

    if kind not in RANDOM:
        raise ValueError(f"kind is one of {sorted(RANDOM)}, not {kind!r}")
    if mean not in ("shear", "zero"):
        raise ValueError("mean is 'shear' or 'zero'")
    t = np.arange(0.0, hours + 1e-6, step_hours)
    alt = np.linspace(*altitude_km, levels)
    la = np.arange(lat[0], lat[1] + 1e-6, resolution_deg)
    lo = np.arange(0.0, 360.0, resolution_deg)
    uv = np.zeros((t.size, alt.size, la.size, lo.size, 2), np.float32)
    if mean == "shear":
        s = (alt - alt[0]) / (alt[-1] - alt[0])
        uv[..., 0] += ((12.0 - 22.0 * s)[:, None] * np.cos(np.radians(la))[None, :])[None, :, :, None]
    grid = WindField(*(jnp.asarray(a, dtype=jnp.float32) for a in (t, alt, la, lo, uv)))
    drawn = degrade.error_model(RANDOM[kind], grid, jax.random.key(seed), BeliefConfig(**kernel), variability_ms, lat)
    uv = jnp.concatenate([drawn.uv, drawn.uv[:, :, :, :1]], axis=3)  # the seam column, after drawing on 0 to 360
    truth = drawn._replace(lon=jnp.append(drawn.lon, 360.0).astype(jnp.float32), uv=uv)
    return Wind(truth, persistence(truth))
