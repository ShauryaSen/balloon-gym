"""Wind for the environments: an ERA5 record, your own arrays, or a synthetic field that needs no download.

A record is an .npz with u, v ordered (hours, altitude_km, latitude, longitude), those four axes, and optionally
forecast_u, forecast_v. A `Wind` holds the truth the balloon flies in and the forecast controllers see. Without a
forecast of its own, a wind is forecast by persistence: the truth 24 h earlier.

    load, save, from_arrays     records on disk and arrays in memory
    synthetic, random_field     winds that need no data
    with_forecast               the same wind with another forecast
    with_forecast_error         the same wind with a forecast wrong by a chosen amount
    with_levels                 the wind seen through fewer altitude levels
"""

from __future__ import annotations

import hashlib
import warnings
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from balloongym.sim import belief, degrade
from balloongym.sim.config import BeliefConfig
from balloongym.sim.wind import WindField, field_from_arrays, is_global, load_record, wind_at

__all__ = ["LOOKAHEAD_HOURS", "RANDOM", "ForecastLeakWarning", "Wind", "WindField", "check_forecast", "check_longitudes", "from_arrays",
           "future_truth_hours", "load", "load_record", "persistence", "random_field", "save", "synthetic", "wind_at", "with_forecast",
           "with_forecast_error", "with_levels"]

LOOKAHEAD_HOURS = 12.0
"""The furthest ahead of its decision any default controller reads the forecast: the station MPC's 12 h horizon, the
greedy steering's lookahead and the fleet drift features (records.MARGIN_HOURS). A forecast that copies the truth less
than this many hours earlier shows those controllers the truth after their decision."""


class ForecastLeakWarning(UserWarning):
    """A forecast that copies the truth of a time after the decision that would read it (see future_truth_hours)"""


class Wind(NamedTuple):
    truth: WindField
    earlier: WindField  # the forecast: by default persistence, the truth 24 h earlier at the same place


def persistence(truth: WindField, lag_hours: float = 24.0) -> WindField:
    """The truth lag_hours earlier, frame by frame. Frames before the record has lag_hours of history are held
    at the record's first frame.

    The shift is a whole number of frames, rounded from lag_hours / the first frame step.
    Raises if a positive lag rounds to no frames (that would be the truth itself, a perfect forecast: pass lag 0 or
    with_forecast(wind, "truth") for that); warns if the lag is not a whole number of frames or the frames are not
    evenly spaced, since then the forecast's real age is not lag_hours."""
    hours = np.asarray(truth.hours, float)
    step = float(hours[1] - hours[0])
    frames = lag_hours / step
    shift = int(round(frames))
    if lag_hours > 0 and shift == 0:
        raise ValueError(f"a persistence lag of {lag_hours:g} h rounds to no {step:g} h frames, i.e. the truth itself; "
                         "use a lag of at least half a frame, or 0 / \"truth\" for a perfect forecast")
    if abs(frames - shift) > 1e-6:
        warnings.warn(f"persistence lag {lag_hours:g} h is not a whole number of {step:g} h frames; the forecast is "
                      f"{shift * step:g} h old", stacklevel=2)
    if hours.size > 2 and not np.allclose(np.diff(hours), step, atol=1e-6):
        warnings.warn("the record's frames are not evenly spaced, so a persistence shift of whole frames is not "
                      f"{lag_hours:g} h everywhere (it uses the first step, {step:g} h)", stacklevel=2)
    shift = min(shift, hours.size)  # a lag longer than the record holds every frame at the first, keeping the shape
    uv = jnp.concatenate([jnp.repeat(truth.uv[:1], shift, axis=0), truth.uv[:-shift]]) if shift else truth.uv
    return truth._replace(uv=uv)


def load(path: str) -> Wind:
    """The Wind of a record file (see from_arrays)"""
    with np.load(path) as record:
        return from_arrays(record)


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
    """The Wind of a record's arrays: a dict (or np.load result) with u and v in m/s, ordered (hours, altitude_km,
    latitude, longitude), and those four axes. Axes may run either way; longitudes are 0 to 360. forecast_u and
    forecast_v, if present, are its forecast, else it is persistence."""
    check_longitudes(arrays["longitude"])
    truth = field_from_arrays(arrays)
    return Wind(truth, field_from_arrays(arrays, "forecast_") if "forecast_u" in arrays else persistence(truth))


def with_forecast(wind: Wind, forecast) -> Wind:
    """`wind` with the forecast every controller sees replaced, the physical wind untouched. `forecast` is a
    WindField; a record's arrays (u, v, hours, altitude_km, latitude, longitude, on its own grid in time and space);
    "truth", a perfect forecast (a diagnostic, not a baseline); or a lag in hours, persistence at that age.
    The forecast must have the truth's altitude levels (the observation has one entry per level) and cover the
    truth's hours, latitudes and longitudes.

    Warns (ForecastLeakWarning, nothing changed) when the forecast is an exact copy of the truth from a time after a
    decision that reads it LOOKAHEAD_HOURS ahead: a persistence lag under 12 h, or supplied truth frames. "truth"
    is asked for by name and does not warn."""
    truth = wind.truth
    if isinstance(forecast, str):
        if forecast != "truth":
            raise ValueError(f"a named forecast is 'truth', not {forecast!r}")
        return Wind(truth, truth)
    if isinstance(forecast, (int, float)):
        if not (np.isfinite(forecast) and forecast >= 0):
            raise ValueError("a persistence lag is a non-negative number of hours")
        out = Wind(truth, persistence(truth, float(forecast)))
    else:
        field = forecast if isinstance(forecast, WindField) else field_from_arrays(forecast)
        check_forecast(truth, field)
        out = Wind(truth, field)
    ahead = future_truth_hours(out)
    if ahead > 0:
        warnings.warn(f"this forecast copies the truth up to {ahead:g} h after the decision of a controller that reads "
                      f"it {LOOKAHEAD_HOURS:g} h ahead (the default planners): the score is not a forecast's. "
                      "Use with_forecast(wind, 'truth') for a perfect-information diagnostic", ForecastLeakWarning, stacklevel=2)
    return out


def with_forecast_error(wind: Wind, rms_ms: float, seed: int | jax.Array = 0) -> Wind:
    """`wind` with a forecast that is wrong by about rms_ms m/s per component, the physical wind untouched.

    The forecast is the truth minus one smooth random field, a draw of a Gaussian process with Matern 5/2 correlation
    over 544 km and 1.3 km of altitude and Matern 3/2 over 9.1 h (sim.config.BeliefConfig). `seed` (an integer or JAX
    key) fixes the pattern and rms_ms only scales it, so forecasts of different error sizes are wrong in the same
    places. The size is nominal: the error met along one flight varies about it."""
    if not (np.isfinite(rms_ms) and rms_ms >= 0):
        raise ValueError("rms_ms is a non-negative number of m/s")
    key = seed if isinstance(seed, jax.Array) else jax.random.key(seed)
    return Wind(wind.truth, belief.forecast(BeliefConfig(sigma=float(rms_ms)), key, wind.truth))


def with_levels(wind: Wind, n: int) -> Wind:
    """`wind` seen through n of its altitude levels, on its own full grid, so a policy trained in it flies in any wind
    of that grid.

    The kept levels include the lowest and the highest and are approximately evenly spaced between; the rest are
    filled in linearly. n = 1 is the mean over the levels. The forecast keeps the original forecast's error at every
    level, so only the wind's vertical detail changes."""
    truth, forecast = wind
    levels = truth.altitude_km.shape[0]
    if not 1 <= n <= levels:
        raise ValueError(f"n is between 1 and the wind's {levels} levels, not {n}")
    if forecast.uv.shape != truth.uv.shape:
        raise ValueError("with_levels needs a forecast on the truth's own grid")
    if n == levels:
        return wind
    coarse = degrade.levels(truth, n)
    return Wind(coarse, forecast._replace(uv=coarse.uv - (truth.uv - forecast.uv)))


def _frame_hashes(uv) -> list[bytes]:
    a = np.asarray(uv)
    return [hashlib.blake2b(np.ascontiguousarray(a[i]).tobytes(), digest_size=16).digest() for i in range(a.shape[0])]


def future_truth_hours(wind: Wind, lookahead_hours: float = LOOKAHEAD_HOURS) -> float:
    """How many hours past its decision a controller can see the truth by reading `wind`'s forecast up to
    lookahead_hours ahead, counting only forecast frames that are exact copies of a truth frame (persistence,
    "truth", supplied truth); 0 if none reaches past the decision. A decision is never before the record's first
    frame. A forecast on another grid than the truth, or truth plus noise, is not detected (returns 0).

    Persistence at lag L gives max(0, lookahead_hours - L): the default 24 h gives 0 at the default 12 h."""
    t, f = wind.truth, wind.earlier
    if np.asarray(f.uv).shape != np.asarray(t.uv).shape or not np.array_equal(np.asarray(f.hours), np.asarray(t.hours)):
        return 0.0
    hours = np.asarray(t.hours, float)
    where: dict[bytes, int] = {}
    for i, key in enumerate(_frame_hashes(t.uv)):
        where[key] = i  # the latest truth frame with this content
    worst = 0.0
    for j, key in enumerate(_frame_hashes(f.uv)):
        i = where.get(key)
        if i is not None:
            decided = max(hours[j] - lookahead_hours, hours[0])
            worst = max(worst, float(hours[i] - decided))
    return worst


def check_longitudes(lon, what: str = "the record") -> None:
    """Raise unless a longitude axis is in 0 to 360 (plus a global field's seam column), as WindField requires"""
    lon = np.asarray(lon, float)
    top = 360.0 + (lon[0] if is_global(lon) else 0.0)  # a global axis may carry its seam column at lon[0] + 360
    if lon.min() < -1e-6 or lon.max() > top + 1e-6:
        raise ValueError(f"{what}: longitudes {lon.min():g} to {lon.max():g} are not in 0 to 360; roll the grid to 0-360 "
                         "first (a regional field across 0 degrees cannot be held)")


def check_forecast(truth: WindField, forecast: WindField) -> None:
    """Raise if `forecast` cannot stand in for the truth's forecast: other altitude levels, or a span of hours,
    latitudes or (for a regional truth) longitudes that does not cover the truth's, or longitudes outside 0 to 360"""
    check_longitudes(forecast.lon, "the forecast")
    t, f = (tuple(np.asarray(a, float) for a in (x.hours, x.altitude_km, x.lat, x.lon)) for x in (truth, forecast))
    if t[1].shape != f[1].shape or not np.allclose(t[1], f[1], atol=1e-3):
        raise ValueError("the forecast must have the truth's altitude levels")
    if np.asarray(forecast.uv).shape != (len(f[0]), len(f[1]), len(f[2]), len(f[3]), 2):
        raise ValueError("the forecast's u, v do not match its axes")
    for name, i in (("hours", 0), ("latitudes", 2)):
        if f[i][0] > t[i][0] + 1e-3 or f[i][-1] < t[i][-1] - 1e-3:
            raise ValueError(f"the forecast's {name} {f[i][0]:g} to {f[i][-1]:g} do not cover the truth's {t[i][0]:g} to {t[i][-1]:g}")
    if not is_global(f[3]) and (is_global(t[3]) or f[3][0] > t[3][0] + 1e-3 or f[3][-1] < t[3][-1] - 1e-3):
        raise ValueError("the forecast's longitudes do not cover the truth's")


def synthetic(
    seed: int = 0,
    hours: float = 240.0,
    step_hours: float = 3.0,
    levels: int = 18,
    altitude_km: tuple[float, float] = (14.3, 20.2),
    lat: tuple[float, float] = (-60.0, 60.0),
    resolution_deg: float = 2.5,
    variability_ms: float = 6.0,
) -> Wind:
    """A global, smooth, time-varying field for tests and getting started. Not a model of real weather.

    A mean zonal wind that turns from westerly at the bottom of the band to easterly at the top (so the choice
    of altitude matters, as in the real stratosphere), weaker toward the poles, plus a random field correlated
    over about 1,000 km, 1.5 km and 24 h. The default band and its 18 levels match the ERA5 records; frames are 3-hourly.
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
    lo = np.append(lo, 360.0)  # the seam column, as field_from_arrays adds to a global record
    uv = np.concatenate([uv, uv[:, :, :, :1]], axis=3)
    truth = WindField(*(jnp.asarray(a, dtype=jnp.float32) for a in (t, alt, la, lo, uv)))
    return Wind(truth, persistence(truth))


RANDOM = {"gp": "gp_fitted", "gp_ble": "gp_ble", "simplex": "simplex"}
"""The random baseline winds (random_field), each named for the simulator's field it draws (sim.degrade):
gp       a Gaussian process with the kernel fitted to a day-old forecast's error on ERA5 (BeliefConfig: Matern 5/2 over
         544 km and 1.3 km, Matern 3/2 over 9.1 h)
gp_ble   BLE's Gaussian process prior (Matern 1/2 over 357 km east and north, 326 Pa, 9.6 h)
simplex  BLE's simplex noise (OpenSimplex harmonics with BLE's weights and spacings)"""


def random_field(
    kind: str = "gp",
    seed: int = 0,
    hours: float = 240.0,
    step_hours: float = 3.0,
    levels: int = 18,
    altitude_km: tuple[float, float] = (14.3, 20.2),
    lat: tuple[float, float] = (-60.0, 60.0),
    resolution_deg: float = 2.5,
    variability_ms: float = 6.0,
    mean: str = "shear",
    **kernel,
) -> Wind:
    """A random wind: a mean profile plus one draw of a random
    field (RANDOM), at RMS variability_ms per component. Deterministic in `seed`. Not weather: no fronts, no jets,
    no seasons, but smooth in space, altitude and time at the chosen kernel's lengths, so a balloon can steer in it.

    mean     "shear": synthetic()'s, westerly at the bottom of the band turning easterly at the top, weaker toward
             the poles, so the choice of altitude matters; "zero": the random field alone
    kernel   for kind="gp", BeliefConfig fields to change, e.g. horizontal_km=1000, hours=24
    Its forecast is persistence, the field 24 h earlier (the first day holds the first frame)."""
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
