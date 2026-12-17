"""The forecast error's kernel, fitted to whatever wind the benchmark flies.

Every belief in balloongym is a Gaussian process over the forecast's error, so it needs a kernel: how the error
at one place, altitude and time is related to the error at another. The defaults were fitted once, to ERA5:

    station keeping   the measured kernel (sim/data/measured-kernel-2026-11-18.json): eight weeks of tropical ERA5,
                      the persistence forecast's error (the truth 24 h earlier), measured lag by lag
    fleet tasks       BeliefConfig: 3.2 m/s, 544 km, 1.3 km, 9.1 h, the same error in July 2021 between 20N and 50N

`kernel="fit"` runs the same two fits on the chosen wind instead, so a belief over generated wind (or another
month, or another region) is calibrated to that wind's own error. The procedures are the repo's
scripts/measure_error_covariance.py with scripts/fit_measured_kernel.py, and scripts/fit_kernel.py, read from a
`Wind` in place of a record path. Two changes, both for winds other than ERA5's 2 degree grid: the grid spacing is
read from the wind rather than assumed 2 degrees, and an east offset is in km at the band's middle latitude
(cos 0 = 1 in the tropics, so the tropical numbers are unchanged).

A station kernel is written to a JSON cache (BALLOONGYM_CACHE, default ~/.cache/balloongym), keyed by the wind's
contents, and the task carries its path; a fleet task carries the fitted numbers in its BeliefConfig.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from balloongym.sim.degrade import error_size
from balloongym.sim.fidelity import LAUNCH_BAND
from balloongym.sim.wind import is_global
from balloongym.tasks import Task
from balloongym.wind import Wind

KERNELS = ("default", "fit")
KM_PER_DEG = 111.2
EARTH_RADIUS_KM = 6371.0
STALE_HOURS = 24.0  # the fleet tasks' forecast: a day old

# measure_error_covariance.py and fit_measured_kernel.py
REACH_KM = 1780.0  # 8 cells of 2 degrees
MAX_HOURS = 36.0
FIT_KM = 1500.0
FIT_HOURS = 12.0  # past this the persistence error anticorrelates by construction

# fit_kernel.py
LAGS = 12


def cache_dir() -> Path:
    return Path(os.environ.get("BALLOONGYM_CACHE", Path.home() / ".cache" / "balloongym")) / "kernels"


def fingerprint(wind: Wind, *extra) -> str:
    """A key for the wind's contents: its axes and a strided sample of its values"""
    t = wind.truth
    h = hashlib.sha1()
    for a in (t.hours, t.altitude_km, t.lat, t.lon, np.asarray(t.uv).ravel()[::997], np.asarray(wind.earlier.uv).ravel()[::997]):
        h.update(np.ascontiguousarray(np.asarray(a, np.float32)).tobytes())
    h.update(repr(extra).encode())
    return h.hexdigest()[:16]


def _grid(wind: Wind, earlier: bool):
    """(error, truth, lat, alt, hours, lon_global) with the seam column dropped; the error is truth minus the
    persistence forecast (earlier=True) or nothing yet (False)"""
    t = wind.truth
    lon = np.asarray(t.lon)
    seam = is_global(lon) and abs(float(lon[-1] - lon[0]) - 360.0) < 1e-3
    uv = np.asarray(t.uv)[..., :-1, :] if seam else np.asarray(t.uv)
    error = None
    if earlier:
        fc = np.asarray(wind.earlier.uv)[..., :-1, :] if seam else np.asarray(wind.earlier.uv)
        error = uv - fc
    return error, uv, np.asarray(t.lat, float), np.asarray(t.altitude_km, float), np.asarray(t.hours, float), seam


# --- station keeping: the measured kernel ---------------------------------------------------------------------------


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))


def _east(e: np.ndarray, k: int, wraps: bool) -> tuple[np.ndarray, np.ndarray]:
    if wraps:
        return e, np.roll(e, -k, axis=3)
    return e[..., : e.shape[3] - k, :], e[..., k:, :]


def measure(wind: Wind, band: tuple[float, float] = LAUNCH_BAND) -> dict:
    """measure_error_covariance.measure on a Wind: the persistence error's correlation east, north, in time and
    between every pair of levels, over the launch band (the along/across-wind curves are not needed to fit)"""
    e, _, lat, alt, hours, wraps = _grid(wind, earlier=True)
    e = e - e.mean(axis=(0, 2, 3), keepdims=True)
    rows = np.where((lat >= band[0]) & (lat <= band[1]))[0]
    if rows.size == 0:
        raise ValueError(f"the wind has no latitudes in {band}")
    step = float(np.diff(hours).mean())
    dlat = abs(float(np.diff(lat).mean()))
    dlon = abs(float(np.diff(np.asarray(wind.truth.lon)).mean()))
    middle = np.radians(float(np.mean(lat[rows])))
    east_cell, north_cell = dlon * KM_PER_DEG * np.cos(middle), dlat * KM_PER_DEG
    here = e[:, :, rows]
    out: dict = {"rms_ms": float(np.sqrt(np.mean(here**2)))}

    n_east = min(int(REACH_KM // east_cell), e.shape[3] - 2)
    out["east_km"] = [k * east_cell for k in range(n_east + 1)]
    out["east"] = [_correlation(*(x[:, :, rows] for x in _east(e, k, wraps))) for k in range(n_east + 1)]
    n_north = min(int(REACH_KM // north_cell), e.shape[2] - 1 - int(rows.max()))
    out["north_km"] = [k * north_cell for k in range(n_north + 1)]
    out["north"] = [_correlation(here, e[:, :, rows + k]) for k in range(n_north + 1)]
    if n_east < 2 or n_north < 2:
        raise ValueError("the wind is too small around the launch band to measure the error's reach sideways")

    frames = range(min(int(MAX_HOURS / step), here.shape[0] - 2) + 1)
    out["hours"] = [k * step for k in frames]
    out["time"] = [_correlation(here[: here.shape[0] - k], here[k:]) for k in frames]

    order = np.argsort(alt)  # bottom to top
    e_up, alt_up = here[:, order], alt[order]
    out["levels_km"] = alt_up.tolist()
    out["up"] = [[[float(alt_up[j] - alt_up[i]), _correlation(e_up[:, i], e_up[:, j])] for j in range(i, len(alt_up))]
                 for i in range(len(alt_up))]
    return out


def _matern(nu: float, r: np.ndarray) -> np.ndarray:
    r = np.abs(r)
    if nu == 0.5:
        return np.exp(-r)
    if nu == 1.5:
        return (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r)
    return (1 + np.sqrt(5) * r + 5 * r**2 / 3) * np.exp(-np.sqrt(5) * r)


def _fit_length(nu: float, x: np.ndarray, y: np.ndarray, lengths: np.ndarray) -> tuple[float, float]:
    errors = [np.mean((_matern(nu, x / length) - y) ** 2) for length in lengths]
    i = int(np.argmin(errors))
    return float(lengths[i]), float(errors[i])


def fit_measured(results: list[dict]) -> dict:
    """fit_measured_kernel.main on measurements: a Matern sideways (nu from 1/2, 3/2, 5/2, a length east and north,
    to 1,500 km), a Matern 3/2 in time (to 12 h), and the measured level matrix made positive semidefinite"""
    east_x, north_x = np.array(results[0]["east_km"]), np.array(results[0]["north_km"])
    east, north = np.mean([r["east"] for r in results], 0), np.mean([r["north"] for r in results], 0)
    keep_e, keep_n = east_x <= FIT_KM, north_x <= FIT_KM
    lengths = np.arange(50.0, 5000.0, 5.0)
    best = None
    for nu in (0.5, 1.5, 2.5):
        le, ee = _fit_length(nu, east_x[keep_e], east[keep_e], lengths)
        ln, en = _fit_length(nu, north_x[keep_n], north[keep_n], lengths)
        if best is None or ee + en < best[3]:
            best = (nu, le, ln, ee + en)
    nu, east_km, north_km, error = best

    hours = np.array(results[0]["hours"])
    time = np.mean([r["time"] for r in results], 0)
    keep_t = hours <= FIT_HOURS
    hours_scale, time_error = _fit_length(1.5, hours[keep_t], time[keep_t], np.arange(1.0, 60.0, 0.1))

    alt = np.array(results[0]["levels_km"])
    n = len(alt)
    mats = []
    for r in results:
        m = np.eye(n)
        for i, row in enumerate(r["up"]):
            for k, (_, c) in enumerate(row):
                m[i, i + k] = m[i + k, i] = c
        mats.append(m)
    values, vectors = np.linalg.eigh(np.mean(mats, 0))
    clipped = int(np.sum(values < 0))
    matrix = (vectors * np.clip(values, 0, None)) @ vectors.T
    d = np.sqrt(np.diag(matrix))
    matrix = matrix / d[:, None] / d[None, :]
    return {"nu": nu, "east_km": east_km, "north_km": north_km, "hours": hours_scale, "levels_km": alt.tolist(),
            "level_matrix": matrix.tolist(), "fit": {"sideways_mse": error, "time_mse": time_error,
                                                     "negative_eigenvalues_clipped": clipped, "weeks": len(results)}}


def station_kernel(wind: Wind, band: tuple[float, float] = LAUNCH_BAND) -> str:
    """The path of the measured kernel fitted to this wind's persistence error, fitting and caching it if new"""
    path = cache_dir() / f"station-{fingerprint(wind, band)}.json"
    if not path.exists():
        fitted = fit_measured([measure(wind, band)])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(fitted, indent=1))
        tmp.rename(path)
    return str(path)


# --- the fleet tasks: BeliefConfig ----------------------------------------------------------------------------------


def _correlation_along(e: np.ndarray, axis: int) -> np.ndarray:
    centred = e - e.mean()
    n = min(LAGS + 1, centred.shape[axis])
    variance = float((centred**2).mean())
    out = []
    for lag in range(n):
        a = np.take(centred, range(centred.shape[axis] - lag), axis=axis)
        b = np.take(centred, range(lag, centred.shape[axis]), axis=axis)
        out.append(float((a * b).mean()) / variance)
    return np.array(out)


def _lengthscale(correlations: np.ndarray, spacing: float, nu: float) -> float:
    keep = correlations > 0.05
    keep[0] = True
    distance = np.arange(correlations.size)[keep] * spacing
    measured = correlations[keep]
    if distance.size < 2:
        return float(spacing)
    scan = np.geomspace(spacing / 10, spacing * 10 * LAGS, 400)
    r = lambda length: np.abs(distance) / length
    loss = [float(((_matern(nu, r(candidate)) - measured) ** 2).sum()) for candidate in scan]
    return float(scan[int(np.argmin(loss))])


_BELIEFS: dict[str, dict] = {}


def fit_belief(wind: Wind, lat_band: tuple[float, float], stale_hours: float = STALE_HOURS) -> dict:
    """fit_kernel.fit on a Wind: sigma and the three lengths of a day-old forecast's error (the truth stale_hours
    earlier) within the latitude band, one axis at a time. Kept in memory per wind"""
    key = fingerprint(wind, lat_band, stale_hours)
    if key not in _BELIEFS:
        _BELIEFS[key] = _fit_belief(wind, lat_band, stale_hours)
    return dict(_BELIEFS[key])


def _fit_belief(wind: Wind, lat_band: tuple[float, float], stale_hours: float) -> dict:
    _, uv, lat, alt, hours, _ = _grid(wind, earlier=False)
    step = float(np.diff(hours).mean())
    frames = round(stale_hours / step)
    if frames < 1 or frames >= uv.shape[0]:
        raise ValueError(f"{stale_hours} h is {frames} frames of {step:.1f} h; the wind has {uv.shape[0]}")
    e = uv[frames:] - uv[:-frames]
    keep = (lat >= lat_band[0]) & (lat <= lat_band[1])
    if keep.sum() < 2:
        raise ValueError(f"the wind has fewer than two latitudes in {lat_band}")
    lat, e = lat[keep], e[:, :, keep]
    lon = np.asarray(wind.truth.lon, float)
    middle = np.radians(float(np.abs(lat).mean()))
    per_lat_km = EARTH_RADIUS_KM * np.radians(abs(float(np.diff(lat).mean())))
    per_lon_km = EARTH_RADIUS_KM * np.radians(abs(float(np.diff(lon).mean()))) * np.cos(middle)
    along_lat = _lengthscale(_correlation_along(e, 2), per_lat_km, nu=2.5)
    along_lon = _lengthscale(_correlation_along(e, 3), per_lon_km, nu=2.5)
    return {"sigma": float(e.std()), "horizontal_km": float(np.sqrt(along_lat * along_lon)),
            "altitude_km": _lengthscale(_correlation_along(e, 1), abs(float(np.diff(alt).mean())), nu=2.5),
            "hours": _lengthscale(_correlation_along(e, 0), step, nu=1.5)}


# --- applying a choice ----------------------------------------------------------------------------------------------


def fit_task(task: Task, wind: Wind, kernel: str = "default", keep_sigma: bool = False) -> Task:
    """The task with its belief's kernel: unchanged for "default"; fitted to `wind` for "fit". The fit sets the
    forecast error's size too (station keeping: the wind's own error in the launch band), unless keep_sigma"""
    if kernel not in KERNELS:
        raise ValueError(f"kernel is one of {KERNELS}, not {kernel!r}")
    if kernel == "default":
        return task
    if task.name == "station_keeping":
        fitted = dataclasses.replace(task, kernel=station_kernel(wind))
        if keep_sigma:
            return fitted
        return dataclasses.replace(fitted, belief=dataclasses.replace(task.belief, sigma=float(error_size(wind.truth, wind.earlier, LAUNCH_BAND))))
    fitted = fit_belief(wind, task.task.lat_band)
    if keep_sigma:
        fitted.pop("sigma")
    return dataclasses.replace(task, belief=dataclasses.replace(task.belief, **fitted))
