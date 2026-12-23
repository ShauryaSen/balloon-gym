"""Any Earth2Studio data source as the benchmark's wind: NVIDIA's PhysicsNeMo/Earth2Studio models and data in one line.

Earth2Studio (NVIDIA's inference layer over PhysicsNeMo models) gives every weather source one interface, the
DataSource protocol: `source(time, variable) -> xarray.DataArray` with dims (time, variable, lat, lon). That
covers generative models (cBottle's CBottle3D), reanalysis (ARCO_ERA5, WB2ERA5, CDS) and forecast archives
(GFS, IFS) alike. This module turns one into balloongym wind, so any of them flies in any task:

    from earth2studio.data import CBottle3D, ARCO_ERA5
    from balloongym import earth2

    gen = earth2.generator(ARCO_ERA5(), start=datetime(2022, 7, 1), chunk_hours=168, levels=earth2.MODEL_BAND)
    env = gym.make("BalloonGym/Reach-v0", wind=gen, wind_every=64, kernel="fit")

    cbottle = CBottle3D.load_model(CBottle3D.load_default_package(), seed=0).to("cuda")
    gen = earth2.generator(cbottle, start=datetime(2010, 1, 1), chunk_hours=72, levels=earth2.CBOTTLE_LEVELS)

balloongym does not import earth2studio: anything callable as `source(times, variables)` returning an array with
.values (time, variable, lat, lon) and lat, lon coordinates works.

Levels. A level is a pressure in hPa (an int: variables "u50", "v50") or an ERA5 model level (a string such as
"55k": "u55k", ARCO_ERA5's naming). Altitude is the simulator's own conversion, the standard atmosphere's
isothermal layer (22,632 Pa at 11 km, scale height 6.3416 km), exact from 11 to 20 km.

    PRESSURE_BAND  50, 70, 100, 125, 150 hPa: 20.6 to 13.6 km, the band on ERA5's pressure levels
    MODEL_BAND     ERA5 model levels 49 to 66, the levels of balloongym's own records (balloongym.era5)
    CBOTTLE_LEVELS 50 and 200 hPa, the only two cBottle levels near the band (20.6 and 11.8 km): a balloon
                   flying between them sees a straight-line blend, which is the gap stratodiff is built to close

Time. Chunk i covers chunk_hours from start + i * chunk_hours, plus the day before it for the persistence
forecast. A reanalysis or a temporally coherent generator gives real weather sequences. A source that samples
each time independently (CBottle3D through Earth2Studio does: one diffusion sample per timestamp) gives wind
that jumps from frame to frame, which no balloon could steer through; `coherence` measures this and the
generator warns when a chunk's frames are less related than real weather's.
"""

from __future__ import annotations

import datetime as dt
import warnings
from collections.abc import Sequence

import numpy as np

from balloongym import era5
from balloongym.sources import Generator

PRESSURE_BAND = (50, 70, 100, 125, 150)
MODEL_BAND = tuple(f"{level}k" for level in era5.LEVELS)
CBOTTLE_LEVELS = (50, 200)
HISTORY_HOURS = 24.0
COHERENT = 0.8  # a frame's correlation with the next, below which a chunk is not weather (ERA5 3-hourly: ~0.95+)


def altitude_km(level: int | str) -> float:
    if isinstance(level, str):
        if not level.endswith("k"):
            raise ValueError(f"a model level is written like '55k', not {level!r}")
        return era5.level_altitude_km(int(level[:-1]))
    return 11.0 + 6.3416 * float(np.log(22632.0 / (100.0 * level)))


def variables(levels: Sequence[int | str]) -> list[str]:
    return [f"{c}{level}" for level in levels for c in ("u", "v")]


def times(start: dt.datetime, hours: float, step_hours: float, history_hours: float = HISTORY_HOURS) -> list[dt.datetime]:
    first = start - dt.timedelta(hours=history_hours)
    n = round((hours + history_hours) / step_hours) + 1
    return [first + dt.timedelta(hours=k * step_hours) for k in range(n)]


def _pick(coordinate: np.ndarray, every_deg: float, lo: float = -np.inf, hi: float = np.inf) -> np.ndarray:
    """Indices of the points on a multiple of every_deg, within [lo, hi]"""
    on = np.abs(coordinate / every_deg - np.round(coordinate / every_deg)) < 1e-6
    return np.flatnonzero(on & (coordinate >= lo) & (coordinate <= hi))


def fetch(source, when: Sequence[dt.datetime], levels: Sequence[int | str], lat: tuple[float, float] = (-80.0, 80.0),
          every_deg: float = 2.0) -> dict:
    """A record's arrays (balloongym.wind.from_arrays reads them) from one call to the source: u, v on
    (time, level, lat, lon) at every_deg, hours from the first time, altitude_km, latitude, longitude"""
    names = variables(levels)
    out = source(list(when), names)
    data = np.asarray(out.values if hasattr(out, "values") else out, np.float32)
    if data.ndim != 4 or data.shape[:2] != (len(when), len(names)):
        raise ValueError(f"the source gave shape {data.shape}; want (time {len(when)}, variable {len(names)}, lat, lon)")
    la, lo = np.asarray(out.coords["lat"].values, float), np.asarray(out.coords["lon"].values, float) % 360.0
    rows, cols = _pick(la, every_deg, *lat), _pick(lo, every_deg)
    if rows.size < 2 or cols.size < 2:
        raise ValueError(f"no grid points every {every_deg} degrees in latitudes {lat}")
    data = data[:, :, rows][:, :, :, cols]
    u, v = data[:, 0::2], data[:, 1::2]
    hours = np.array([(t - when[0]).total_seconds() / 3600.0 for t in when])
    return {"u": u, "v": v, "hours": hours, "altitude_km": np.array([altitude_km(level) for level in levels]),
            "latitude": la[rows], "longitude": lo[cols]}


def coherence(arrays: dict) -> float:
    """The mean correlation of each frame's wind anomaly with the next frame's: near 1 for weather, near 0 for
    frames sampled independently"""
    uv = np.stack([arrays["u"], arrays["v"]], -1)
    anomaly = uv - uv.mean(axis=0, keepdims=True)
    a, b = anomaly[:-1].reshape(len(uv) - 1, -1), anomaly[1:].reshape(len(uv) - 1, -1)
    norm = np.sqrt(np.sum(a * a, 1) * np.sum(b * b, 1))
    kept = norm > 0  # a frame equal to the mean has no anomaly to correlate
    return float(np.mean(np.sum(a * b, 1)[kept] / norm[kept])) if kept.any() else float("nan")


def generator(source, start: dt.datetime, chunk_hours: float, levels: Sequence[int | str], step_hours: float = 3.0,
              lat: tuple[float, float] = (-80.0, 80.0), every_deg: float = 2.0, check: bool = True, first: int = 0) -> Generator:
    """A balloongym wind source whose chunk i is the source's weather over chunk_hours from start + i * chunk_hours
    (with the day before it). Each chunk is fetched in the background while the one before it is flown.
    chunk_hours must hold an episode and its margin: 2.5 days for station keeping, about 7 for the others."""

    def sample(i: int) -> dict:
        t0 = start + dt.timedelta(hours=i * chunk_hours)
        arrays = fetch(source, times(t0, chunk_hours, step_hours), levels, lat, every_deg)
        if check and (c := coherence(arrays)) < COHERENT:
            warnings.warn(f"chunk {i}: consecutive frames correlate {c:.2f} (weather: about 0.95); the source may sample "
                          "each time independently, which gives wind no balloon can steer through", stacklevel=2)
        return arrays

    return Generator(sample, first, label=f"earth2studio {type(source).__name__}")


# --- prognostic models: CBottleVideo, FourCastNet, SFNO, ... ---------------------------------------------------------


def _numpy(a) -> np.ndarray:
    if hasattr(a, "detach"):  # a torch tensor, on any device
        a = a.detach().float().cpu().numpy()
    return np.asarray(a)


def frames(iterator, levels: Sequence[int | str], hours: float, lat: tuple[float, float] = (-80.0, 80.0),
           every_deg: float = 2.0) -> dict:
    """A record's arrays from an Earth2Studio prognostic model's iterator (`model.create_iterator(x, coords)`), which
    yields (tensor, coords) with coords naming each dimension ("variable", "lat", "lon", "lead_time", ...). Frames are
    taken until `hours` of lead time are covered; any other dimension (batch, ensemble, time) is read at its first
    entry. Earth2Studio's CBottleVideo runs on PhysicsNeMo's diffusion solvers (earth2studio PR 1301)."""
    names = variables(levels)
    u, v, leads, la, lo = [], [], [], None, None
    for y, coords in iterator:
        dims = list(coords)
        data = _numpy(y)
        index = tuple(slice(None) if d in ("variable", "lat", "lon", "lead_time") else 0 for d in dims)
        data = data[index]
        kept = [d for d in dims if d in ("variable", "lat", "lon", "lead_time")]
        if "lead_time" not in kept:
            data, kept = data[None], ["lead_time", *kept]
            lead = np.atleast_1d(_numpy(coords.get("lead_time", np.array([np.timedelta64(0, "h")]))))
        else:
            lead = np.atleast_1d(_numpy(coords["lead_time"]))
        data = np.transpose(data, [kept.index(d) for d in ("lead_time", "variable", "lat", "lon")])
        have = [str(x) for x in _numpy(coords["variable"])]
        pick = [have.index(n) for n in names]
        if la is None:
            la, lo = np.asarray(_numpy(coords["lat"]), float), np.asarray(_numpy(coords["lon"]), float) % 360.0
        u.append(data[:, pick[0::2]])
        v.append(data[:, pick[1::2]])
        leads.append(lead / np.timedelta64(1, "h") if np.issubdtype(lead.dtype, np.timedelta64) else lead.astype(float))
        if float(np.concatenate(leads).max()) >= hours:
            break
    lead_h = np.concatenate(leads)
    u, v = np.concatenate(u), np.concatenate(v)
    order = np.argsort(lead_h, kind="stable")
    _, first = np.unique(lead_h[order], return_index=True)
    keep = order[first]
    rows, cols = _pick(la, every_deg, *lat), _pick(lo, every_deg)
    cut = lambda a: a[keep][:, :, rows][:, :, :, cols].astype(np.float32)
    return {"u": cut(u), "v": cut(v), "hours": lead_h[keep] - lead_h[keep][0],
            "altitude_km": np.array([altitude_km(level) for level in levels]), "latitude": la[rows], "longitude": lo[cols]}


def unconditioned(model, when: dt.datetime):
    """(x, coords) for a model that can run from no state at all, as CBottleVideo can from all-NaN input (it is then
    conditioned on the time and its sea-surface temperature only)"""
    import torch

    coords = model.input_coords().copy()
    coords["time"] = np.array([np.datetime64(when)])
    if "batch" in coords:
        coords["batch"] = np.array([0])
    shape = tuple(len(c) for c in coords.values())
    return torch.full(shape, float("nan")), coords


def prognostic_generator(model, start: dt.datetime, chunk_hours: float, levels: Sequence[int | str],
                         initial=None, lat: tuple[float, float] = (-80.0, 80.0), every_deg: float = 2.0, check: bool = True,
                         first: int = 0) -> Generator:
    """A wind source whose chunk i is `model`'s forecast over chunk_hours from start + i * chunk_hours. `initial(t0)`
    gives (x, coords) to start from (e.g. Earth2Studio's fetch_data on ARCO_ERA5 for FourCastNet); by default the
    model starts from nothing (`unconditioned`, for CBottleVideo):

        from earth2studio.models.px import CBottleVideo
        video = CBottleVideo.load_model(CBottleVideo.load_default_package()).to("cuda")
        gen = earth2.prognostic_generator(video, datetime(2010, 7, 1), chunk_hours=168, levels=earth2.CBOTTLE_LEVELS)
    """

    def sample(i: int) -> dict:
        t0 = start + dt.timedelta(hours=i * chunk_hours)
        x, coords = (initial or (lambda t: unconditioned(model, t)))(t0)
        arrays = frames(model.create_iterator(x, coords), levels, chunk_hours, lat, every_deg)
        if check and (c := coherence(arrays)) < COHERENT:
            warnings.warn(f"chunk {i}: consecutive frames correlate {c:.2f} (weather: about 0.95)", stacklevel=2)
        return arrays

    return Generator(sample, first, label=f"earth2studio {type(model).__name__}")
