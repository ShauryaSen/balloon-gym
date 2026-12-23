"""cBottle as the benchmark's wind: NVIDIA's climate diffusion model, built on PhysicsNeMo.

Two ways in, by what cBottle is asked for:

    earth2.generator(CBottle3D...)   Earth2Studio's CBottle3D data source. One independent sample per timestamp:
                                     no weather in time (balloongym.earth2 warns), so for snapshots only.
    cbottle.read / cbottle.pool      cBottle-video, the temporally coherent model, run with cBottle's own script
                                     (scripts/inference_coarse_video.py in github.com/NVlabs/cBottle), which writes
                                     NetCDF files: one variable per channel ("U50", "V200", ...) on (time, pix),
                                     HEALPix in RING order (nside 64 by default). This module reads them onto the
                                     benchmark's grid.

    python scripts/inference_coarse_video.py --dataset era5 --start-time 2022-07-01 ... <CHECKPOINT> runs/cbottle/
    env = gym.make("BalloonGym/StationKeeping-v0", wind=cbottle.pool("runs/cbottle/*.nc"), wind_every=64)

cBottle's u and v are on 1000, 850, 700, 500, 300, 200, 50 and 10 hPa. Near the balloons' band that is 200 hPa
(11.8 km) and 50 hPa (20.6 km) only: LEVELS. A balloon between them flies a straight-line blend of the two, which
is what a fine-tuned model with the band's levels would fix; pass its levels as `levels`.
"""

from __future__ import annotations

import glob
from collections.abc import Sequence

import numpy as np

from balloongym import earth2, healpix
from balloongym.sources import Pool
from balloongym.wind import Wind, from_arrays

LEVELS = (50, 200)


def read(path: str, levels: Sequence[int] = LEVELS, lat: tuple[float, float] = (-80.0, 80.0), every_deg: float = 2.0,
         generated_only: bool = False) -> dict:
    """A record's arrays from one cBottle NetCDF file: u, v on (time, level, lat, lon) at every_deg. Frames are
    sorted by time with repeats dropped (a window's conditioning frame repeats the last one generated);
    generated_only drops the ERA5 frames a run starts from (frame_source_flag 0)."""
    import xarray as xr

    ds = xr.open_dataset(path)
    times = np.asarray(ds["time"].values)
    keep = np.ones(times.size, bool)
    if generated_only and "frame_source_flag" in ds:
        keep &= np.asarray(ds["frame_source_flag"].values) != 0
    order = np.argsort(times[keep], kind="stable")
    index = np.flatnonzero(keep)[order]
    _, first = np.unique(times[index], return_index=True)
    index = index[np.sort(first)]
    npix = ds[f"U{levels[0]}"].shape[-1]
    nside = round(np.sqrt(npix / 12))
    glat = np.arange(lat[0], lat[1] + 1e-6, every_deg)
    glon = np.arange(0.0, 360.0, every_deg)
    u = np.stack([healpix.to_grid(np.asarray(ds[f"U{p}"].values)[index], nside, glat, glon) for p in levels], axis=1)
    v = np.stack([healpix.to_grid(np.asarray(ds[f"V{p}"].values)[index], nside, glat, glon) for p in levels], axis=1)
    t = times[index]
    hours = (t - t[0]) / np.timedelta64(1, "h") if np.issubdtype(t.dtype, np.datetime64) else (t - t[0]) / 3600.0
    return {"u": u.astype(np.float32), "v": v.astype(np.float32), "hours": np.asarray(hours, float),
            "altitude_km": np.array([earth2.altitude_km(p) for p in levels]), "latitude": glat, "longitude": glon}


def load(path: str, **kwargs) -> Wind:
    return from_arrays(read(path, **kwargs))


def pool(pattern: str | Sequence[str], seed: int = 0, **kwargs) -> Pool:
    """Every cBottle file matching the pattern (or the paths given), flown in turn: a wind source for gym.make"""
    paths = sorted(glob.glob(pattern)) if isinstance(pattern, str) else list(pattern)
    if not paths:
        raise FileNotFoundError(f"no cBottle files at {pattern}")
    return Pool([load(p, **kwargs) for p in paths], seed) if len(paths) <= 2 else _LazyPool(paths, seed, kwargs)


class _LazyPool(Pool):
    def __init__(self, paths, seed, kwargs):
        self._kwargs = kwargs
        super().__init__(paths, seed)

    def _load(self, j: int) -> Wind:
        return load(self.items[int(j)], **self._kwargs)
