"""Building ERA5 records from ARCO ERA5 (Google's public copy, read anonymously), in the simulator's record format.

ARCO's model-level store holds u and v on ERA5's 137 model levels, hourly, on the 0.25 degree grid, chunked one
hour and 18 levels by the whole globe. The balloon band is model levels 49 to 66, the levels the project's
generator and every ERA5 record so far use (balloon-env-dev's download_arco_*_reference.py). Each level's
altitude is its standard-atmosphere height at a standard surface pressure (ECMWF's L137 a and b, the ISO 2533
isothermal layer the simulator itself uses, sim.degrade.pressure_pa): 20.22 km at level 49 down to 14.33 km at 66.

The download is hour by hour, written a day at a time into parts/, so a job that stops resumes where it was.
Both records of a month come from the same hours: a tropical one (all 18 levels, hourly) and a global one
(every third level, 3-hourly). The grid is ERA5's own points every 2 degrees, not an average over them.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARCO_URL = "gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1"
LEVELS = tuple(range(49, 67))  # model levels, top (49) to bottom (66)
STANDARD_SURFACE_PA = 101325.0

# ECMWF L137 half-level coefficients n -> (a [Pa], b), the rows bounding levels 49 to 66 (balloon-env-dev l137.py)
_AB = {
    48: (5119.895020, 0.000000), 49: (5452.990723, 0.000000), 50: (5798.344727, 0.000000), 51: (6156.074219, 0.000000),
    52: (6526.946777, 0.000000), 53: (6911.870605, 0.000000), 54: (7311.869141, 0.000000), 55: (7727.412109, 0.000007),
    56: (8159.354004, 0.000024), 57: (8608.525391, 0.000059), 58: (9076.400391, 0.000112), 59: (9562.682617, 0.000199),
    60: (10065.978516, 0.000340), 61: (10584.631836, 0.000562), 62: (11116.662109, 0.000890), 63: (11660.067383, 0.001353),
    64: (12211.547852, 0.001992), 65: (12766.873047, 0.002857), 66: (13324.668945, 0.003971),
}


def level_pressure_pa(level: int) -> float:
    """A full level's pressure at the standard surface pressure: the mean of the half levels either side"""
    (a0, b0), (a1, b1) = _AB[level - 1], _AB[level]
    return 0.5 * ((a0 + b0 * STANDARD_SURFACE_PA) + (a1 + b1 * STANDARD_SURFACE_PA))


def level_altitude_km(level: int) -> float:
    """The inverse of sim.degrade.pressure_pa: 22,632 Pa at 11 km, scale height 6.3416 km"""
    return 11.0 + 6.3416 * float(np.log(22632.0 / level_pressure_pa(level)))


@dataclass(frozen=True)
class Layout:
    """One kind of record cut from the downloaded hours"""

    kind: str  # "tropics" or "global"
    levels: tuple[int, ...]
    lat_max: float
    every_hours: int
    resolution_deg: float = 2.0

    def name(self, month: str) -> str:
        return f"era5_{self.kind}_{month}_l{len(self.levels)}_{self.every_hours}h.npz"


TROPICS = Layout("tropics", LEVELS, 30.0, 1)
GLOBAL = Layout("global", LEVELS[::3], 80.0, 3)  # 49, 52, ..., 64: 20.2 to 15.0 km
LAYOUTS = (TROPICS, GLOBAL)
DOWNLOAD_LAT_MAX = max(layout.lat_max for layout in LAYOUTS)


def month_hours(month: str) -> list[dt.datetime]:
    """Every hour of the month, and the 24 before it (a persistence forecast's history)"""
    first = dt.datetime.strptime(month, "%Y-%m")
    following = (first.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    start = first - dt.timedelta(hours=24)
    return [start + dt.timedelta(hours=h) for h in range(int((following - start).total_seconds() // 3600))]


def grid(resolution_deg: float, lat_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Latitudes north to south (ERA5's order) and longitudes 0 up, on ERA5's own points"""
    lat = np.round(np.arange(lat_max, -lat_max - 1e-9, -resolution_deg), 4)
    lon = np.round(np.arange(0.0, 360.0 - 1e-9, resolution_deg), 4)
    return lat, lon


def cut(u: np.ndarray, v: np.ndarray, hours: np.ndarray, levels: np.ndarray, lat: np.ndarray, layout: Layout, start: dt.datetime) -> dict:
    """A layout's record from downloaded arrays (time, level, lat, lon) on the download grid.

    `hours` counts from `start`. The result is what sim.wind.load_record reads: u, v (time, altitude, lat, lon)
    with altitude listed top-down as ERA5 lists it, and the axes; plus where it came from."""
    keep_t = np.flatnonzero(np.round(hours).astype(int) % layout.every_hours == 0)
    keep_z = np.array([int(np.flatnonzero(levels == level)[0]) for level in layout.levels])
    keep_y = np.flatnonzero(np.abs(lat) <= layout.lat_max + 1e-6)
    pick = np.ix_(keep_t, keep_z, keep_y)
    return {
        "u": u[pick].astype(np.float32),
        "v": v[pick].astype(np.float32),
        "hours": hours[keep_t].astype(np.float64),
        "altitude_km": np.array([level_altitude_km(level) for level in layout.levels]),
        "latitude": lat[keep_y],
        "longitude": None,  # filled by the caller, the download's own
        "model_level": np.array(layout.levels),
        "start_time": np.array(start.isoformat()),
        "source": np.array(json.dumps({"url": ARCO_URL, "levels": list(layout.levels), "every_hours": layout.every_hours,
                                       "grid": f"ERA5 points every {layout.resolution_deg:g} degrees"})),
    }


def download_day(source, day: list[dt.datetime], lat: np.ndarray, lon: np.ndarray, workers: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """u and v for these hours on the record grid, (time, level, lat, lon), loaded an hour at a time (ARCO is
    chunked a whole globe per hour, so asking for many hours at once holds many chunks in memory)"""
    from concurrent.futures import ThreadPoolExecutor

    def one(when: dt.datetime):
        frame = source[["u_component_of_wind", "v_component_of_wind"]].sel(
            time=np.datetime64(when.isoformat(), "ns"), hybrid=list(LEVELS), latitude=lat, longitude=lon)
        frame = frame.load()
        return frame["u_component_of_wind"].values, frame["v_component_of_wind"].values

    with ThreadPoolExecutor(workers) as pool:
        frames = list(pool.map(one, day))
    u = np.stack([f[0] for f in frames]).astype(np.float32)
    v = np.stack([f[1] for f in frames]).astype(np.float32)
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise RuntimeError(f"non-finite wind on {day[0]:%Y-%m-%d}")
    return u, v


def build(month: str, out_dir: Path, workers: int = 4, log=print, source=None) -> list[Path]:
    """Download a month (and the day before) and write both of its records into out_dir"""
    out_dir = Path(out_dir)
    targets = [out_dir / layout.name(month) for layout in LAYOUTS]
    if all(t.exists() for t in targets):
        log(f"{month}: both records exist, nothing to do")
        return targets
    if source is None:
        import xarray as xr

        source = xr.open_zarr(ARCO_URL, consolidated=True, chunks=None, storage_options={"token": "anon"})
    lat, lon = grid(GLOBAL.resolution_deg, DOWNLOAD_LAT_MAX)
    parts = out_dir / "parts" / month
    parts.mkdir(parents=True, exist_ok=True)
    every = month_hours(month)
    days = [every[i:i + 24] for i in range(0, len(every), 24)]
    for day in days:
        part = parts / f"{day[0]:%Y-%m-%d}.npz"
        if part.exists():
            continue
        u, v = download_day(source, day, lat, lon, workers)
        tmp = part.with_suffix(".tmp.npz")
        np.savez(tmp, u=u, v=v)
        tmp.rename(part)
        log(f"{month}: {day[0]:%Y-%m-%d} done ({len(list(parts.glob('*.npz')))}/{len(days)} days)")
    loaded = [np.load(parts / f"{day[0]:%Y-%m-%d}.npz") for day in days]
    u = np.concatenate([p["u"] for p in loaded])
    v = np.concatenate([p["v"] for p in loaded])
    hours = np.arange(len(every), dtype=np.float64)
    for layout, target in zip(LAYOUTS, targets):
        record = cut(u, v, hours, np.array(LEVELS), lat, layout, every[0])
        record["longitude"] = lon
        tmp = target.with_suffix(".tmp.npz")
        np.savez(tmp, **record)
        tmp.rename(target)
        log(f"{month}: wrote {target} {record['u'].shape}")
    return targets


def check(path: Path) -> str:
    """A one-line summary of a record, and an error if it is not what the simulator reads"""
    r = np.load(path)
    missing = {"u", "v", "hours", "altitude_km", "latitude", "longitude"} - set(r.files)
    if missing:
        raise ValueError(f"{path} lacks {sorted(missing)}")
    t, z, y, x = r["u"].shape
    if (t, z, y, x) != (r["hours"].size, r["altitude_km"].size, r["latitude"].size, r["longitude"].size):
        raise ValueError(f"{path}: u is {r['u'].shape}, the axes are not")
    speed = np.hypot(r["u"], r["v"])
    start = str(r["start_time"]) if "start_time" in r.files else "?"
    return (f"{path.name}: {t} frames over {float(r['hours'][-1] - r['hours'][0]):.0f} h from {start}, {z} levels "
            f"{r['altitude_km'].min():.1f}-{r['altitude_km'].max():.1f} km, {y}x{x}, mean speed {speed.mean():.1f} m/s")
