"""Build the 6-hourly station-keeping records of balloongym.splits from ERA5 winds cached on a HEALPix grid.

    python scripts/transfer_records.py --bands /path/to/era5_healpix_cache --out records

Needs numpy and healpy. The cache holds <YYYY-MM>.band.npy (time, 36 interleaved u and v on model levels 49 to 66,
49152 nested pixels) and <YYYY-MM>.times.npy. --split era5_pool exports 2007 to 2019 in consecutive ten-day segments.
Split manifests contain relative paths. A manifest appears only after all files in that split pass validation.
"""

import argparse
import datetime as dt
import json
import os
import runpy
import tempfile
import time
from pathlib import Path

import numpy as np

# These two modules have no JAX dependency, unlike importing the package entry point.
PACKAGE = Path(__file__).resolve().parents[1] / "balloongym"
era5 = runpy.run_path(str(PACKAGE / "era5.py"))
start_hours = runpy.run_path(str(PACKAGE / "records.py"))["start_hours"]
ALT = np.array([era5["level_altitude_km"](k) for k in range(49, 67)])
LAT, LON = era5["grid"](1, 30)
HOURS = np.arange(0, 241, 6)
YEARS = {"era5_train": 2019, "era5_val": 2021, "era5_test_coarse": 2022}
POOL = "era5_pool"


def entries(split):
    if split == POOL:
        first = dt.datetime(2007, 1, 1)
        count = (dt.datetime(2020, 1, 1) - first).days // 10
        dates = [first + dt.timedelta(days=i * 10) for i in range(count)]
    else:
        dates = [dt.datetime(YEARS[split], m, 16) for m in range(1, 13)]
    validation = np.array_split(np.arange(200000, 200128), 12)
    for i, date in enumerate(dates):
        seeds = []
        if split == "era5_val":
            seeds = validation[i].tolist()
        elif split == "era5_test_coarse":
            seeds = list(range(i * 32, (i + 1) * 32))
        stamp = date.strftime("%Y-%m-%d" if split == POOL else "%Y-%m")
        yield {
            "file": f"era5_tropics_{stamp}_l18_6h.npz",
            "year": date.year,
            "month": date.strftime("%Y-%m"),
            "start_time": date.isoformat(),
            "launch_seeds": seeds,
            "start_hours": [start_hours(seed, 48, HOURS) for seed in seeds],
        }


def frames(root, start):
    """Read the exact inclusive six-hourly window. No extrapolation across missing times."""
    times = np.datetime64(start) + HOURS.astype("timedelta64[h]")
    months = times.astype("datetime64[M]").astype(str)
    for month in np.unique(months):
        expected = times[months == month]
        clock = np.load(root / (month + ".times.npy"))
        raw = np.load(root / (month + ".band.npy"), mmap_mode="r")
        if raw.shape != (len(clock), 36, 49152) or not np.all(clock[1:] > clock[:-1]):
            raise ValueError(f"Invalid shape or clock in {month}")
        idx = np.searchsorted(clock, expected)
        if np.any(idx >= len(clock)) or not np.array_equal(clock[idx], expected):
            raise ValueError(f"Missing ERA5 times in {month}")
        for i in idx:
            yield raw[i]


def weights():
    import healpy as hp

    lon, lat = np.meshgrid(LON, LAT)
    pixels, w = hp.get_interp_weights(64, lon, lat, lonlat=True, nest=True)
    if not np.allclose(w.sum(axis=0), 1) or (w < -1e-6).any():
        raise ValueError("Invalid HEALPix weights")
    return pixels, w.astype(np.float32)


def interpolate(frame, mapping):
    """Project all interleaved east/north winds using four HEALPix neighbors per location."""
    pixels, w = mapping
    frame = frame.astype(np.float32)
    result = frame[:, pixels[0]] * w[0]
    for p, weight in zip(pixels[1:], w[1:]):
        result += frame[:, p] * weight
    return result


def validate(path, entry):
    with np.load(path) as f:
        checks = {
            "hours": HOURS,
            "latitude": LAT,
            "longitude": LON,
            "altitude_km": ALT,
            "start_time": entry["start_time"],
            "model_level": np.arange(49, 67),
        }
        for key, values in checks.items():
            if not np.array_equal(f[key], values):
                raise ValueError(f"{path}: incorrect {key}")
        for key in ("u", "v"):
            a = f[key]
            if a.shape != (41, 18, 61, 360) or not np.isfinite(a).all() or not 0 < np.abs(a.astype(np.float32)).max() < 200:
                raise ValueError(f"{path}: invalid winds in {key}")


def write_record(path, entry, bands, mapping):
    """Link a complete file into place, refuse to replace existing data."""
    if path.exists():
        validate(path, entry)
        return
    data = np.empty((len(HOURS), 36, len(LAT), len(LON)), np.float16)
    for i, frame in enumerate(frames(bands, entry["start_time"])):
        data[i] = interpolate(frame, mapping)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        np.savez(
            tmp,
            u=data[:, ::2],
            v=data[:, 1::2],
            hours=HOURS,
            altitude_km=ALT,
            latitude=LAT,
            longitude=LON,
            model_level=np.arange(49, 67),
            start_time=entry["start_time"],
            source="ERA5 HEALPix NEST nside64",
        )
        tmp.flush()
        validate(tmp.name, entry)
        os.link(tmp.name, path)


def build(split, out, bands, mapping):
    root = out / split
    root.mkdir(parents=True, exist_ok=True)
    items = list(entries(split))
    order = [6, 0, 3, *[i for i in range(12) if i not in (6, 0, 3)]] if split == "era5_train" else range(len(items))
    for i in order:
        record = items[i]
        path = root / record["file"]
        t = time.monotonic()
        write_record(path, record, bands, mapping)
        print(f"{path}: {time.monotonic() - t:.2f}s", flush=True)
    manifest = {"source": split, "grid_deg": 1, "step_hours": 6, "altitude_km": ALT.tolist(), "segments": items}
    path = root / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError(f"Existing manifest differs: {path}")
    else:
        with tempfile.NamedTemporaryFile(mode="w", dir=root) as tmp:
            json.dump(manifest, tmp, indent=2)
            tmp.write("\n")
            tmp.flush()
            os.link(tmp.name, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bands", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=[*YEARS, POOL], nargs="+", default=list(YEARS))
    args = parser.parse_args()
    mapping = weights()
    for split in args.split:
        build(split, args.out, args.bands, mapping)
