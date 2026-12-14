"""Winds from BLE's own generator as BalloonGym wind records, one local 1,000 km box per seed.

Every wind value comes from google/balloon-learning-environment's code and decoder weights in a local checkout:
GenerativeWindFieldSampler draws the field, GridBasedWindField reads it, SimplexWindNoise perturbs it. This file
only picks the points to read and writes them down.

Run from v2/. Everything comes from uv's cache; BLE's noise needs opensimplex 0.3, not the repo's 0.4:

    uv run --offline --no-project --python 3.14 --with flax==0.12.10 --with jax==0.11.2 --with jaxlib==0.11.2 \
        --with numpy==2.5.4 --with scipy==1.18.1 --with opensimplex==0.3 \
        python scripts/transfer_ble.py --variant vae --seeds 0-11 --out ~/balloongym-transfer/records/ble_train

--variant vae      u, v are the VAE field. No stored forecast, so the reader builds persistence, as for ERA5.
--variant ble-env  BLE's own environment: forecast_u, forecast_v are the VAE field, u, v add BLE's simplex noise.

TRANSFER_BLE.md says what the records hold, what is not BLE in them and what cannot read them yet.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import importlib
import importlib.util
import json
import os
import runpy
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import jax
import numpy as np

# era5.py needs only numpy, while importing the balloongym package needs gymnasium
ERA5 = runpy.run_path(str(Path(__file__).resolve().parents[1] / "balloongym" / "era5.py"))
LEVELS = ERA5["LEVELS"]  # ERA5 model levels 49 to 66, top down
ALTITUDE_KM = np.array([ERA5["level_altitude_km"](k) for k in LEVELS])  # the other transfer records' 18 heights
PRESSURE_PA = np.array([ERA5["level_pressure_pa"](k) for k in LEVELS])  # 53 to 133 hPa, inside BLE's 50 to 140

HOURS = np.arange(-24.0, 61.0, 6.0)  # 24 h history, BLE's native 0 to 48 h (the episode), 12 h lookahead
KM_PER_DEG = float(np.radians(1.0) * 6371.0)  # on the simulator's sphere (sim.dynamics.EARTH_RADIUS_M), at the equator
CENTRE_LAT, CENTRE_LON = 0.0, 180.0  # BLE's field has no place on Earth: the box is put here
VARIANTS = ("vae", "ble-env")
DEFAULT_REPO = Path.home() / "Dev" / "balloon-learning-environment"


def load_ble(repo: Path) -> types.SimpleNamespace:
    """BLE's wind modules, imported from a checkout with as little standing in for the rest as possible.

    The package's __init__ files register a gym environment (gym, tensorflow), so bare packages replace them.
    models.models only reads the weights file, through tensorflow, so a reader replaces it. gin only decorates.
    """
    import opensimplex

    sys.dont_write_bytecode = True  # leave the checkout as it was
    if not hasattr(opensimplex.OpenSimplex, "noise4d"):
        raise SystemExit("BLE's noise needs opensimplex 0.3 (its setup.py pins <= 0.3.0): see this script's run line")
    root = Path(repo).expanduser().resolve() / "balloon_learning_environment"
    weights = root / "models" / "offlineskies22_decoder.msgpack"
    if not weights.is_file():
        raise SystemExit(f"no BLE decoder weights at {weights}")

    def stand_in(name: str, **contents) -> types.ModuleType:
        module = sys.modules[name] = types.ModuleType(name)
        module.__dict__.update(contents)
        return module

    top = "balloon_learning_environment"
    for part in ("", ".env", ".generative", ".utils"):
        stand_in(top + part, __path__=[str(root / part.lstrip("."))])
    models = stand_in(f"{top}.models.models", load_offlineskies22=weights.read_bytes)
    stand_in(f"{top}.models", __path__=[], models=models)
    if "gin" not in sys.modules and importlib.util.find_spec("gin") is None:
        stand_in("gin", configurable=lambda wrapped=None, **_: wrapped if wrapped is not None else lambda f: f)

    # Python 3.11 on refuses vae.py's unhashable FieldShape() default. Making that one class hashable changes no number
    plain = dataclasses.dataclass
    dataclasses.dataclass = lambda cls=None, **k: plain(cls, **(k | {"unsafe_hash": True} if getattr(cls, "__name__", "") == "FieldShape" else k))
    try:
        vae = importlib.import_module(f"{top}.generative.vae")
    finally:
        dataclasses.dataclass = plain

    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
    return types.SimpleNamespace(
        units=importlib.import_module(f"{top}.utils.units"),
        vae=vae,
        grid=importlib.import_module(f"{top}.env.grid_based_wind_field"),
        generative=importlib.import_module(f"{top}.env.generative_wind_field"),
        weights=weights,
        provenance=dict(commit=commit.stdout.strip() or "unknown",
                        weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest()),
    )


def wind_field(ble):
    """BLE's generative wind field, as its environment builds it. Loading the weights is the slow part: reuse it"""
    return ble.grid.GridBasedWindField(ble.generative.GenerativeWindFieldSampler())


def sample(ble, field, seed: int, variant: str) -> dict:
    """Seed `seed`'s record: BLE's field reset with PRNGKey(seed), read on its own 21 x 21 horizontal nodes.

    u, v are (hours, 18 levels, latitude, longitude). BLE's x (east) is longitude and its y (north) latitude.
    Before hour 0, where BLE defines nothing, the VAE field is mirrored in time (ours, not BLE's). After hour 48
    BLE's own reflection applies.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant is one of {VARIANTS}")
    field.reset(jax.random.PRNGKey(seed), dt.datetime(2000, 1, 1))  # BLE ignores the date
    km = np.asarray(field.field_shape.latlng_grid_points(), float)  # -500 to 500 by 50
    columns = [(ble.units.Distance(km=float(x)), ble.units.Distance(km=float(y))) for y in km for x in km]
    shape = (len(HOURS), len(LEVELS), len(km), len(km), 2)
    forecast, noise = np.empty(shape, np.float32), np.zeros(shape, np.float32)
    for t, hour in enumerate(HOURS):
        for n, (x, y) in enumerate(columns):
            j, i = divmod(n, len(km))
            column = field.get_forecast_column(x, y, PRESSURE_PA, dt.timedelta(hours=abs(float(hour))))
            forecast[t, :, j, i] = [(w.u.mps, w.v.mps) for w in column]
            if variant == "ble-env":  # what field.get_ground_truth adds to get_forecast, at the true time
                for k, p in enumerate(PRESSURE_PA):
                    w = field._noise_model.get_wind_noise(x, y, float(p), dt.timedelta(hours=float(hour)))
                    noise[t, k, j, i] = w.u.mps, w.v.mps

    truth = forecast + noise
    if not np.isfinite(truth).all() or not 0 < np.abs(truth).max() < 200:
        raise ValueError(f"seed {seed}: implausible winds")
    record = dict(
        u=truth[..., 0], v=truth[..., 1], hours=HOURS, altitude_km=ALTITUDE_KM, model_level=np.array(LEVELS),
        latitude=CENTRE_LAT + km / KM_PER_DEG, longitude=CENTRE_LON + km / KM_PER_DEG,
        station_lat=CENTRE_LAT, station_lon=CENTRE_LON, seed=seed,
        source=json.dumps(dict(generator="BLE VAE offlineskies22", variant=variant, seed=seed, **ble.provenance)),
    )
    if variant == "ble-env":
        record.update(forecast_u=forecast[..., 0], forecast_v=forecast[..., 1])
    return record


def publish(path: Path, write) -> None:
    """write(file) into a temporary file, then link it into place whole. Never replaces a file"""
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        write(tmp)
        tmp.flush()
        os.link(tmp.name, path)


def build(out: Path, seeds: list[int], variant: str, repo: Path = DEFAULT_REPO) -> Path:
    """One record per seed and a manifest in `out`, which holds one split. Returns the manifest's path"""
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("seeds must be distinct and nonnegative")
    out = Path(out).expanduser()
    source = {"vae": "ble_vae", "ble-env": "ble_env"}[variant]
    names = [f"{source}_seed{seed:07d}.npz" for seed in seeds]
    manifest_path = out / "manifest.json"
    taken = [p for p in [manifest_path, *(out / n for n in names)] if p.exists()]
    if taken:
        raise SystemExit(f"refusing to overwrite {taken[0]}")
    ble = load_ble(repo)
    field = wind_field(ble)
    out.mkdir(parents=True, exist_ok=True)
    for seed, name in zip(seeds, names):
        began = time.monotonic()
        record = sample(ble, field, seed, variant)
        publish(out / name, lambda f: np.savez(f, **record))
        print(f"{out / name}: {time.monotonic() - began:.1f}s", flush=True)
    manifest = dict(
        source=source, grid_deg=50.0 / KM_PER_DEG, step_hours=6.0,
        altitude_km=ALTITUDE_KM.tolist(), ble=ble.provenance, segments=[dict(file=n, seed=s) for n, s in zip(names, seeds)],
    )
    publish(manifest_path, lambda f: f.write((json.dumps(manifest, indent=2) + "\n").encode()))
    return manifest_path


def seed_list(text: str) -> list[int]:
    """'7', '0-11' or '0,4,9'"""
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def main(argv=None) -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--variant", choices=VARIANTS, required=True)
    ask.add_argument("--seeds", type=seed_list, required=True, help="'7', '0-11' or '0,4,9'")
    ask.add_argument("--out", type=Path, required=True, help="a new directory for this split")
    ask.add_argument("--ble-repo", type=Path, default=DEFAULT_REPO, help="a balloon-learning-environment checkout")
    a = ask.parse_args(argv)
    print(build(a.out, a.seeds, a.variant, a.ble_repo))


if __name__ == "__main__":
    main()
