"""Setup C trained with BLE's balloon (balloongym.physics), for the transfer into BLE (paper/benchmark/into_ble.md).

    # Part A: the ERA5 `limited` arm (v2's 3 windows and launch table), BLE's balloon, 2021 validation
    python scripts/intoble_train.py era5 --seed 1 --out runs/a-s1 --table v2/tables/limited \
        --train records/era5_train/era5_tropics_2019-{01,04,07}_l18_6h.npz --valid records/era5_val/*.npz

    # Part B: BLE-like. BLE's generated winds (scripts/transfer_ble.py --variant ble-env patches), BLE's forecast
    # convention (forecast = the VAE field, truth = it + BLE's simplex noise), BLE's start draw, pressure range,
    # random date and time of day, BLE's reward with its power penalty; selection on held-out generated patches
    python scripts/intoble_train.py ble --seed 1 --out runs/b-s1 --train gen/train/*.npz --valid gen/valid/*.npz

Everything else is v2's setup C: QR-DQN 3 x 256, 128 balloons, 312,500 vector steps (40M transitions), validation
every 5,000. Validation flies every validation launch at once (records stacked), so it costs one episode's time.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import era5, make_task, physics, wind  # noqa: E402
from balloongym.sim import qrdqn, station_env  # noqa: E402
from balloongym.sim.dynamics import State  # noqa: E402
from balloongym.sim.wind import WindField  # noqa: E402
from balloongym.train import train_transfer  # noqa: E402

SETUP_C = qrdqn.QRConfig(layers=3, hidden=256, learning_rate=5e-5)
KM_PER_DEG = float(np.radians(1.0) * 6371.0)  # transfer_ble.py's
BLE_START_KM = 200.0  # BLE's balloon_arena: 200 * Beta(1.2, 2.0) km from the station, uniform bearing
BLE_ALPHA, BLE_BETA = 1.2, 2.0
BLE_MIN_PA = 6500.0  # BLE's sampling.sample_pressure: uniform between 6,500 Pa and the 50,000 ft floor
BLE_SIGMA_MS = 1.0  # the size of BLE's simplex noise (forecast error), measured 1.0 m/s per component
PAD_LAT = 60.0  # BLE holds the wind at its box edge beyond the box; an outer node repeating the edge does the same


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def day_of_year(stamp: str) -> float:
    t = dt.datetime.fromisoformat(stamp[:19])
    return t.timetuple().tm_yday + (t.hour * 3600 + t.minute * 60 + t.second) / 86400.0


# --- Part A: ERA5 records ----------------------------------------------------------------------------------------------


class Era5Set:
    """v2's RecordSet: the day-old forecast rebuilt per window, at most twelve resident"""

    def __init__(self, paths):
        self.paths = paths
        self.read = lru_cache(maxsize=12)(self._read)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.read(self.paths[i])

    @staticmethod
    def _read(path):
        truth = wind.load_record(str(path))
        return wind.Wind(truth, wind.persistence(truth))


def era5_days(paths, year_ok):
    out = []
    for p in paths:
        with np.load(p) as f:
            stamp = str(f["start_time"])
        if not year_ok(stamp):
            raise SystemExit(f"wrong year: {p} {stamp}")
        out.append(day_of_year(stamp))
    return out


def launch_table(directory: Path, paths):
    """v2's launch table loader (v2 snapshot scripts/transfer_train.py), checking record, seeds and file hashes"""
    raw = (directory / "index.json").read_bytes()
    index = json.loads(raw)
    hashes = [sha256(p) for p in paths]
    if len(index["windows"]) != len(paths):
        raise ValueError("launch table has a different number of windows")

    def load(i, seeds):
        entry = index["windows"][i]
        if entry["record_sha256"] != hashes[i] or entry["seeds"] != [int(x) for x in seeds]:
            raise ValueError(f"launch table window {i} does not match the record or its launch seeds")
        path = directory / entry["file"]
        if sha256(path) != entry["file_sha256"]:
            raise ValueError(f"launch table file changed: {path}")
        with np.load(path) as f:
            leaves = [jnp.asarray(f[f"leaf{k}"]) for k in range(len(f.files))]
        return qrdqn.Missions(State(*leaves[:-2]), leaves[-2], leaves[-1])

    load.index_sha256 = hashlib.sha256(raw).hexdigest()
    return load


# --- Part B: BLE's generated patches --------------------------------------------------------------------------------


def ble_altitudes(levels) -> np.ndarray:
    """Each record level's BLE pressure (transfer_ble.py reads BLE's field at the ERA5 level pressures) as a height in
    physics.py's atmosphere, so a balloon at pressure p reads BLE's wind at p"""
    p = np.array([era5.level_pressure_pa(int(k)) for k in levels])
    return np.asarray(physics.height_at_pressure(jnp.asarray(p, jnp.float32))) / 1000.0


def load_patch(path) -> wind.Wind:
    """A ble-env record as (truth, forecast): truth = VAE + BLE's noise, forecast = the VAE field (BLE's convention),
    levels at their BLE pressures, latitudes padded with outer nodes repeating the box edge (BLE's clamping)"""
    with np.load(path) as f:
        if "forecast_u" not in f.files:
            raise ValueError(f"not a ble-env record (no forecast): {path}")
        alt = ble_altitudes(f["model_level"])
        hours, lat, lon = (np.asarray(f[k], np.float64) for k in ("hours", "latitude", "longitude"))
        fields = [np.stack([f[p + "u"], f[p + "v"]], -1) for p in ("", "forecast_")]
    order = np.argsort(alt)
    out = []
    for uv in fields:
        uv = uv[:, order]
        uv = np.concatenate([uv[:, :, :1], uv, uv[:, :, -1:]], axis=2)
        out.append(WindField(*(jnp.asarray(a, jnp.float32) for a in (hours, alt[order], np.r_[-PAD_LAT, lat, PAD_LAT], lon, uv))))
    return wind.Wind(*out)


class PatchSet:
    def __init__(self, paths):
        self.paths = paths
        self.read = lru_cache(maxsize=12)(load_patch)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.read(self.paths[i])


def ble_launches(patch_seed: int, n: int, first_seed: int) -> station_env.PhysMissions:
    """n launches BLE's way at the patch's box centre: 200 Beta(1.2, 2) km off at a uniform bearing, pressure uniform on
    [6,500 Pa, the 50,000 ft floor], a uniform date and time in 2011-2014 (BLE's sample_time). Hour 0 of the patch"""
    rng = np.random.default_rng([patch_seed, first_seed, 0xB1E])
    r = BLE_START_KM * rng.beta(BLE_ALPHA, BLE_BETA, n)
    theta = rng.uniform(0.0, 2 * np.pi, n)
    lat = r * np.sin(theta) / KM_PER_DEG
    lon = 180.0 + r * np.cos(theta) / KM_PER_DEG
    floor_pa = float(physics.pressure_at_height(jnp.asarray(physics.MIN_ALTITUDE_M)))
    p = rng.uniform(BLE_MIN_PA, floor_pa, n)
    km = np.asarray(physics.height_at_pressure(jnp.asarray(p, jnp.float32))) / 1000.0
    begin, end = dt.datetime(2011, 1, 1), dt.datetime(2014, 12, 31)
    t = [begin + dt.timedelta(seconds=int(s)) for s in rng.integers(0, int((end - begin).total_seconds()), n)]
    day = np.array([x.timetuple().tm_yday + (x.hour * 3600 + x.minute * 60 + x.second) / 86400.0 for x in t])
    f = lambda a: jnp.asarray(a, jnp.float32)
    return station_env.PhysMissions(State(f(lat), f(lon), f(km), f(np.zeros(n))), f(np.zeros(n)), f(np.full(n, 180.0)), f(day))


def patch_seed(path) -> int:
    with np.load(path) as f:
        return int(f["seed"])


# --- validation, every launch at once -------------------------------------------------------------------------------


def stacked_validator(winds, missions, config, env_config, env_fns):
    """values(params): TWR50 per validation launch, the same as train_transfer's loop over records (qrdqn.evaluate)
    but with the records stacked and flown in one vmap. Records with fewer launches are padded and the pads dropped"""
    n = max(int(m.station_lat.shape[0]) for m in missions)
    pad = lambda m: jax.tree.map(lambda a: jnp.concatenate([a, jnp.repeat(a[-1:], n - a.shape[0], 0)]), m)
    keep = np.concatenate([np.arange(n) < int(m.station_lat.shape[0]) for m in missions])
    stack = lambda xs: jax.tree.map(lambda *a: jnp.stack(a), *xs)
    truth, forecast, ms = stack([w.truth for w in winds]), stack([w.earlier for w in winds]), stack([pad(m) for m in missions])

    @jax.jit
    def values(params, truth, forecast, ms):  # the winds as arguments, not captured constants
        one = lambda t, f, m: qrdqn.evaluate(params, config, env_config, t, f, m, env_fns=env_fns)
        return jax.vmap(one)(truth, forecast, ms).reshape(-1)

    return lambda params: np.asarray(values(params, truth, forecast, ms))[keep]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("era5", "ble"))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", nargs="+", type=Path, required=True)
    ap.add_argument("--valid", nargs="+", type=Path, required=True)
    ap.add_argument("--table", type=Path, help="era5: v2's launch table directory")
    ap.add_argument("--steps", type=int, default=312_500)
    ap.add_argument("--chunk", type=int, default=40)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--train-missions", type=int, help="default: era5 41,728 (v2); ble 128 per patch")
    ap.add_argument("--valid-missions", type=int, help="default: era5 128; ble 1 per patch")
    ap.add_argument("--sigma-ms", type=float, help="the correction scale: era5 3.2 (v2), ble 1.0 (BLE's noise)")
    a = ap.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        ap.error(f"refusing to overwrite {a.out}")
    training, validation = [sorted(p.resolve(strict=True) for p in ps) for ps in (a.train, a.valid)]
    if set(training) & set(validation):
        ap.error("training and validation overlap")
    era = a.mode == "era5"
    train_missions = a.train_missions or (41_728 if era else 128 * len(training))
    valid_missions = a.valid_missions or (128 if era else len(validation))
    sigma = a.sigma_ms or (3.2 if era else BLE_SIGMA_MS)
    task = make_task("station_keeping", physics="ble")
    manifest = {"mode": a.mode, "seed": a.seed, "steps": a.steps, "chunk": a.chunk, "eval_every": a.eval_every,
                "config": SETUP_C._asdict(), "sigma_ms": sigma, "train_missions": train_missions, "valid_missions": valid_missions,
                "device": str(jax.devices()[0]), "jax_version": jax.__version__, "physics": "ble",
                "train": [{"file": str(p), "sha256": sha256(p)} for p in training],
                "valid": [{"file": str(p), "sha256": sha256(p)} for p in validation]}
    if era:
        days = (era5_days(training, lambda s: s[:4] not in ("2021", "2022")), era5_days(validation, lambda s: s.startswith("2021")))
        train_set, valid_set = Era5Set(training), Era5Set(validation)
        table = launch_table(a.table, training) if a.table else None
        launches, reward = None, False
        manifest.update(days=days, forecast="24h persistence rebuilt per window", reward="BalloonGym's (BLE's without power penalty)",
                        launch_table=None if table is None else {"dir": str(a.table.resolve()), "index_sha256": table.index_sha256})
    else:
        seeds_t, seeds_v = [patch_seed(p) for p in training], [patch_seed(p) for p in validation]
        if set(seeds_t) & set(seeds_v):
            ap.error("a patch seed is in both splits")
        train_set, valid_set, days, table = PatchSet(training), PatchSet(validation), None, None
        launches = (lambda i, s: ble_launches(seeds_t[i], len(s), int(s[0])), lambda i, s: ble_launches(seeds_v[i], len(s), int(s[0])))
        reward = True
        manifest.update(forecast="BLE's: forecast = VAE field, truth = VAE + BLE simplex noise (ble-env records)",
                        reward="BLE's perciatelli reward with its power penalty", start="BLE's: 200 Beta(1.2,2) km, uniform bearing, "
                        "pressure U[6500 Pa, 50,000 ft], date/time U[2011, 2014]", patch_seeds={"train": seeds_t, "valid": seeds_v})

    # validation flown all at once (train_transfer's own loop is kept for anything else)
    from balloongym.env import StationEnv
    from balloongym.train import VALIDATION_SEED_OFFSET, qr_for_step, transfer_seeds
    config = qr_for_step(SETUP_C, task.step_minutes)
    env_config = StationEnv.build(task, valid_set[0]).config._replace(sigma=sigma)
    groups = transfer_seeds(VALIDATION_SEED_OFFSET, valid_missions, len(validation))
    from balloongym.env import missions_for
    vm = []
    for i, (w, s) in enumerate(zip(valid_set, groups)):
        if era:
            m = missions_for(task, w, s)
            vm.append(station_env.PhysMissions(m.start, m.station_lat, m.station_lon, jnp.full(m.station_lat.shape, days[1][i], jnp.float32)))
        else:
            vm.append(launches[1](i, s))
    validate = stacked_validator([valid_set[i] for i in range(len(validation))], vm, config, env_config, station_env.ble_fns(reward))
    manifest["valid_launches"] = int(sum(m.station_lat.shape[0] for m in vm))

    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)

    def checkpoint(name, params):
        tmp = a.out / f".params_{name}.npz"
        np.savez(tmp, **{f"{i}_{j}": x for i, layer in enumerate(params) for j, x in enumerate(layer)})
        tmp.replace(a.out / f"params_{name}.npz")

    print(f"{a.mode} seed {a.seed}: {len(training)} training, {len(validation)} validation records, {manifest['valid_launches']} "
          f"validation launches on {manifest['device']}", flush=True)
    began = time.monotonic()
    with (a.out / "curve.jsonl").open("x") as output:
        def log(row):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
            if "validation_twr50" in row or row["vector_steps"] == a.chunk:
                print({k: v for k, v in row.items() if k != "validation_by_launch"}, flush=True)

        _, curve = train_transfer(task, train_set, valid_set, SETUP_C, seed=a.seed, steps=a.steps, chunk=a.chunk,
                                  eval_every=a.eval_every, train_missions=train_missions, valid_missions=valid_missions,
                                  sigma_ms=sigma, log=log, checkpoint=checkpoint, launch_table=table, days=days,
                                  launches=launches, ble_reward=reward, validate=validate)
    best = max((r for r in curve if "validation_twr50" in r), key=lambda r: r["validation_twr50"])
    summary = {"mode": a.mode, "seed": a.seed, "best_step": best["vector_steps"], "best_twr50": best["validation_twr50"],
               "last_twr50": curve[-1]["validation_twr50"], "transitions": curve[-1]["transitions"],
               "records_used": len({r["record_index"] for r in curve}), "minutes": (time.monotonic() - began) / 60}
    (a.out / "trained.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
