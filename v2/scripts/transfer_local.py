"""Train a station policy on local 1,000 km, 48 h wind patches: BLE's forecast and noise, or ERA5 cut the same way.

python scripts/transfer_local.py --source ble --ble-manifest records/ble_env/manifest.json \
    --valid records/era5_val/*.npz --seed 1 --out runs/ble_local-s1
python scripts/transfer_local.py --source era5 --train records/era5_train/*.npz \
    --valid records/era5_val/*.npz --seed 1 --out runs/era5_local-s1

Each training episode draws one patch. Selection is transfer_train.py's: 128 launches on global 2021 ERA5, and
transfer_eval.py scores the checkpoints. LOCAL.md says what is and is not equal between the two sources.
"""

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import make_task, wind  # noqa: E402
from balloongym.env import StationEnv, missions_for  # noqa: E402
from balloongym.era5 import LEVELS, level_altitude_km  # noqa: E402
from balloongym.sim import qrdqn, station_env  # noqa: E402
from balloongym.sim.dynamics import State  # noqa: E402
from balloongym.sim.wind import WindField  # noqa: E402
from balloongym.train import VALIDATION_SEED_OFFSET, qr_for_step, transfer_seeds  # noqa: E402
from scripts.transfer_train import SETUP_C, RecordSet, describe, panel  # noqa: E402

SIGMA_MS = 3.2
HALF_KM = 500.0
OFFSETS_KM = np.linspace(-HALF_KM, HALF_KM, 21)  # BLE's own horizontal nodes
KM_PER_DEG = float(np.radians(1.0) * 6371.0)
HOURS = np.arange(0.0, 49.0, 6.0)  # the episode, and no frame outside it
LAG = 4  # frames in 24 h
ALTITUDE_KM = np.array([level_altitude_km(k) for k in LEVELS])[::-1].copy()  # ascending
CENTRE_LON = 180.0
CENTRE_LAT_MAX = 10.0  # ERA5 patch centres: the test launch band


# --- patches ------------------------------------------------------------------------------------------------------


def stack(truth: np.ndarray, forecast: np.ndarray) -> wind.Wind:
    """(patch, time, altitude, lat, lon, 2) arrays as a Wind in the common local frame, centred on (0, 180)"""
    for name, x in (("truth", truth), ("forecast", forecast)):
        if not np.isfinite(x).all() or np.abs(x).max() >= 200:
            raise ValueError(f"implausible {name} winds")
    axes = [jnp.asarray(a, jnp.float32) for a in (HOURS, ALTITUDE_KM, OFFSETS_KM / KM_PER_DEG, CENTRE_LON + OFFSETS_KM / KM_PER_DEG)]
    return wind.Wind(WindField(*axes, jnp.asarray(truth)), WindField(*axes, jnp.asarray(forecast)))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ble_patches(manifest_path: Path, count: int) -> tuple[wind.Wind, list[dict]]:
    """The first `count` records of a `transfer_ble.py --variant ble-env` manifest, hours 0 to 48 only.

    The vae variant is refused: it has no forecast, and BLE has no wind before hour 0 to build persistence from
    (the adapter mirrors the field in time there, so a 24 h persistence forecast would hold future truth).
    """
    manifest = json.loads(manifest_path.read_text())
    if manifest["source"] != "ble_env":
        raise ValueError("BLE training needs transfer_ble.py --variant ble-env (its own forecast and noise)")
    segments = manifest["segments"][:count]
    if len(segments) < count:
        raise ValueError(f"--patches {count} but the BLE manifest has {len(segments)} records")
    truth, forecast, entries = [], [], []
    for segment in segments:
        path = manifest_path.parent / segment["file"]
        with np.load(path) as f:
            if json.loads(str(f["source"]))["variant"] != "ble-env":
                raise ValueError(f"not a ble-env record: {path}")
            hours, altitude = f["hours"].astype(float), f["altitude_km"].astype(float)
            at = np.searchsorted(hours, HOURS)
            flip = slice(None, None, -1 if altitude[0] > altitude[-1] else 1)
            if (not np.array_equal(hours[at], HOURS) or not np.allclose(altitude[flip], ALTITUDE_KM, atol=1e-3)
                    or not np.allclose(f["latitude"], OFFSETS_KM / KM_PER_DEG, atol=1e-6)
                    or not np.allclose(f["longitude"], CENTRE_LON + OFFSETS_KM / KM_PER_DEG, atol=1e-6)):
                raise ValueError(f"not the BLE 1,000 km box: {path}")
            for names, into in ((("u", "v"), truth), (("forecast_u", "forecast_v"), forecast)):
                into.append(np.stack([f[n][at][:, flip] for n in names], axis=-1).astype(np.float32))
        entries.append({"file": str(path), "sha256": sha256(path), "seed": segment["seed"]})
    return stack(np.stack(truth), np.stack(forecast)), entries


def era5_patches(paths: list[Path], count: int, patch_seed: int) -> tuple[wind.Wind, list[dict]]:
    """`count` patches cut from global ERA5 records, spread evenly over them. Truth is ERA5 at hours 0 to 48,
    the forecast ERA5 24 h earlier at the same place: real frames, never held or mirrored."""
    infos = [describe(path, False) for path in paths]  # refuses 2021 and 2022, requires a global 1 degree grid
    for path, info in zip(paths, infos):
        if "era5" not in (info["source"] or path.name).lower():
            raise ValueError(f"not an ERA5 record: {path}")
    rng = np.random.default_rng([patch_seed, 0x9A7C4])
    order = rng.permutation(len(paths))
    entries = []
    for n in range(count):
        r = int(order[n % len(paths)])
        frames = len(infos[r]["hours"])
        first = int(rng.integers(LAG, frames - len(HOURS) + 1))
        entries.append({"file": str(paths[r]), "sha256": infos[r]["sha256"], "record": r, "first_frame": first,
                        "start_hours": infos[r]["hours"][first], "centre_lat": float(rng.uniform(-CENTRE_LAT_MAX, CENTRE_LAT_MAX)),
                        "centre_lon": float(rng.uniform(0, 360))})
    truth = np.empty((count, len(HOURS), len(ALTITUDE_KM), len(OFFSETS_KM), len(OFFSETS_KM), 2), np.float32)
    forecast = np.empty_like(truth)
    for r, path in enumerate(paths):
        mine = [n for n, e in enumerate(entries) if e["record"] == r]
        if not mine:
            continue
        with np.load(path) as f:
            altitude, lat = f["altitude_km"].astype(float), f["latitude"].astype(float)
            levels, rows = np.argsort(altitude), np.argsort(lat)
            if not np.allclose(altitude[levels], ALTITUDE_KM, atol=1e-3):
                raise ValueError(f"not ERA5 model levels 49 to 66: {path}")
            lat = lat[rows]
            uv = np.stack([f["u"], f["v"]], axis=-1)[:, levels][:, :, rows]
        for n in mine:
            e = entries[n]
            y = e["centre_lat"] + OFFSETS_KM / KM_PER_DEG - lat[0]  # in grid cells: 1 degree
            x = (e["centre_lon"] + OFFSETS_KM / (KM_PER_DEG * np.cos(np.radians(e["centre_lat"])))) % 360.0
            j, i = np.floor(y).astype(int), np.floor(x).astype(int)
            wy = (y - j).astype(np.float32)[:, None, None]
            wx = (x - i).astype(np.float32)[:, None]
            block = uv[e["first_frame"] - LAG:e["first_frame"] + len(HOURS)].astype(np.float32)
            south, north = block[:, :, j], block[:, :, j + 1]
            across = south * (1 - wy) + north * wy  # (time, altitude, 21, 360, 2)
            patch = across[:, :, :, i % 360] * (1 - wx) + across[:, :, :, (i + 1) % 360] * wx
            truth[n], forecast[n] = patch[LAG:], patch[:len(HOURS)]
    return stack(truth, forecast), entries


def patch_missions(count: int) -> qrdqn.Missions:
    """One launch per patch: on the station at the patch's centre, middle altitude, hour 0. The station is always
    at (0, 180), so `station_lat` carries the patch's index instead (read back by LocalEnv's reset)."""
    full = lambda x: jnp.full(count, x, jnp.float32)
    start = State(full(0.0), full(CENTRE_LON), full(0.5 * (ALTITUDE_KM[0] + ALTITUDE_KM[-1])), full(0.0))
    return qrdqn.Missions(start, jnp.arange(count), jnp.zeros(count))


# --- the environment on a stack of patches ------------------------------------------------------------------------


class LocalState(NamedTuple):
    env: station_env.EnvState
    patch: jax.Array

    @property
    def balloon(self):
        return self.env.balloon


def one(field: WindField, patch: jax.Array) -> WindField:
    return field._replace(uv=field.uv[patch])


def reset(config, start, patch, _unused):
    return LocalState(station_env.reset(config, start, 0.0, CENTRE_LON), jnp.asarray(patch, jnp.int32))


def observe(config, forecast, s):
    return station_env.observe(config, one(forecast, s.patch), s.env)


def env_step(config, truth, forecast, s, action):
    """station_env's step in this episode's patch. A balloon that reaches the box's edge (the simulator holds it
    there) ends the episode as a truncation: the return bootstraps from the edge, and no wind outside the box is read."""
    truth, forecast = one(truth, s.patch), one(forecast, s.patch)
    e, obs, reward, end = station_env.env_step(config, truth, forecast, s.env, action)
    b = e.balloon
    out = (b.lat <= truth.lat[0]) | (b.lat >= truth.lat[-1]) | (b.lon <= truth.lon[0]) | (b.lon >= truth.lon[-1])
    return LocalState(e, s.patch), obs, reward, end | out


def local_qrdqn():
    """A private copy of the simulator's trainer that flies this file's environment; the shared module is untouched"""
    spec = importlib.util.spec_from_file_location("balloongym_local_qrdqn", qrdqn.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.env = SimpleNamespace(**(vars(station_env) | {"reset": reset, "observe": observe, "env_step": env_step}))
    return module


def count_ends(replay, steps: int) -> tuple[int, int]:
    """(episodes ended, of them at the box's edge) in the last `steps` vector steps, read from the replay: the last
    observation holds the distance to the station (d / (d + 250)) and the heading to it"""
    rows = (int(replay.written) - 1 - np.arange(min(steps, replay.end.shape[0]))) % replay.end.shape[0]
    end = np.asarray(replay.end[rows])
    obs = np.asarray(replay.next_obs[rows][..., 1:4])
    d = 250.0 * obs[..., 2] / (1.0 - obs[..., 2])
    edge = d * np.maximum(np.abs(obs[..., 0]), np.abs(obs[..., 1])) >= 0.99 * HALF_KM
    return int(end.sum()), int((end & edge).sum())


# --- training -----------------------------------------------------------------------------------------------------


def train_local(task, patches: wind.Wind, validation, config, *, seed: int, steps: int, chunk: int = 40, eval_every: int = 5000,
                valid_missions: int = 128, log=print, checkpoint=None) -> list[dict]:
    """train.train_transfer with every episode drawing its own patch. Validation is train_transfer's."""
    if (task.name != "station_keeping" or task.n_balloons != 1 or task.physics != "kinematic"
            or task.sharing != "shared" or task.starts != "spread"):
        raise ValueError("transfer requires a single kinematic station balloon with spread starts")
    if min(steps, chunk, eval_every) <= 0:
        raise ValueError("invalid training budget")
    config = qr_for_step(config, task.step_minutes)
    env = StationEnv.build(task, validation[0]).config._replace(sigma=SIGMA_MS)

    def prepare(record, seeds):
        if not np.allclose(np.asarray(record.truth.altitude_km), ALTITUDE_KM, atol=1e-3):
            raise ValueError("validation records must share the patches' altitude grid")
        return missions_for(task, record, seeds)

    groups = transfer_seeds(VALIDATION_SEED_OFFSET, valid_missions, len(validation))
    cases = [prepare(record, seeds) for record, seeds in zip(validation, groups)]
    missions = patch_missions(patches.truth.uv.shape[0])
    start, run, _ = local_qrdqn().make(config, env, *patches, missions, dynamic=True)

    @jax.jit
    def score(params, record, launches):
        return qrdqn.evaluate(params, config, env, record.truth, record.earlier, launches)

    key = jax.random.key(seed)
    carry = start(jax.random.fold_in(key, 0), patches.earlier, missions)
    curve, best, done, began = [], -1.0, 0, time.monotonic()
    while done < steps:
        size = min(chunk, steps - done, eval_every - done % eval_every)
        carry, (reward, loss) = run(carry, jax.random.fold_in(key, done + 1), size, *patches, missions)
        done += size
        ends, exits = count_ends(carry[1], size)
        row = {"vector_steps": done, "transitions": done * config.envs, "reward": float(jnp.mean(reward)),
               "loss": float(loss[-1]), "episode_ends": ends, "box_exits": exits}
        if not np.isfinite([row["reward"], row["loss"]]).all():
            raise FloatingPointError("nonfinite training reward or loss")
        if done % eval_every == 0 or done == steps:
            values = np.concatenate([np.asarray(score(carry[0].params, w, m)) for w, m in zip(validation, cases)])
            if not np.all((values >= 0) & (values <= 1)):
                raise FloatingPointError("invalid validation scores")
            row["validation_twr50"] = float(values.mean(dtype=np.float64))
            row["validation_by_launch"] = values.tolist()
            if row["validation_twr50"] > best:
                best = row["validation_twr50"]
                if checkpoint is not None:
                    checkpoint("best", jax.device_get(carry[0].params))
        row["minutes"] = (time.monotonic() - began) / 60
        curve.append(row)
        log(row)
    if checkpoint is not None:
        checkpoint("last", jax.device_get(carry[0].params))
    return curve


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=("ble", "era5"), required=True)
    parser.add_argument("--ble-manifest", type=Path, help="manifest.json from transfer_ble.py --variant ble-env")
    parser.add_argument("--train", nargs="+", type=Path, help="global ERA5 records to cut patches from")
    parser.add_argument("--valid", nargs="+", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--patches", type=int, default=512, help="the same number for both sources")
    parser.add_argument("--patch-seed", type=int, default=0, help="which ERA5 patches, independent of --seed")
    parser.add_argument("--steps", type=int, default=312500)
    parser.add_argument("--chunk", type=int, default=40)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--valid-missions", type=int, default=128)
    a = parser.parse_args(argv)
    if (a.source == "ble") != bool(a.ble_manifest) or (a.source == "era5") != bool(a.train):
        parser.error("--source ble takes --ble-manifest only; --source era5 takes --train only")
    if a.patches <= 0:
        parser.error("--patches must be positive")
    if a.out.exists() and any(a.out.iterdir()):
        parser.error(f"refusing to overwrite {a.out}")

    validation = sorted(p.resolve(strict=True) for p in a.valid)
    valid_info = panel(validation, True, a.valid_missions)
    if a.source == "ble":
        patches, entries = ble_patches(a.ble_manifest.resolve(strict=True), a.patches)
    else:
        patches, entries = era5_patches(sorted(p.resolve(strict=True) for p in a.train), a.patches, a.patch_seed)
    name = f"{a.source}_local"
    error = float(jnp.sqrt(jnp.mean((patches.truth.uv - patches.earlier.uv) ** 2)))
    manifest = {
        "source": name, "seed": a.seed, "patch_seed": a.patch_seed if a.source == "era5" else None, "train": entries,
        "valid": valid_info, "steps": a.steps, "chunk": a.chunk, "eval_every": a.eval_every, "config": SETUP_C._asdict(),
        "device": str(jax.devices()[0]), "jax_version": jax.__version__, "task": "station_keeping", "sigma_ms": SIGMA_MS,
        "train_forecast": "BLE field, truth adds BLE simplex noise" if a.source == "ble" else "ERA5 24h persistence",
        "train_forecast_error_rms_ms": error, "valid_forecast": "24h persistence", "score": "TWR50", "episode_hours": 48,
        "patch": {"half_width_km": HALF_KM, "nodes": len(OFFSETS_KM), "hours": HOURS.tolist()},
        "out_of_domain": "truncate the training episode at the box edge; validation and test are not boxed",
    }
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)
    (a.out / "config.json").write_text(json.dumps(SETUP_C._asdict()))

    def checkpoint(which, params):
        tmp = a.out / f".params_{which}.npz"
        np.savez(tmp, **{f"{i}_{j}": x for i, layer in enumerate(params) for j, x in enumerate(layer)})
        tmp.replace(a.out / f"params_{which}.npz")

    print(f"{name} seed {a.seed}, {a.patches} patches, forecast error {error:.2f} m/s, on {manifest['device']}", flush=True)
    with (a.out / "curve.jsonl").open("x") as output:
        def log(row):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
            if "validation_twr50" in row or row["vector_steps"] == a.chunk:
                print({k: v for k, v in row.items() if k != "validation_by_launch"}, flush=True)

        curve = train_local(make_task("station_keeping"), patches, RecordSet(validation), SETUP_C, seed=a.seed, steps=a.steps,
                            chunk=a.chunk, eval_every=a.eval_every, valid_missions=a.valid_missions, log=log,
                            checkpoint=checkpoint)
    best = max((r for r in curve if "validation_twr50" in r), key=lambda r: r["validation_twr50"])
    summary = {"source": name, "seed": a.seed, "best_step": best["vector_steps"], "best_twr50": best["validation_twr50"],
               "last_twr50": curve[-1]["validation_twr50"], "transitions": curve[-1]["transitions"],
               "episode_ends": sum(r["episode_ends"] for r in curve), "box_exits": sum(r["box_exits"] for r in curve)}
    (a.out / "trained.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
