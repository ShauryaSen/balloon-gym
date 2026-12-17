"""BLE against ERA5 as training winds, with the same forecast error in both arms.

python scripts/transfer_matched.py build --ble records/ble_train_324/manifest.json \
    --era5 records/era5_train/era5_tropics_2019-{01,04,07}_l18_6h.npz --out records/matched
python scripts/transfer_matched.py train --data records/matched --source ble \
    --valid records/era5_val/*.npz --seed 1 --out runs/ble_matched-s1

`build` writes both arms' truth and one error array e from the simulator's GP (sigma 3.2 m/s). `train` flies
transfer_local.py's local-patch trainer with forecast = truth - e[index]. MATCHED.md says what is controlled.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import make_task  # noqa: E402
from balloongym.sim.belief import error_draws  # noqa: E402
from balloongym.sim.config import BeliefConfig  # noqa: E402
from balloongym.sim.dynamics import State, step  # noqa: E402
from balloongym.sim.wind import WindField  # noqa: E402
from scripts import transfer_local as local  # noqa: E402

SOURCES = ("ble", "era5")
PATCHES = 324
WINDOWS = ["2019-01", "2019-04", "2019-07"]  # the limited arm's
SHAPE = (len(local.HOURS), len(local.ALTITUDE_KM), len(local.OFFSETS_KM), len(local.OFFSETS_KM), 2)
LATITUDE = local.OFFSETS_KM / local.KM_PER_DEG
LONGITUDE = local.CENTRE_LON + LATITUDE
KERNEL = BeliefConfig(sigma=local.SIGMA_MS)


# --- the two truths -----------------------------------------------------------------------------------------------


def ble_truth(manifest_path: Path, count: int) -> tuple[np.ndarray, list[dict]]:
    """u, v at hours 0 to 48 of the first `count` noise-free VAE records. Nothing before hour 0 (mirrored, not
    BLE's) or after hour 48 (reflected) is read, and no stored forecast is accepted."""
    manifest = json.loads(manifest_path.read_text())
    if manifest["source"] != "ble_vae":
        raise ValueError("need transfer_ble.py --variant vae records (noise-free, no stored forecast)")
    segments = manifest["segments"][:count]
    if len(segments) < count or len({s["seed"] for s in segments}) != count:
        raise ValueError(f"need {count} BLE records with distinct seeds")
    truth, entries = np.empty((count, *SHAPE), np.float32), []
    for n, segment in enumerate(segments):
        path = manifest_path.parent / segment["file"]
        with np.load(path) as f:
            if json.loads(str(f["source"]))["variant"] != "vae" or "forecast_u" in f.files or "forecast_v" in f.files:
                raise ValueError(f"not a noise-free vae record: {path}")
            hours, altitude = f["hours"].astype(float), f["altitude_km"].astype(float)
            at = np.searchsorted(hours, local.HOURS)
            flip = slice(None, None, -1 if altitude[0] > altitude[-1] else 1)
            if (not np.array_equal(hours[at], local.HOURS) or not np.allclose(altitude[flip], local.ALTITUDE_KM, atol=1e-3)
                    or not np.allclose(f["latitude"], LATITUDE, atol=1e-6) or not np.allclose(f["longitude"], LONGITUDE, atol=1e-6)):
                raise ValueError(f"not the BLE 1,000 km box: {path}")
            truth[n] = np.stack([f[name][at][:, flip] for name in ("u", "v")], axis=-1)
        entries.append({"file": str(path), "sha256": local.sha256(path), "seed": segment["seed"]})
    return truth, entries


def era5_truth(paths: list[Path], count: int, patch_seed: int) -> tuple[np.ndarray, list[dict]]:
    """`count` patches from the three 2019 windows, cut by transfer_local.era5_patches. Its persistence forecast is
    dropped here."""
    months = []
    for path in paths:
        with np.load(path) as f:
            stamp = str(f["start_time"]) if "start_time" in f.files else ""
        found = re.search(r"\d{4}-\d{2}", stamp or path.name)
        months.append(found.group() if found else path.name)
    if sorted(months) != WINDOWS:
        raise ValueError(f"--era5 takes the windows {WINDOWS}, got {months}")
    if count % len(WINDOWS):
        raise ValueError("--patches must divide equally among the three windows")
    paths = [p for _, p in sorted(zip(months, paths))]  # the order given must not change the patches
    patches, entries = local.era5_patches(paths, count, patch_seed)
    return np.array(patches.truth.uv, np.float32), entries


# --- the shared forecast error ------------------------------------------------------------------------------------


def forecast_errors(count: int, error_seed: int) -> np.ndarray:
    """One draw per index of the simulator's GP (sim.belief: Matern 5/2 over 544 km and 1.3 km, 3/2 over 9.1 h) on
    the local grid, at sigma 3.2 and not rescaled per patch. It reads no wind. Drawn on the CPU."""
    with jax.default_device(jax.devices("cpu")[0]):
        axes = [jnp.asarray(a, jnp.float32) for a in (local.HOURS, local.ALTITUDE_KM, LATITUDE, LONGITUDE)]
        grid = WindField(*axes, jnp.zeros(SHAPE, jnp.float32))
        draw = jax.jit(lambda key: error_draws(KERNEL, key, grid, 1)[0])
        key = jax.random.key(error_seed)
        return np.stack([np.asarray(draw(jax.random.fold_in(key, n)), np.float32) for n in range(count)])


# --- checks -------------------------------------------------------------------------------------------------------


def _matern(order: float, r: float) -> float:
    a = np.sqrt(2 * order) * r
    return float((1 + a + (a**2 / 3 if order == 2.5 else 0)) * np.exp(-a))


def error_checks(error: np.ndarray) -> dict:
    """The draws' size and correlations beside what the kernel says they should be"""
    e = error.astype(np.float64)
    power = np.mean(e**2)
    patch = np.sqrt(np.mean(e**2, axis=(1, 2, 3, 4, 5)))
    corr = lambda a, b: float(np.mean(a * b) / power)  # noqa: E731
    node_km = local.OFFSETS_KM[1] - local.OFFSETS_KM[0]
    return {
        "rms_ms": float(np.sqrt(power)), "target_ms": local.SIGMA_MS, "mean_ms": float(e.mean()),
        "rms_u_v_ms": np.sqrt(np.mean(e**2, axis=(0, 1, 2, 3, 4))).tolist(),
        "rms_by_hour_ms": np.sqrt(np.mean(e**2, axis=(0, 2, 3, 4, 5))).tolist(),
        "patch_rms_min_median_max_ms": [float(patch.min()), float(np.median(patch)), float(patch.max())],
        "corr_6h": corr(e[:, 1:], e[:, :-1]), "corr_6h_kernel": _matern(1.5, 6.0 / KERNEL.hours),
        "corr_250km_east": corr(e[..., 5:, :], e[..., :-5, :]), "corr_250km_east_kernel": _matern(2.5, 5 * node_km / KERNEL.horizontal_km),
        "corr_one_level": corr(e[:, :, 1:], e[:, :, :-1]),
        "corr_one_level_kernel": float(np.mean([_matern(2.5, dz / KERNEL.altitude_km) for dz in np.diff(local.ALTITUDE_KM)])),
    }


def coast_exit_fraction(truth: np.ndarray) -> float:
    """The share of patches whose edge a balloon from the centre reaches in 48 h if it holds the middle altitude"""
    axes = [jnp.asarray(a, jnp.float32) for a in (local.HOURS, local.ALTITUDE_KM, LATITUDE, LONGITUDE)]
    start = local.patch_missions(1).start
    start = State(*(x[0] for x in start))

    def one(uv):
        field = WindField(*axes, uv)

        def move(state, _):
            state = step(field, state, 0.0, 0.05)
            out = ((state.lat <= field.lat[0]) | (state.lat >= field.lat[-1])
                   | (state.lon <= field.lon[0]) | (state.lon >= field.lon[-1]))
            return state, out

        return jnp.any(jax.lax.scan(move, start, None, length=960)[1])

    out = jax.lax.map(one, jnp.asarray(truth), batch_size=16)
    return float(np.mean(np.asarray(out)))


def arm_checks(truth: np.ndarray, error: np.ndarray) -> dict:
    """The error each arm ends up with after float32 subtraction, and what still differs between the arms"""
    u = truth.astype(np.float64)
    forecast = truth - error
    realised = (truth - forecast).astype(np.float64)
    return {
        "forecast_error_rms_ms": float(np.sqrt(np.mean(realised**2))),
        "forecast_minus_shared_error_max_ms": float(np.abs(realised - error).max()),
        "corr_error_truth": float(np.corrcoef(error.ravel(), truth.ravel())[0, 1]),
        "mean_speed_ms": float(np.mean(np.linalg.norm(u, axis=-1))),
        "level_difference_rms_ms": float(np.sqrt(np.mean(np.diff(u, axis=2) ** 2))),
        "change_6h_rms_ms": float(np.sqrt(np.mean(np.diff(u, axis=1) ** 2))),
        "coast_box_exit_fraction": coast_exit_fraction(truth),
    }


# --- build and train ----------------------------------------------------------------------------------------------


def build(ble_manifest: Path, era5_paths: list[Path], out: Path, count: int = PATCHES, patch_seed: int = 0,
          error_seed: int = 0) -> dict:
    if count <= 0:
        raise ValueError("--patches must be positive")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"refusing to overwrite {out}")
    truths, entries = {}, {}
    truths["ble"], entries["ble"] = ble_truth(ble_manifest, count)
    truths["era5"], entries["era5"] = era5_truth(era5_paths, count, patch_seed)
    error = forecast_errors(count, error_seed)
    manifest = {
        "patches": count, "patch_seed": patch_seed, "error_seed": error_seed, "sigma_ms": local.SIGMA_MS,
        "kernel": {"horizontal_km": KERNEL.horizontal_km, "altitude_km": KERNEL.altitude_km, "hours": KERNEL.hours,
                   "n_features": KERNEL.n_features},
        "error_sha256": hashlib.sha256(error.tobytes()).hexdigest(), "train": entries,
        "checks": {"error": error_checks(error), **{s: arm_checks(truths[s], error) for s in SOURCES}},
    }
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "matched.npz", error=error, truth_ble=truths["ble"], truth_era5=truths["era5"])
    manifest["data_sha256"] = local.sha256(out / "matched.npz")
    with (out / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def load_arm(data: Path, source: str) -> tuple[local.wind.Wind, dict]:
    """One arm's patches as the trainer takes them: truth, and truth - error as the forecast"""
    manifest = json.loads((data / "manifest.json").read_text())
    if local.sha256(data / "matched.npz") != manifest["data_sha256"]:
        raise ValueError("matched.npz differs from its manifest")
    with np.load(data / "matched.npz") as f:
        truth, error = f[f"truth_{source}"], f["error"]
    return local.stack(truth, truth - error), manifest


def train(a: argparse.Namespace) -> None:
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError(f"refusing to overwrite {a.out}")
    validation = sorted(p.resolve(strict=True) for p in a.valid)
    if a.valid_missions == 128 and len(validation) != 12:
        raise ValueError("the global arms' 128 launches need all 12 records of 2021")
    valid_info = local.panel(validation, True, a.valid_missions)
    patches, built = load_arm(a.data, a.source)
    name = f"{a.source}_matched"
    error = float(jnp.sqrt(jnp.mean((patches.truth.uv - patches.earlier.uv) ** 2)))
    manifest = {
        "source": name, "seed": a.seed, "data": str(a.data.resolve()), "data_sha256": built["data_sha256"],
        "error_sha256": built["error_sha256"], "patches": built["patches"], "valid": valid_info, "steps": a.steps,
        "chunk": a.chunk, "eval_every": a.eval_every, "config": local.SETUP_C._asdict(), "device": str(jax.devices()[0]),
        "jax_version": jax.__version__, "task": "station_keeping", "sigma_ms": local.SIGMA_MS,
        "train_forecast": "truth minus a GP draw, the same per patch index in both arms",
        "train_forecast_error_rms_ms": error, "valid_forecast": "24h persistence", "score": "TWR50", "episode_hours": 48,
        "out_of_domain": "truncate the training episode at the box edge; validation and test are not boxed",
    }
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)
    (a.out / "config.json").write_text(json.dumps(local.SETUP_C._asdict()))

    def checkpoint(which, params):
        tmp = a.out / f".params_{which}.npz"
        np.savez(tmp, **{f"{i}_{j}": x for i, layer in enumerate(params) for j, x in enumerate(layer)})
        tmp.replace(a.out / f"params_{which}.npz")

    print(f"{name} seed {a.seed}, {built['patches']} patches, forecast error {error:.2f} m/s, on {manifest['device']}", flush=True)
    with (a.out / "curve.jsonl").open("x") as output:
        def log(row):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
            if "validation_twr50" in row or row["vector_steps"] == a.chunk:
                print({k: v for k, v in row.items() if k != "validation_by_launch"}, flush=True)

        curve = local.train_local(make_task("station_keeping"), patches, local.RecordSet(validation), local.SETUP_C,
                                  seed=a.seed, steps=a.steps, chunk=a.chunk, eval_every=a.eval_every,
                                  valid_missions=a.valid_missions, log=log, checkpoint=checkpoint)
    best = max((r for r in curve if "validation_twr50" in r), key=lambda r: r["validation_twr50"])
    summary = {"source": name, "seed": a.seed, "best_step": best["vector_steps"], "best_twr50": best["validation_twr50"],
               "last_twr50": curve[-1]["validation_twr50"], "transitions": curve[-1]["transitions"],
               "episode_ends": sum(r["episode_ends"] for r in curve), "box_exits": sum(r["box_exits"] for r in curve)}
    (a.out / "trained.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build", help="write both arms' patches and the shared error, once")
    b.add_argument("--ble", type=Path, required=True, help="manifest.json from transfer_ble.py --variant vae")
    b.add_argument("--era5", nargs=3, type=Path, required=True, help="the 2019 Jan, Apr, Jul global records")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--patches", type=int, default=PATCHES)
    b.add_argument("--patch-seed", type=int, default=0)
    b.add_argument("--error-seed", type=int, default=0)
    t = commands.add_parser("train", help="train one arm with one seed")
    t.add_argument("--data", type=Path, required=True, help="build's --out")
    t.add_argument("--source", choices=SOURCES, required=True)
    t.add_argument("--valid", nargs="+", type=Path, required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--steps", type=int, default=312500)
    t.add_argument("--chunk", type=int, default=40)
    t.add_argument("--eval-every", type=int, default=5000)
    t.add_argument("--valid-missions", type=int, default=128)
    a = parser.parse_args(argv)
    try:
        if a.command == "build":
            manifest = build(a.ble.resolve(strict=True), [p.resolve(strict=True) for p in a.era5], a.out, a.patches,
                             a.patch_seed, a.error_seed)
            print(json.dumps({"error_sha256": manifest["error_sha256"], **manifest["checks"]}, indent=2))
        else:
            train(a)
    except ValueError as problem:
        parser.error(str(problem))


if __name__ == "__main__":
    main()
