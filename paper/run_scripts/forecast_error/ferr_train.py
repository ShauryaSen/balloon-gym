"""ferr1 copy of v2's transfer_train.py. Only change: --error-dir/--error-sigma replace the 24 h persistence
forecast of every training and validation record by truth - (sigma / 3.2) * e (scripts/ferr_common.py). Correction
scale (--sigma-ms) unchanged at 3.2.

Train a station policy, select on 2021 ERA5, and leave the entire test year to the evaluator.

python scripts/transfer_train.py --source era5 --seed 1 --out runs/era5-s1 \
    --train records/era5_train/*.npz --valid records/era5_val/*.npz

Training and validation files use the BalloonGym wind record format. A file contains
one contiguous weather window. Partial validation panels are supported for pilots.
"""
import argparse
import hashlib
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ferr_common import stored_error_wind  # noqa: E402

from balloongym import make_task, records, wind
from balloongym.env import TRAIN_SEED_OFFSET
from balloongym.sim.qrdqn import QRConfig
from balloongym.train import VALIDATION_SEED_OFFSET, train_transfer, transfer_seeds

SETUP_C = QRConfig(layers=3, hidden=256, learning_rate=5e-5)


def describe(path, valid):
    with np.load(path) as f:
        source = str(f["source"]) if "source" in f else ""
        stamp = str(f["start_time"]) if "start_time" in f else ""
        hours = np.asarray(f["hours"], float)
        altitude = np.sort(f["altitude_km"].astype(np.float32))
        lat = np.sort(f["latitude"])
        lon = np.sort(f["longitude"])
    if valid and not ("era5" in (source or path.name).lower() and (stamp.startswith("2021-") if stamp else "2021" in path.name)):
        raise ValueError(f"validation requires ERA5 2021: {path}")
    if not valid and (re.search(r"20(?:21|22)", stamp[:4]) or re.search(r"(?<!\d)20(?:21|22)(?!\d)", path.name)):
        raise ValueError(f"reserved year in training: {path}")
    if (hours.size < 2 or not np.isfinite(hours).all() or hours[-1] - hours[0] < 84 or not np.allclose(np.diff(hours), 6)
            or len(altitude) != 18 or not np.all(np.diff(altitude) > 0) or lat[0] > -25 or lat[-1] < 25
            or not np.allclose(np.diff(lat), 1) or not np.array_equal(lon, np.arange(360))):
        raise ValueError(f"need global 0..359 longitude, 1 degree, +/-25 or wider, 18 levels, 6h cadence, >=84h: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return {"file": str(path), "sha256": digest.hexdigest(), "source": source, "start_time": stamp, "hours": hours.tolist(),
                "altitude_km": altitude.tolist(), "latitude": [float(lat[0]), float(lat[-1])]}


def panel(paths, valid, count):
    offset = VALIDATION_SEED_OFFSET if valid else TRAIN_SEED_OFFSET
    groups = transfer_seeds(offset, count, len(paths))
    entries = []
    for path, seeds in zip(paths, groups):
        info = describe(path, valid)
        info["launch_seeds"] = seeds
        info["start_hours"] = [records.start_hours(s, 48, np.array(info["hours"])) for s in seeds]
        entries.append(info)
    return entries


class RecordSet:
    """Keep at most twelve records resident per split, independent of the archive size."""
    def __init__(self, paths, error_dir, error_sigma):
        self.paths = paths
        self.error_dir, self.error_sigma = error_dir, error_sigma
        self.read = lru_cache(maxsize=12)(self._read)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.read(self.paths[i])

    def _read(self, path):
        # ferr1: the stored-error forecast at error_sigma (never the record's own forecast fields)
        w = stored_error_wind(path, self.error_dir, self.error_sigma)
        if not bool(jax.numpy.isfinite(w.truth.uv).all() and jax.numpy.isfinite(w.earlier.uv).all()):
            raise ValueError(f"invalid wind values in {path}")
        return w


def launch_table(directory, train_info):
    """v2: load window i's launches from scripts/v2_draw.py's table, checking record, seeds and file hashes."""
    from balloongym.sim.qrdqn import Missions, State
    raw = (directory / "index.json").read_bytes()
    index = json.loads(raw)
    if len(index["windows"]) != len(train_info):
        raise ValueError("launch table has a different number of windows")

    def load(i, seeds):
        entry = index["windows"][i]
        if entry["record_sha256"] != train_info[i]["sha256"] or entry["seeds"] != [int(x) for x in seeds]:
            raise ValueError(f"launch table window {i} does not match the record or its launch seeds")
        path = directory / entry["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["file_sha256"]:
            raise ValueError(f"launch table file changed: {path}")
        with np.load(path) as f:
            leaves = [jax.numpy.asarray(f[f"leaf{k}"]) for k in range(len(f.files))]
        return Missions(State(*leaves[:-2]), leaves[-2], leaves[-1])

    load.index_sha256 = hashlib.sha256(raw).hexdigest()
    return load


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--valid", nargs="+", type=Path, required=True)
    parser.add_argument("--sigma-ms", type=float, default=3.2, help="fixed correction scale shared with evaluation")
    parser.add_argument("--steps", type=int, default=312500)
    parser.add_argument("--chunk", type=int, default=40)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--train-missions", type=int, default=2048)
    parser.add_argument("--valid-missions", type=int, default=128)
    parser.add_argument("--error-dir", type=Path, required=True)
    parser.add_argument("--error-sigma", type=float, required=True, help="forecast error size, m/s per component")
    parser.add_argument("--launch-table", type=Path, help="v2: training launches drawn ahead of time (scripts/v2_draw.py)")
    a = parser.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        parser.error(f"refusing to overwrite {a.out}")
    training, validation = [sorted(p.resolve(strict=True) for p in paths) for paths in (a.train, a.valid)]
    all_paths = training + validation
    if len(set(all_paths)) != len(all_paths):
        parser.error("repeated record or training/validation overlap")
    train_info = panel(training, False, a.train_missions)
    valid_info = panel(validation, True, a.valid_missions)
    entries = train_info + valid_info
    if len({x["sha256"] for x in entries}) != len(entries):
        parser.error("duplicate weather file contents")
    if any(info["altitude_km"] != valid_info[0]["altitude_km"] for info in entries):
        parser.error("altitude grid differs from the validation panel")
    manifest = {"source": a.source, "seed": a.seed, "train": train_info, "valid": valid_info,
                    "steps": a.steps, "chunk": a.chunk, "eval_every": a.eval_every, "config": SETUP_C._asdict(),
                    "device": str(jax.devices()[0]), "jax_version": jax.__version__, "task": "station_keeping",
                    "sigma_ms": a.sigma_ms, "forecast": f"truth minus stored GP error at {a.error_sigma} m/s (ferr1)", "error_dir": str(a.error_dir),
                    "error_sigma": a.error_sigma, "score": "TWR50", "episode_hours": 48,
                    "record_schedule": "one shuffled window per 960 vector steps, cycle without replacement"}
    table = None
    if a.launch_table is not None:
        table = launch_table(a.launch_table, train_info)
        manifest["launch_table"] = {"dir": str(a.launch_table.resolve()), "index_sha256": table.index_sha256}
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)
    (a.out / "config.json").write_text(json.dumps(SETUP_C._asdict()))

    def checkpoint(name, params):
        tmp = a.out / f".params_{name}.npz"
        np.savez(tmp, **{f"{i}_{j}": x for i, layer in enumerate(params) for j, x in enumerate(layer)})
        tmp.replace(a.out / f"params_{name}.npz")

    print(f"{a.source} seed {a.seed}, {len(training)} training and {len(validation)} validation records on {manifest['device']}", flush=True)
    with (a.out / "curve.jsonl").open("x") as output:
        def log(row):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
            if "validation_twr50" in row or row["vector_steps"] == a.chunk:
                print({k: v for k, v in row.items() if k != "validation_by_launch"}, flush=True)

        _, curve = train_transfer(make_task("station_keeping"), RecordSet(training, a.error_dir, a.error_sigma), RecordSet(validation, a.error_dir, a.error_sigma), SETUP_C,
                                  seed=a.seed, steps=a.steps, chunk=a.chunk, eval_every=a.eval_every,
                                  train_missions=a.train_missions, valid_missions=a.valid_missions,
                                  sigma_ms=a.sigma_ms, log=log, checkpoint=checkpoint, launch_table=table)
    best = max((r for r in curve if "validation_twr50" in r), key=lambda r: r["validation_twr50"])
    summary = {"source": a.source, "seed": a.seed, "best_step": best["vector_steps"], "best_twr50": best["validation_twr50"],
                   "last_twr50": curve[-1]["validation_twr50"], "transitions": curve[-1]["transitions"],
                   "records_used": len({r["record_index"] for r in curve})}
    (a.out / "trained.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
