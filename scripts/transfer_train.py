"""Train a station policy, select on 2021 ERA5, and leave the entire test year to the evaluator.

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
    def __init__(self, paths):
        self.paths = paths
        self.read = lru_cache(maxsize=12)(self._read)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.read(self.paths[i])

    @staticmethod
    def _read(path):
        # Always reconstruct the day-old forecast so one source cannot supply privileged information.
        truth = wind.load_record(str(path))
        if not bool(jax.numpy.isfinite(truth.uv).all()):
            raise ValueError(f"invalid wind values in {path}")
        return wind.Wind(truth, wind.persistence(truth))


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
                    "sigma_ms": a.sigma_ms, "forecast": "24h persistence rebuilt per window", "score": "TWR50", "episode_hours": 48,
                    "record_schedule": "one shuffled window per 960 vector steps, cycle without replacement"}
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

        _, curve = train_transfer(make_task("station_keeping"), RecordSet(training), RecordSet(validation), SETUP_C,
                                  seed=a.seed, steps=a.steps, chunk=a.chunk, eval_every=a.eval_every,
                                  train_missions=a.train_missions, valid_missions=a.valid_missions,
                                  sigma_ms=a.sigma_ms, log=log, checkpoint=checkpoint)
    best = max((r for r in curve if "validation_twr50" in r), key=lambda r: r["validation_twr50"])
    summary = {"source": a.source, "seed": a.seed, "best_step": best["vector_steps"], "best_twr50": best["validation_twr50"],
                   "last_twr50": curve[-1]["validation_twr50"], "transitions": curve[-1]["transitions"],
                   "records_used": len({r["record_index"] for r in curve})}
    (a.out / "trained.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
