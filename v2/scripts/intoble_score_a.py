"""Part A scoring on 2021 validation with BLE's balloon, physics1's path (paper/benchmark/physics.py `transfer`):
benchmark.fly_station_ble per record, task day from the record's start, correction scale 3.2, the 128 launches of
train_transfer's validation panel. The policies keep the 3 physics features (they were trained with them).

    python scripts/intoble_score_a.py OUT.json RUN_DIR [RUN_DIR ...] --valid records/era5_val/*.npz

2021 only: refuses any 2022 file. Check: each run's best_twr50 (trained.json) is reproduced.
"""
import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import benchmark, make_task  # noqa: E402
from balloongym.env import StationEnv, missions_for  # noqa: E402
from balloongym.sim import qrdqn  # noqa: E402
from balloongym.train import VALIDATION_SEED_OFFSET, transfer_seeds  # noqa: E402
from balloongym.wind import Wind, load_record, persistence  # noqa: E402

SETUP_C = qrdqn.QRConfig(layers=3, hidden=256, learning_rate=5e-5)


def load_params(path):
    with np.load(path) as f:
        n = 1 + max(int(k.split("_")[0]) for k in f.files)
        return [[jnp.asarray(f[f"{i}_{j}"]) for j in range(2)] for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--valid", nargs="+", required=True)
    ap.add_argument("--checkpoint", default="params_best.npz")
    a = ap.parse_args()
    paths = sorted(a.valid)
    for p in paths:
        if "2022" in os.path.basename(p):
            raise SystemExit(f"refusing a 2022 file: {p}")
    groups = transfer_seeds(VALIDATION_SEED_OFFSET, 128, len(paths))
    winds = []
    for p in paths:
        with np.load(p) as f:
            stamp = str(f["start_time"])
        if not stamp.startswith("2021"):
            raise SystemExit(f"not 2021: {p}")
        truth = load_record(p)
        winds.append((Wind(truth, persistence(truth)), float(dt.datetime.fromisoformat(stamp[:19]).timetuple().tm_yday)))
    res = {"records": paths, "checkpoint": a.checkpoint, "runs": {}}
    for run in a.runs:
        params = load_params(os.path.join(run, a.checkpoint))
        pol = lambda obs, p=params: qrdqn.act(p, obs, SETUP_C)
        twr, failed, low = [], [], []
        for (w, day), seeds in zip(winds, groups):
            task = make_task("station_keeping", physics="ble", day_of_year=day)
            env = StationEnv.build(task, w)
            env = StationEnv(task, env.config._replace(sigma=3.2))
            m = missions_for(task, w, seeds)
            t, f, lo = (np.asarray(x, float) for x in benchmark.fly_station_ble(pol, env, w.truth, w.earlier, m))
            n = env.config.n_moves
            twr += list(np.rint(t * n) / n)
            failed += list(f)
            low += list(lo)
        trained = json.load(open(os.path.join(run, "trained.json"))) if os.path.exists(os.path.join(run, "trained.json")) else {}
        res["runs"][os.path.basename(run.rstrip("/"))] = {"twr50": twr, "failed": failed, "battery_min_wh": low,
                                                         "best_twr50_trained": trained.get("best_twr50")}
        print(run, f"hours {48 * np.mean(twr):.3f} trained best {48 * trained.get('best_twr50', float('nan')):.3f} "
              f"failed {int(np.sum(failed))} battery min {np.min(low):.0f}", flush=True)
    Path(a.out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
