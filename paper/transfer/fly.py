"""Use the original pilot evaluator on a fixed launch panel. Runs on Unicorn."""
import csv
import json
from pathlib import Path

import jax
import numpy as np

from balloongym import make_task, wind
from balloongym.env import StationEnv, missions_for
from balloongym.sim import qrdqn
from scripts.evaluate import load_params

HOME = Path.home()
MODELS = HOME / "balloon-sim/results/qrdqn"
TASK = make_task("station_keeping", starts="spread")
CONFIG = qrdqn.QRConfig(layers=3, hidden=256, learning_rate=5e-5)
LAUNCHES = range(32)
RUNS = [(n, s) for n in (18, 6, 2) for s in range(1, 6)]


def weights(n, seed):
    path = MODELS / (f"r2-C{seed}" if n == 18 else f"sweep/levels-{n}-s{seed}")
    with (path / "curve.jsonl").open() as f:
        info = json.loads(next(f))
    assert info["seed"] == seed and info["steps"] * info["envs"] == 40_000_000
    assert info.get("copy") == (None if n == 18 else f"levels:{n}")
    assert info["config"] == CONFIG._asdict()
    return load_params(str(path / "params_best.npz"))[0]


def fly(date, writer):
    w = wind.load(str(HOME / f"balloon-records/era5_tropics_{date}_l18_1h.npz"))
    env = StationEnv.build(TASK, w)
    launches = missions_for(TASK, w, LAUNCHES)
    hours = np.asarray(launches.start.hours)
    assert env.config.n_moves == 960 and env.config.radius_km == 50
    assert len(w.truth.altitude_km) == 18

    # One compilation per window. Only the policy weights vary.
    @jax.jit
    def score(params, missions):
        return qrdqn.evaluate(params, CONFIG, env.config, w.truth, w.earlier, missions)

    counts = []
    for n, seed in RUNS:
        twr = np.asarray(score(weights(n, seed), launches))
        ticks = np.rint(twr * 960).astype(int)
        assert np.allclose(ticks / 960, twr, atol=1e-7, rtol=0)
        counts.append(ticks)
        print(date, n, seed, float(twr.mean()))
    for launch in LAUNCHES:
        writer.writerow([date, launch, int(hours[launch]), *[c[launch] for c in counts]])


if __name__ == "__main__":
    print("JAX", jax.__version__, jax.devices())
    with open("steps.csv", "x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["record", "launch_seed", "start_hour", *[f"L{n}_s{s}" for n, s in RUNS]])
        for date in ["2021-08-16", "2021-09-16", "2021-10-16"]:
            fly(date, writer)
            f.flush()
