"""Score a controller on a task's test launches and write one JSON line per launch.

    python scripts/evaluate.py --task reach --controller mpc --split test
    python scripts/evaluate.py --task reach --controller mpc --split test --seeds 7 --out rows/one.jsonl
    python scripts/evaluate.py --task reach --controller ppo --params policies/ppo-reach-seed0.pkl --run control:test --run season:season
    python scripts/evaluate.py --task station_keeping --controller qrdqn --params policies/qrdqn-seed0/params_best.npz --split test
    python scripts/evaluate.py --task reach --controller mpc --wind synthetic --seeds 0-3

Where the launches fly: --split (train, test, season: balloongym.records.PERIODS; sweep: the sweeps' July 2021
records, every launch at hour 0), --wind (synthetic or a record path), or --run SETTING:WHERE, repeatable, with
WHERE a split, "synthetic" or a path. Each row says which.

Controllers: coast, greedy, fixed_plan, mpc, mpc_blind, mpc_truth, hindsight, ppo, qrdqn (balloongym.benchmark).
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import benchmark, kernels, records  # noqa: E402
from balloongym.sim.qrdqn import QRConfig  # noqa: E402
from balloongym.tasks import TASKS, make_task  # noqa: E402


def load_params(path: str):
    if path.endswith(".pkl"):
        blob = pickle.load(open(path, "rb"))
        return blob["params"], blob.get("spec")
    flat = np.load(path)  # QR-DQN: layer i, part j saved as "i_j"
    layers = {}
    for name in flat.files:
        i, j = map(int, name.split("_"))
        layers.setdefault(i, {})[j] = jnp.asarray(flat[name])
    return [[layers[i][j] for j in sorted(layers[i])] for i in sorted(layers)], None


def seed_list(text: str) -> list[int]:
    """"7", "0-31" or "0,4,9" """
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--task", choices=TASKS, required=True)
    ask.add_argument("--controller", choices=benchmark.CONTROLLERS, required=True)
    where = ask.add_mutually_exclusive_group()
    where.add_argument("--split", help="train, test, season or sweep")
    where.add_argument("--wind", help="'synthetic' or a record .npz")
    where.add_argument("--run", action="append", default=[], help="SETTING:WHERE, repeatable")
    ask.add_argument("--setting", default="", help="the benchmark setting these rows belong to (with --split/--wind)")
    ask.add_argument("--n-balloons", type=int, default=1)
    ask.add_argument("--physics", choices=("kinematic", "ble"), default="kinematic", help="the balloon: kinematic or BLE's (balloongym.physics)")
    ask.add_argument("--day-of-year", type=float, default=None, help="with --physics ble: day of the year at the record's hour 0 (default: the split's)")
    ask.add_argument("--sharing", choices=("shared", "own"), default="shared", help="a fleet's belief: shared (cooperative) or each balloon's own")
    ask.add_argument("--planning", choices=("joint", "own"), default="joint", help="the reference MPC: the fleet planned together or each balloon alone")
    ask.add_argument("--kernel", choices=("default", "fit"), default="default",
                     help="the belief's kernel: fitted to ERA5 (default) or to this wind (balloongym.kernels)")
    ask.add_argument("--step-minutes", type=float, default=None, help="time between actions (default: the task's own)")
    ask.add_argument("--sigma", type=float, default=None, help="forecast error, m/s (fleet tasks; default 3.2)")
    ask.add_argument("--seeds", default="0-31", help="test launches: '7', '0-31' or '0,4,9'")
    ask.add_argument("--starts", choices=("spread", "zero"), default=None, help="override when launches start")
    ask.add_argument("--params", help="trained weights: a PPO .pkl (train_ppo.py) or a QR-DQN directory's params_best.npz")
    ask.add_argument("--label", default=None, help="the controller's name in the rows (default: --controller), e.g. ppo_tuned")
    ask.add_argument("--out", default=None, help="JSONL path (default: print)")
    a = ask.parse_args()

    runs = [tuple(r.split(":", 1)) for r in a.run] or [(a.setting, a.split or a.wind or "synthetic")]
    seeds = seed_list(a.seeds)
    params, spec = load_params(a.params) if a.params else (None, None)
    qr_config = None
    if a.params and (Path(a.params).parent / "config.json").exists():
        qr_config = QRConfig(**json.loads((Path(a.params).parent / "config.json").read_text()))
    rows = []
    for setting, place in runs:
        wind, record, starts = records.open_wind(a.task, place)
        task = make_task(a.task, n_balloons=a.n_balloons, sigma_ms=a.sigma, starts=a.starts or starts, step_minutes=a.step_minutes,
                         sharing=a.sharing, planning=a.planning, physics=a.physics,
                         day_of_year=a.day_of_year or records.day_of_year(place) or 181.0)
        task = kernels.fit_task(task, wind, a.kernel, keep_sigma=a.sigma is not None)
        if spec is not None:  # the policy's network and observation, but the task's own forecast error
            spec = spec._replace(belief=task.belief)
        began = time.time()
        result = benchmark.evaluate(task, wind, a.controller, seeds=seeds, params=params, policy_spec=spec, qr_config=qr_config,
                                    log=lambda m: print(m, flush=True))
        for i, seed in enumerate(seeds):
            rows.append({"setting": setting, "split": place, "task": a.task, "controller": a.label or a.controller, "n_balloons": a.n_balloons,
                         "sigma": float(task.belief.sigma), "step_minutes": task.step_minutes, "kernel": a.kernel, "sharing": a.sharing, "planning": a.planning, "physics": a.physics, "seed": seed, "record": record, "starts": task.starts,
                         "params": a.params, **{k: float(v[i]) for k, v in result.items()}})
        print(json.dumps({"setting": setting, "split": place, "task": a.task, "controller": a.controller,
                          "minutes": round((time.time() - began) / 60, 2), **benchmark.summary(result["value"])}), flush=True)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.rename(out)  # a row file exists only once it is whole
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
