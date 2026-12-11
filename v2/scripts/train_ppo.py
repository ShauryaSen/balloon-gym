"""Train PPO on a fleet task (reach, max_distance, waypoints) and save the policy.

    python scripts/train_ppo.py --task reach --out policies/reach.pkl
    python scripts/train_ppo.py --task waypoints --n-balloons 4 --split train --set iterations=500

Any RLConfig field can be set with --set field=value. Then score it with
    python scripts/evaluate.py --task reach --controller ppo --params policies/reach.pkl
"""

import argparse
import dataclasses
import json
import pickle
import sys
from pathlib import Path

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import kernels, records  # noqa: E402
from balloongym.sim.config import RLConfig  # noqa: E402
from balloongym.tasks import make_task  # noqa: E402
from balloongym.train import train_ppo  # noqa: E402


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--task", choices=("reach", "max_distance", "waypoints"), required=True)
    where = ask.add_mutually_exclusive_group()
    where.add_argument("--split", help="train (the default for benchmark runs), test, season or sweep")
    where.add_argument("--wind", help="'synthetic' or a record .npz (default synthetic)")
    ask.add_argument("--n-balloons", type=int, default=1)
    ask.add_argument("--sigma", type=float, default=None)
    ask.add_argument("--blind", action="store_true", help="the belief never takes a reading")
    ask.add_argument("--view", default="column", choices=("column", "patch", "ahead"))
    ask.add_argument("--seed", type=int, default=0)
    ask.add_argument("--kernel", choices=("default", "fit"), default="default",
                     help="the belief's kernel: fitted to ERA5 (default) or to this wind (balloongym.kernels)")
    ask.add_argument("--step-minutes", type=float, default=None, help="time between actions (default: the task's own)")
    ask.add_argument("--set", action="append", default=[], help="an RLConfig field=value")
    ask.add_argument("--out", required=True)
    a = ask.parse_args()
    base = RLConfig()
    overrides = {k: type(getattr(base, k))(v) for k, v in (s.split("=") for s in a.set)}
    config = dataclasses.replace(base, **overrides)
    wind, source, starts = records.open_wind(a.task, a.split or a.wind or "synthetic")
    task = make_task(a.task, n_balloons=a.n_balloons, sigma_ms=a.sigma, starts=starts, step_minutes=a.step_minutes)
    task = kernels.fit_task(task, wind, a.kernel, keep_sigma=a.sigma is not None)
    params, spec, curve = train_ppo(task, wind, config, seed=a.seed, learns=not a.blind, view=a.view)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"params": jax.tree.map(np.asarray, params), "spec": spec, "rl": dataclasses.asdict(config),
                     "task": a.task, "n_balloons": a.n_balloons, "sigma": float(task.belief.sigma), "wind": source,
                     "seed": a.seed, "curve": curve}, f)
    out.with_suffix(".json").write_text(json.dumps(curve, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
