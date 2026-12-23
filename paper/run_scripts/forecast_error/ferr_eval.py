"""ferr1: fly setup C QR-DQN policies on the 128 launches of 2021 validation exactly as train_transfer validates them
(same records, seeds 200,000-200,127 split over the 12 windows, same env config with correction scale 3.2, same
qrdqn.evaluate), under the default 24 h persistence forecast ("persistence") or the stored-error forecast at sigma S.
Never reads 2022. One JSON line per policy, condition and launch.

    python scripts/ferr_eval.py --valid RECORDS/*.npz --error-dir DIR --condition persistence --condition 1.0 \
        --policy NAME=params.npz ... --out rows.jsonl
"""
import argparse
import json
import sys
import time
from pathlib import Path

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from balloongym import make_task  # noqa: E402
from balloongym.env import StationEnv, missions_for  # noqa: E402
from balloongym.sim import qrdqn  # noqa: E402
from balloongym.train import VALIDATION_SEED_OFFSET, qr_for_step, transfer_seeds  # noqa: E402
from ferr_common import stored_error_wind  # noqa: E402
from scripts.evaluate import load_params  # noqa: E402

SETUP_C = qrdqn.QRConfig(layers=3, hidden=256, learning_rate=5e-5)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--valid", nargs="+", type=Path, required=True)
    a.add_argument("--error-dir", type=Path, required=True)
    a.add_argument("--condition", action="append", required=True, help="'persistence' or a sigma in m/s")
    a.add_argument("--policy", action="append", required=True, metavar="NAME=PATH")
    a.add_argument("--correction-sigma", type=float, default=3.2)
    a.add_argument("--out", type=Path, required=True)
    x = a.parse_args()
    paths = sorted(p.resolve(strict=True) for p in x.valid)
    assert len(paths) == 12 and all("2021" in p.name and "2022" not in str(p) for p in paths)
    task = make_task("station_keeping")
    config = qr_for_step(SETUP_C, task.step_minutes)
    groups = transfer_seeds(VALIDATION_SEED_OFFSET, 128, len(paths))
    policies = {}
    for item in x.policy:
        name, _, path = item.partition("=")
        policies[name] = (path, [tuple(jax.numpy.asarray(v, jax.numpy.float32) for v in layer) for layer in load_params(path)[0]])
    score = None
    tmp = x.out.with_name(x.out.name + ".tmp")
    began = time.time()
    with tmp.open("w") as f:
        for cond in x.condition:
            sigma = None if cond == "persistence" else float(cond)
            winds_ = [stored_error_wind(p, x.error_dir, sigma) for p in paths]
            if score is None:  # the env config reads no wind once its sigma is replaced (station_config)
                env = StationEnv.build(task, winds_[0]).config._replace(sigma=x.correction_sigma)
                score = jax.jit(lambda params, truth, forecast, m: qrdqn.evaluate(params, config, env, truth, forecast, m))
            cases = [missions_for(task, w, s) for w, s in zip(winds_, groups)]
            for name, (path, params) in policies.items():
                values = np.concatenate([np.asarray(score(params, w.truth, w.earlier, m)) for w, m in zip(winds_, cases)])
                for i, v in enumerate(values):
                    f.write(json.dumps({"policy": name, "params": path, "condition": cond, "error_sigma": sigma,
                                        "launch": i, "launch_seed": VALIDATION_SEED_OFFSET + i, "twr50": float(v)}) + "\n")
                f.flush()
                print(f"{cond} {name}: TWR50 {values.mean(dtype=np.float64):.6f} hours {48 * values.mean(dtype=np.float64):.3f} "
                      f"({time.time() - began:.0f} s)", flush=True)
    tmp.rename(x.out)


if __name__ == "__main__":
    main()
