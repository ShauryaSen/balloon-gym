"""Re-implementation of the vertical-resolution training study (Section 6.1 and paper/appendix.tex) using the public API.

    python scripts/study_resolution.py --levels 2 6 18 --steps 20000

Trains QR-DQN policies on station keeping after coarsening the training wind's altitude levels via
balloongym.with_levels(wind, n), then evaluates every trained policy in the full 18-level wind. By default it uses
synthetic wind so it runs without downloads; pass --train-record and --eval-record for ERA5 records.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import balloongym as bg
from balloongym.train import SETUP_C, train_qrdqn


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", type=int, nargs="+", default=[2, 6, 18])
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--steps", type=int, default=2000, help="vector steps per run (312500 matches the paper)")
    parser.add_argument("--eval-seeds", type=int, default=16)
    parser.add_argument("--train-record", type=Path, help="optional 18-level training record (.npz)")
    parser.add_argument("--eval-record", type=Path, help="optional 18-level evaluation record (.npz)")
    a = parser.parse_args(argv)

    train_wind = bg.load(str(a.train_record)) if a.train_record else bg.synthetic(seed=0, hours=120, step_hours=6, levels=18)
    eval_wind = bg.load(str(a.eval_record)) if a.eval_record else bg.synthetic(seed=1, hours=120, step_hours=6, levels=18)
    task = bg.task("station_keeping")
    chunk = min(480, a.steps)

    print(f"{'Levels':8s} {'TWR50 (%)':12s} {'Hours of 48':12s}")
    print("-" * 34)
    for n in a.levels:
        coarsened = bg.with_levels(train_wind, n)
        means = []
        for seed in range(a.seeds):
            params, _ = train_qrdqn(task, coarsened, config=SETUP_C, seed=seed, steps=a.steps, chunk=chunk,
                                    eval_every=a.steps, train_missions=128, valid_missions=16, log=lambda _: None)
            res = bg.evaluate(task, eval_wind, "qrdqn", seeds=a.eval_seeds, params=params)
            means.append(float(res["score"].mean()))
        arr = np.asarray(means)
        print(f"{n:<8d} {100 * arr.mean():<12.2f} {48 * arr.mean():<12.2f}", flush=True)


if __name__ == "__main__":
    main()
