"""Score the package's built-in station-keeping controllers on a benchmark split, unchanged, through
balloongym.evaluate (the fleet.fly path), one JSON line per launch.

    python scripts/score_planner.py --split test2022 --records RECORDS --controller coast --controller mpc --out rows.jsonl

Task: bg.task("station_keeping") with its defaults (3 min steps, 960 moves, 18 levels from the record, sigma 3.2,
measured-kernel belief on the 24-h-earlier forecast, reference MPC 12 h horizon replanning every 24 moves = 72 min).
--seeds-per-window N flies only the first N launches of each window (pilot timing only).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import balloongym as bg  # noqa: E402
from balloongym import splits  # noqa: E402
from balloongym.wind import load  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--split", required=True, choices=list(splits.SPLITS))
    a.add_argument("--records", required=True)
    a.add_argument("--controller", action="append", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--seeds-per-window", type=int, default=0)
    a.add_argument("--windows", type=int, default=0, help="first N windows only (pilot)")
    a.add_argument("--only-window", type=int, default=-1, help="fly only window i (0-11, January first): one array task")
    x = a.parse_args()
    task = bg.task("station_keeping")
    print(json.dumps({"task": repr(task.task), "planner": repr(task.planner), "balloon": repr(task.balloon), "sigma": task.belief.sigma}), flush=True)
    windows = splits.get(x.split).windows
    if x.windows:
        windows = windows[: x.windows]
    if x.only_window >= 0:
        windows = windows[x.only_window: x.only_window + 1]
    out = Path(x.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("w") as f:
        for name in x.controller:
            for w in windows:
                seeds = w.seeds[: x.seeds_per_window] if x.seeds_per_window else w.seeds
                wind = load(str(splits.record_path(x.records, w)))
                began = time.time()
                res = bg.evaluate(task, wind, name, seeds=seeds)
                for i, s in enumerate(seeds):
                    row = {"controller": name, "split": x.split, "window": w.start.isoformat(), "month": w.start.month,
                           "launch_seed": int(s), "start_hours": float(res["start_hours"][i]), "twr50": float(res["score"][i]),
                           "ticks": int(round(float(res["score"][i]) * task.n_moves)), "n_moves": task.n_moves,
                           "seconds": float(res["seconds"][i])}
                    f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"{name} {w.start:%Y-%m}: TWR50 {np.mean(res['score']):.4f} over {len(seeds)} in {time.time() - began:.0f} s", flush=True)
    tmp.rename(out)


if __name__ == "__main__":
    main()
