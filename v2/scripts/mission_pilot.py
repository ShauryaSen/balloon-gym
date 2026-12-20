"""Pilot of the two extra fleet missions, area coverage and targeted observation: drifting against one simple
steering rule on the same launches (v2/MISSIONS.md). Nothing is trained.

    python scripts/mission_pilot.py --wind synthetic --seeds 0-3
    python scripts/mission_pilot.py --wind test --seeds 0-31 --out results/missions_test.json
    python scripts/mission_pilot.py --wind /path/era5_tropics_2022-07_l18_1h.npz --seeds 0-31

Balloons move in the record's true wind by the simulator's own step (or BLE's balloon, --physics ble). The
steering rule predicts with the persistence forecast only.
"""


from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import benchmark, records
from balloongym.missions import CONTROLLERS, HEADLINE, TASKS, Launch, PilotConfig, draw, fly, score, steer  # noqa: F401
from balloongym.sim.dynamics import clip, step  # noqa: F401
from balloongym.wind import Wind


def run(cfg: PilotConfig, wind: Wind, seeds, tasks=TASKS) -> dict:
    """Rows (one per task, seed and controller) and, per task, the paired steer minus drift on the headline score"""
    cfg.check()
    rows = []
    for seed in seeds:
        launch = draw(seed, cfg, wind)
        for task in tasks:
            for controller in CONTROLLERS:
                flight = fly(task, controller, cfg, wind, launch)
                rows.append({"task": task, "seed": int(seed), "controller": controller, "start_hours": float(launch.start.hours[0]),
                             "failed": flight["failed"], **score(task, cfg, launch, flight)})
    summary = {}
    for task in tasks:
        metric = HEADLINE[task]
        value = {c: np.array([r[metric] for r in rows if r["task"] == task and r["controller"] == c]) for c in CONTROLLERS}
        summary[task] = {"metric": metric, "drift": benchmark.summary(value["drift"]), "steer": benchmark.summary(value["steer"]),
                         "steer_minus_drift": benchmark.summary(value["steer"] - value["drift"])}
    return {"config": dataclasses.asdict(cfg), "rows": rows, "summary": summary}


def parse_seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += range(int(lo), int(hi or lo) + 1)
    return out


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wind", default="synthetic", help="synthetic, train, test, season, sweep, or a record .npz")
    p.add_argument("--task", default="both", choices=[*TASKS, "both"])
    p.add_argument("--seeds", default="0-3")
    p.add_argument("--out", help="write config, rows and summary as JSON")
    for f in dataclasses.fields(PilotConfig):  # explicit positions, sites and windows as Python literals: --centre "(0, 30)"
        scalar = isinstance(f.default, (int, float, str))
        p.add_argument("--" + f.name.replace("_", "-"), type=type(f.default) if scalar else ast.literal_eval, default=f.default)
    args = p.parse_args(argv)
    values = {f.name: getattr(args, f.name) for f in dataclasses.fields(PilotConfig)}
    values["day_of_year"] = records.day_of_year(args.wind) or values["day_of_year"]
    cfg = PilotConfig(**values)
    wind, name, _ = records.open_wind("station_keeping", args.wind)  # the splits' tropical records
    seeds = parse_seeds(args.seeds)
    result = {"wind": name, **run(cfg, wind, seeds, TASKS if args.task == "both" else (args.task,))}
    print(f"wind {name}, {len(seeds)} launches, {cfg.physics} balloon")
    for task, s in result["summary"].items():
        d = s["steer_minus_drift"]
        print(f"{task:8s} {s['metric']:15s} drift {s['drift']['mean']:.3f}  steer {s['steer']['mean']:.3f}  "
              f"paired difference {d['mean']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=1))
        print(f"wrote {args.out}")
    return result


if __name__ == "__main__":
    main()
