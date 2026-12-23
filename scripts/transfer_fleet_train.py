"""Train one fleet policy for area coverage or targeted observation on one wind source, choosing its checkpoint on 2021
ERA5. scripts/transfer_fleet_eval.py scores it on 2022.

    python scripts/transfer_fleet_train.py --task area --source limited --seed 1 --out runs/area-limited-s1 \
        --train records/era5_train/*.npz --valid records/era5_val/*.npz

The learner is balloongym.train.train_fleet, PPO with one policy shared by the fleet, on the reference mission
(balloongym.missions). Record checks, launch seeds and the cycle through the training windows are
scripts/transfer_train.py's. Each window rebuilds its 24 h persistence forecast.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import wind as winds
from balloongym.env import TRAIN_SEED_OFFSET
from balloongym.missions import (  # noqa: F401
    ACTIONS,
    FEATURES,
    HEADLINE,
    METRICS,
    SIGMA_MS,
    TASKS,
    Launches,
    Mission,
    draw_launches,
    load_params,
    make_env,
    make_evaluate,
    rate,
    save_params,
    take,
)
from balloongym.train import FLEET_RL, VALIDATION_SEED_OFFSET, make_ppo, train_fleet  # noqa: F401
from scripts.transfer_train import panel


class RecordSet:
    """(Wind, launches) per record, at most twelve resident, the forecast always rebuilt as transfer_train's"""

    def __init__(self, mission: Mission, paths, groups, start_hours):
        self.mission, self.paths, self.groups, self.start_hours = mission, paths, groups, start_hours
        self.read = functools.lru_cache(maxsize=12)(self._read)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.read(i)

    def _read(self, i):
        truth = winds.load_record(str(self.paths[i]))
        if not bool(jnp.isfinite(truth.uv).all()):
            raise ValueError(f"invalid wind values in {self.paths[i]}")
        wind = winds.Wind(truth, winds.persistence(truth))
        launches, drawn = draw_launches(self.mission, wind, self.groups[i])
        starts = [float(d.start.hours[0]) for d in drawn]
        if not np.allclose(starts, self.start_hours[i], atol=1e-3):
            raise ValueError(f"{self.paths[i]}: launch starts differ from the manifest")
        return wind, launches


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--source", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--valid", nargs="+", type=Path, required=True)
    parser.add_argument("--sigma-ms", type=float, default=SIGMA_MS, help="fixed correction scale shared with evaluation")
    parser.add_argument("--iterations", type=int, default=FLEET_RL.iterations)
    parser.add_argument("--envs", type=int, default=FLEET_RL.envs, help="fleet episodes per PPO iteration")
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--train-missions", type=int, default=2184)
    parser.add_argument("--valid-missions", type=int, default=128)
    parser.add_argument("--action", choices=ACTIONS, default="rate", help="what the policy's output sets (Mission.action)")
    parser.add_argument("--features", choices=FEATURES, default="base", help="observation features (Mission.features)")
    parser.add_argument("--entropy-coef", type=float, default=FLEET_RL.entropy_coef)
    parser.add_argument("--hidden", type=int, default=FLEET_RL.hidden)
    a = parser.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        parser.error(f"refusing to overwrite {a.out}")
    mission = Mission(a.task, sigma_ms=a.sigma_ms, action=a.action, features=a.features).check()
    config = dataclasses.replace(FLEET_RL, envs=a.envs, iterations=a.iterations, entropy_coef=a.entropy_coef, hidden=a.hidden)
    training, validation = [sorted(p.resolve(strict=True) for p in paths) for paths in (a.train, a.valid)]
    if len(set(training + validation)) != len(training) + len(validation):
        parser.error("repeated record or training/validation overlap")
    if a.train_missions > VALIDATION_SEED_OFFSET - TRAIN_SEED_OFFSET:
        parser.error("training seeds would reach the validation seeds")
    try:
        train_info = panel(training, False, a.train_missions)
        valid_info = panel(validation, True, a.valid_missions)
    except ValueError as error:
        parser.error(str(error))
    entries = train_info + valid_info
    if len({x["sha256"] for x in entries}) != len(entries):
        parser.error("duplicate weather file contents")
    if any(info["altitude_km"] != valid_info[0]["altitude_km"] for info in entries):
        parser.error("altitude grid differs from the validation panel")
    manifest = {"source": a.source, "seed": a.seed, "task": a.task, "headline": HEADLINE[a.task], "train": train_info, "valid": valid_info,
                "iterations": a.iterations, "eval_every": a.eval_every, "rl": dataclasses.asdict(config),
                "mission": dataclasses.asdict(mission.cfg), "memory": mission.memory, "action": mission.action, "features": mission.features, "device": str(jax.devices()[0]),
                "jax_version": jax.__version__, "sigma_ms": a.sigma_ms, "forecast": "24h persistence rebuilt per window",
                "episode_hours": mission.cfg.episode_hours, "decisions": mission.n_decisions,
                "record_schedule": "one shuffled window per PPO iteration, cycle without replacement"}
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)

    def records(info):
        return RecordSet(mission, [Path(x["file"]) for x in info], [x["launch_seeds"] for x in info], [x["start_hours"] for x in info])

    def checkpoint(name, params):
        save_params(a.out / f"params_{name}.npz", params)

    print(f"{a.task} {a.source} seed {a.seed}, {len(training)} training and {len(validation)} validation records on {manifest['device']}",
          flush=True)
    headline = HEADLINE[a.task]
    with (a.out / "curve.jsonl").open("x") as output:
        def log(row):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
            if f"validation_{headline}" in row or row["iteration"] == 1:
                print({k: v for k, v in row.items() if k != "validation_by_launch"}, flush=True)

        _, curve = train_fleet(mission, records(train_info), records(valid_info), config, seed=a.seed, iterations=a.iterations,
                               eval_every=a.eval_every, log=log, checkpoint=checkpoint)
    scored = [r for r in curve if f"validation_{headline}" in r]
    best = max(scored, key=lambda r: r[f"validation_{headline}"])
    summary = {"task": a.task, "source": a.source, "seed": a.seed, "headline": headline, "best_iteration": best["iteration"],
               f"best_{headline}": best[f"validation_{headline}"], f"last_{headline}": scored[-1][f"validation_{headline}"],
               "iterations": curve[-1]["iteration"], "episodes": curve[-1]["episodes"],
               "records_used": len({r["record_index"] for r in curve}), "minutes": curve[-1]["minutes"]}
    (a.out / "trained.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
