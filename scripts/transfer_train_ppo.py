"""Train PPO on station keeping, the second learned baseline: scripts/transfer_train.py with another learner.

    python scripts/transfer_train_ppo.py --source limited --seed 1 --out runs/ppo-limited-s1 \
        --train records/era5_train/*.npz --valid records/era5_val/*.npz --train-missions 41728

The records, launches, validation and outputs are transfer_train.py's: params_best.npz (best 2021 validation score),
params_last.npz, curve.jsonl, manifest.json and trained.json. The settings are the published ones
(balloongym.sim.ppo_station.STATION_PPO) with the fields in --config changed.

Every validation saves the run in state.pkl. Rerunning an interrupted command continues it exactly on the same kind of
device.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import jax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import make_task
from balloongym.policies import save_policy
from balloongym.sim.ppo_station import STATION_PPO, PPOConfig, evaluate, init_params  # noqa: F401
from balloongym.train import train_station_ppo
from scripts.transfer_train import RecordSet, panel


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--valid", nargs="+", type=Path, required=True)
    parser.add_argument("--sigma-ms", type=float, default=3.2)
    parser.add_argument("--steps", type=int, default=312500)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--train-missions", type=int, default=2048)
    parser.add_argument("--valid-missions", type=int, default=128)
    parser.add_argument("--config", default="{}", help="JSON object of PPOConfig fields to change from STATION_PPO")
    a = parser.parse_args(argv)
    c = STATION_PPO._replace(**json.loads(a.config))
    state_path = a.out / "state.pkl"
    if (a.out / "trained.json").exists():
        print(f"already finished: {a.out}")
        return
    resume = state_path.exists()
    if a.out.exists() and any(a.out.iterdir()) and not resume:
        if {p.name for p in a.out.iterdir()} - {"manifest.json", "config.json", "curve.jsonl"}:
            parser.error(f"refusing to overwrite {a.out}")
        for p in a.out.iterdir():  # interrupted before the first validation: nothing to keep
            p.unlink()
    training, validation = [sorted(p.resolve(strict=True) for p in paths) for paths in (a.train, a.valid)]
    if len(set(training + validation)) != len(training) + len(validation):
        parser.error("repeated record or training/validation overlap")
    train_info = panel(training, False, a.train_missions)
    valid_info = panel(validation, True, a.valid_missions)
    entries = train_info + valid_info
    if len({x["sha256"] for x in entries}) != len(entries):
        parser.error("duplicate weather file contents")
    if any(info["altitude_km"] != valid_info[0]["altitude_km"] for info in entries):
        parser.error("altitude grid differs from the validation panel")
    manifest = {"source": a.source, "seed": a.seed, "learner": "ppo", "train": train_info, "valid": valid_info, "steps": a.steps,
                "eval_every": a.eval_every, "config": c._asdict(), "device": str(jax.devices()[0]), "jax_version": jax.__version__,
                "task": "station_keeping", "sigma_ms": a.sigma_ms, "forecast": "24h persistence rebuilt per window", "score": "TWR50",
                "episode_hours": 48, "record_schedule": "one shuffled window per 960 vector steps, cycle without replacement"}
    a.out.mkdir(parents=True, exist_ok=True)
    if resume:
        old = json.loads((a.out / "manifest.json").read_text())
        keep = ("source", "seed", "train", "valid", "steps", "eval_every", "config", "sigma_ms")
        if any(old.get(k) != manifest.get(k) for k in keep):
            parser.error("resuming with different settings")
        with (a.out / "resumes.jsonl").open("a") as f:
            print(json.dumps({"device": manifest["device"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")}), file=f)
    else:
        (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
        (a.out / "config.json").write_text(json.dumps(c._asdict()))

    def checkpoint(name, params):
        save_policy(a.out / f"params_{name}.npz", params)

    print(f"PPO {a.source} seed {a.seed}, {len(training)} training and {len(validation)} validation records on {manifest['device']}"
          f"{' (resuming)' if resume else ''}", flush=True)
    with (a.out / "curve.jsonl").open("w" if resume else "x") as output:
        def log(row):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
            if "validation_twr50" in row:
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "validation_by_launch"}, flush=True)

        _, curve = train_station_ppo(make_task("station_keeping"), RecordSet(training), c, validation=RecordSet(validation), seed=a.seed,
                                     steps=a.steps, eval_every=a.eval_every, train_missions=a.train_missions,
                                     valid_missions=a.valid_missions, sigma_ms=a.sigma_ms, log=log, checkpoint=checkpoint,
                                     state_path=state_path)
    best = max((r for r in curve if "validation_twr50" in r), key=lambda r: r["validation_twr50"])
    summary = {"source": a.source, "seed": a.seed, "learner": "ppo", "best_step": best["vector_steps"],
               "best_twr50": best["validation_twr50"],
               "last_twr50": curve[-1]["validation_twr50"], "transitions": curve[-1]["transitions"],
               "records_used": len({r["record_index"] for r in curve})}
    (a.out / "trained.json").write_text(json.dumps(summary, indent=2))
    state_path.unlink(missing_ok=True)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
