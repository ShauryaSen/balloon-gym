"""Tune PPO (RLConfig) on a validation month, never the test month: train on the train split, score on --validate.

    python scripts/tune_ppo.py plan --configs 40 --validate 2021-08            # write runs/tune-<stamp>/, submit
    python scripts/tune_ppo.py plan --configs 40 --validate 2021-08 --dry-run  # only list the configs
    python scripts/tune_ppo.py pick runs/tune-<stamp>                          # rank configs, write best.json

Config 0 is RLConfig's defaults, so the ranking shows what tuning gains over them. Each config trains one policy per
fleet task (one balloon, seed 0) on a GPU; a CPU array scores it on the validation month's 32 launches once both the
policy and the validation record exist. `pick` ranks each task's configs by mean value on the validation launches
and writes best.json: {task: {field: value}}, which balloongym.protocol reads (PPO_TUNED) for the final runs.
"""

import argparse
import datetime as dt
import json
import os
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from balloongym import protocol, records  # noqa: E402

SPACE = {
    "learning_rate": [1e-4, 3e-4, 1e-3, 3e-3],
    "hidden": [64, 128, 256],
    "envs": [32, 64, 128],
    "iterations": [2000, 4000, 8000],
    "epochs": [4, 8],
    "minibatches": [4, 8],
    "entropy_coef": [0.0, 1e-3, 1e-2],
    "gamma": [0.95, 0.99, 0.999],
    "clip": [0.1, 0.2, 0.3],
    "init_log_std": [-1.0, -0.5, 0.0],
    "train_seeds": [256, 2048, 16384],
}
"""What the random search draws from, uniformly per field. RLConfig's defaults are all in it"""

ARRAY = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --partition={partition}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}G
#SBATCH --time={minutes}
#SBATCH --array=0-{last}%{at_once}
#SBATCH --requeue
#SBATCH --output={logs}/{group}-%a.out
{extra}
set -euo pipefail
cd {root}
export BALLOONGYM_RECORDS={records}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" {jobs})
echo "$(date '+%F %T') $(hostname): $LINE"
eval "$LINE"
"""


def draw(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    configs, seen = [{}], {"{}"}
    while len(configs) < n:
        c = {k: rng.choice(v) for k, v in SPACE.items()}
        key = json.dumps(c, sort_keys=True)
        if key not in seen:
            seen.add(key)
            configs.append(c)
    return configs


def sbatch(text: str, path: Path) -> str:
    path.write_text(text)
    return subprocess.run(["sbatch", "--parsable", str(path)], check=True, capture_output=True, text=True).stdout.strip().split(";")[0]


def plan(a) -> None:
    if not records.months(a.validate):
        raise SystemExit(f"--validate {a.validate}: a month (YYYY-MM)")
    if a.validate in (records.PERIODS["test"], records.PERIODS["season"]):
        raise SystemExit("--validate must not be a month the benchmark scores on")
    base = ROOT / "runs" / f"tune-{a.stamp}"
    rel = base.relative_to(ROOT)
    configs = draw(a.configs, a.seed)
    train, score = [], []
    for task in protocol.FLEET_TASKS:
        for i, c in enumerate(configs):
            name = f"{task}-c{i}"
            sets = " ".join(f"--set {k}={v}" for k, v in c.items())
            train.append(f"{a.python} scripts/train_ppo.py --task {task} --split train --seed 0 {sets} --out {rel}/policies/{name}.pkl")
            score.append(f"{a.python} scripts/evaluate.py --task {task} --controller ppo --params {rel}/policies/{name}.pkl "
                         f"--split {a.validate} --seeds 0-31 --setting tune-c{i} --out {rel}/rows/{name}.jsonl")
    print(f"{rel}: {len(configs)} configs x {len(protocol.FLEET_TASKS)} tasks = {len(train)} trainings, validated on {a.validate}")
    if a.dry_run:
        for i, c in enumerate(configs):
            print(f"  c{i}: {c or 'RLConfig defaults'}")
        return
    for sub in ("policies", "rows", "logs", "jobs"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    (base / "configs.json").write_text(json.dumps({f"c{i}": c for i, c in enumerate(configs)}, indent=1))
    (base / "jobs" / "train.txt").write_text("\n".join(train) + "\n")
    (base / "jobs" / "score.txt").write_text("\n".join(score) + "\n")
    common = dict(partition=a.partition, logs=base / "logs", root=ROOT, records=records.root(), at_once=a.at_once, last=len(train) - 1)
    gres = f"#SBATCH --gres={a.gres}" if a.gres else ""
    t = sbatch(ARRAY.format(name="bg-tune-train", cpus=4, mem=32, minutes=1440, group="train", jobs=base / "jobs" / "train.txt",
                            extra=gres, **{**common, "partition": a.gpu_partition}), base / "jobs" / "train.sh")
    after = f"aftercorr:{t}" + (f",afterok:{a.after}" if a.after else "")
    s = sbatch(ARRAY.format(name="bg-tune-score", cpus=2, mem=16, minutes=240, group="score", jobs=base / "jobs" / "score.txt",
                            extra=f"#SBATCH --dependency={after}", **common), base / "jobs" / "score.sh")
    print(f"  train: job {t}\n  score: job {s} (each after its training{', and job ' + a.after if a.after else ''})")
    print(f"then: python scripts/tune_ppo.py pick {rel}")


def pick(a) -> None:
    run = ROOT / a.run if not Path(a.run).is_absolute() else Path(a.run)
    configs = json.loads((run / "configs.json").read_text())
    values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for f in (run / "rows").glob("*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            values[r["task"]][r["setting"].removeprefix("tune-")].append(r["value"])
    best = {}
    for task in sorted(values):
        ranked = sorted(((sum(v) / len(v), c) for c, v in values[task].items() if len(v) == 32), reverse=True)
        default = next((m for m, c in ranked if c == "c0"), None)
        print(f"\n{task}: {len(ranked)} of {len(configs)} configs scored" + (f"; RLConfig defaults {default:,.0f}" if default is not None else ""))
        for m, c in ranked[: a.top]:
            print(f"  {c:4s} {m:12,.0f}  {configs[c] or 'defaults'}")
        if ranked:
            best[task] = configs[ranked[0][1]]
    (run / "best.json").write_text(json.dumps(best, indent=1))
    print(f"\nwrote {run / 'best.json'}")


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ask.add_subparsers(dest="what", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--configs", type=int, default=40)
    p.add_argument("--seed", type=int, default=0, help="the random search's draw")
    p.add_argument("--validate", default="2021-08", help="the month configs are scored on (not test or season)")
    p.add_argument("--stamp", default=dt.date.today().isoformat())
    p.add_argument("--after", help="a job the scoring also waits for (afterok): the validation record's build")
    p.add_argument("--python", default=str(ROOT / ".venv" / "bin" / "python"))
    p.add_argument("--partition", default=os.environ.get("PARTITION", "dean"))
    p.add_argument("--gpu-partition", default=os.environ.get("GPU_PARTITION", "dean"))
    p.add_argument("--gres", default=os.environ.get("GRES", "gpu:1"))
    p.add_argument("--at-once", type=int, default=int(os.environ.get("AT_ONCE", "64")))
    p.add_argument("--dry-run", action="store_true")
    k = sub.add_parser("pick")
    k.add_argument("run")
    k.add_argument("--top", type=int, default=8)
    a = ask.parse_args()
    plan(a) if a.what == "plan" else pick(a)


if __name__ == "__main__":
    main()
