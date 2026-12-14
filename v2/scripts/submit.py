"""Submit the benchmark (balloongym.protocol) as Slurm arrays, or run it here.

    python scripts/submit.py --dry-run                         # what would run, and how many jobs
    python scripts/submit.py                                   # submit everything into runs/<today>
    python scripts/submit.py --settings control                # one setting
    python scripts/submit.py --resubmit runs/2026-12-03        # only the jobs whose output is missing
    python scripts/submit.py --smoke --wind synthetic --local  # the whole pipeline, tiny, on this machine

Each job is one line of runs/<stamp>/jobs/<group>.txt; array task i runs line i. The reference flights go in
arrays by time limit. Training is one GPU array; evaluation of the learned policies is a second array whose task
i waits for training task i (aftercorr), so each policy is scored as soon as it exists. A last job waits for
everything and writes runs/<stamp>/summary/ (scripts/summarise.py).

Settings that vary by cluster are flags, with defaults from the environment (unicorn.env): $PARTITION,
$GPU_PARTITION, $GRES. No --account is passed: Slurm charges the submitter's default association.
"""

import argparse
import datetime as dt
import os
import shlex
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from balloongym import protocol, records  # noqa: E402

ARRAY_LIMIT = 1000  # MaxArraySize on Unicorn is 1,001

SCRIPT = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --partition={partition}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem_gb}G
#SBATCH --time={minutes}
#SBATCH --array=0-{last}%{at_once}
#SBATCH --output={logs}/{group}-{offset}-%a.out
{extra}
set -euo pipefail
cd {root}
export BALLOONGYM_RECORDS={records}
export BALLOONGYM_SWEEP_RECORDS={sweep_records}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LINE=$(sed -n "$(({offset} + SLURM_ARRAY_TASK_ID + 1))p" {jobs})
echo "$(date '+%F %T') $(hostname): $LINE"
eval "$LINE"
"""

ANALYSE = """#!/bin/bash
#SBATCH --job-name=balloongym-summary
#SBATCH --partition={partition}
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=60
#SBATCH --dependency=afterany:{after}
#SBATCH --output={logs}/summary.out
set -uo pipefail
cd {root}
{python} scripts/summarise.py {run}
"""


def output(job: protocol.Job) -> Path:
    """What a job writes: it is done once this exists"""
    out = Path(job.args[job.args.index("--out") + 1])
    out = out if out.is_absolute() else ROOT / out
    return out / "params_best.npz" if job.args[0] == "scripts/train_qrdqn.py" else out


def groups(jobs: list[protocol.Job]) -> dict[str, list[protocol.Job]]:
    """Jobs that share an array: one per reference time limit; train; learned, task i of which scores the policy
    train task i makes (the protocol lists them in the same order); and learned-ready, evaluations of policies that
    already exist (a resubmission), which wait for nothing"""
    training = {job.name for job in jobs if job.phase == "train"}
    out: dict[str, list[protocol.Job]] = defaultdict(list)
    for job in jobs:
        if job.phase == "reference":
            key = f"reference-{job.resources.minutes}min"
        elif job.phase == "learned" and job.name not in training:
            key = "learned-ready"
        else:
            key = job.phase
        out[key].append(job)
    if [j.name for j in out.get("train", [])] != [j.name for j in out.get("learned", [])]:
        raise RuntimeError("train and learned are not paired task for task")
    return dict(out)


def sbatch(script: Path) -> str:
    return subprocess.run(["sbatch", "--parsable", str(script)], check=True, capture_output=True, text=True).stdout.strip().split(";")[0]


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--stamp", default=dt.date.today().isoformat(), help="the run's name: runs/<stamp>")
    ask.add_argument("--settings", default=",".join(protocol.SETTINGS), help=f"comma separated: {', '.join(protocol.SETTINGS)}")
    ask.add_argument("--resubmit", metavar="RUN", help="a run directory: submit only its jobs whose output is missing")
    ask.add_argument("--smoke", action="store_true", help="2 launches, 2 policy seeds, a few training steps: runs/smoke-<stamp>")
    ask.add_argument("--wind", help="fly everything in this wind instead of the splits ('synthetic' or a record), for checks")
    ask.add_argument("--local", action="store_true", help="run every job here, one after another, instead of submitting")
    ask.add_argument("--dry-run", action="store_true")
    ask.add_argument("--python", default=str(ROOT / ".venv" / "bin" / "python"))
    ask.add_argument("--partition", default=os.environ.get("PARTITION", "dean"))
    ask.add_argument("--gpu-partition", default=os.environ.get("GPU_PARTITION", "dean"))
    ask.add_argument("--gres", default=os.environ.get("GRES", "gpu:1"), help="what a GPU job asks for; '' for none (CPU)")
    ask.add_argument("--at-once", type=int, default=int(os.environ.get("AT_ONCE", "64")), help="array tasks running at the same time")
    a = ask.parse_args()

    if a.resubmit:
        run_dir = Path(a.resubmit).resolve()
        if not (run_dir / "jobs" / "settings.txt").exists():
            raise SystemExit(f"{run_dir} has no jobs/settings.txt: not a submitted run")
        recorded = (run_dir / "jobs" / "settings.txt").read_text().split()
        stamp_root = str(run_dir.relative_to(ROOT))
        settings, small = tuple(recorded[0].split(",")), "smoke" in recorded[1:]
        wind = tuple(recorded[recorded.index("wind") + 1:recorded.index("wind") + 2]) if "wind" in recorded else ()
    else:
        settings, small = tuple(s.strip() for s in a.settings.split(",") if s.strip()), a.smoke
        stamp_root = f"runs/{'smoke-' if small else ''}{a.stamp}"
        wind = (a.wind,) if a.wind else ()
    run = protocol.Run(stamp_root, ("--wind", wind[0]) if wind else (), small)
    jobs = protocol.jobs(run, settings)
    if a.resubmit:
        jobs = [j for j in jobs if not output(j).exists()]
    by_group = groups(jobs)

    print(f"{run.root}: settings {', '.join(settings)}{' (smoke)' if small else ''}; wind {wind[0] if wind else 'the splits'}")
    for name, members in by_group.items():
        r = members[0].resources
        print(f"  {name:24s} {len(members):5d} jobs  {r.cpus} cpu, {r.mem_gb} GB, {r.minutes} min{', GPU' if r.gpu else ''}")
    print(f"  {'total':24s} {len(jobs):5d}")
    missing = [] if wind else sorted({str(records.path(t, s)) for t in ("station_keeping", "reach") for s in records.PERIODS
                                      if not records.path(t, s).exists()})
    if missing:
        print("  records not there yet (scripts/make_records.sh):\n    " + "\n    ".join(missing))
    if a.dry_run:
        for name, members in by_group.items():
            print(f"\n{name}, first of {len(members)}:\n  " + members[0].command(a.python))
        return
    if not jobs:
        print("nothing to run")
        return
    if missing:
        raise SystemExit("not submitting: every job would fail without its record")

    base = ROOT / run.root
    for sub in ("rows", "policies", "logs", "jobs", "summary"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    (base / "jobs" / "settings.txt").write_text(" ".join([",".join(settings), *(["smoke"] if small else []), *(["wind", wind[0]] if wind else [])]) + "\n")

    if a.local:
        order = [j for phase in ("reference", "train", "learned") for j in jobs if j.phase == phase]
        for i, job in enumerate(order):
            print(f"[{i + 1}/{len(order)}] {job.name}", flush=True)
            log = base / "logs" / f"{job.name}.out"
            with open(log, "w") as f:
                done = subprocess.run(shlex.split(job.command(a.python)), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=False)
            if done.returncode:
                print(f"  failed: see {log}")
        subprocess.run([a.python, "scripts/summarise.py", run.root], cwd=ROOT, check=False)
        return

    ids: dict[str, list[str]] = defaultdict(list)
    for name, members in by_group.items():
        listing = base / "jobs" / f"{name}.txt"
        listing.write_text("".join(j.command(a.python) + "\n" for j in members))
        r = members[0].resources
        for offset in range(0, len(members), ARRAY_LIMIT):
            chunk = min(ARRAY_LIMIT, len(members) - offset)
            extra = []
            if r.gpu and a.gres:
                extra.append(f"#SBATCH --gres={a.gres}")
            if name == "learned":  # task i waits for training task i (same chunking, so the offsets match)
                extra.append(f"#SBATCH --dependency=aftercorr:{ids['train'][offset // ARRAY_LIMIT]}")
            script = base / "jobs" / f"{name}-{offset}.sh"
            script.write_text(SCRIPT.format(
                name=f"bg-{name}", partition=a.gpu_partition if r.gpu else a.partition, cpus=r.cpus, mem_gb=r.mem_gb,
                minutes=r.minutes, last=chunk - 1, at_once=a.at_once, logs=base / "logs", group=name, offset=offset,
                extra="\n".join(extra), root=ROOT, records=records.root(), sweep_records=records.sweep_root(), jobs=listing))
            job_id = sbatch(script)
            ids[name].append(job_id)
            print(f"  {name} {offset}-{offset + chunk - 1}: job {job_id}")
    every = [i for group in ids.values() for i in group]
    summary = base / "jobs" / "summary.sh"
    summary.write_text(ANALYSE.format(partition=a.partition, after=":".join(every), logs=base / "logs", root=ROOT,
                                      python=a.python, run=run.root))
    print(f"  summary: job {sbatch(summary)} (after everything)")
    print(f"""
Watch it:
    watch -n 60 'squeue -u $USER -o "%.12i %.22j %.8T %.10M %.6D %R" | head -30; echo; ls {base}/rows | wc -l; tail -3 {base}/logs/summary.out 2>/dev/null'

When the summary job is gone from squeue: {base}/summary/table.md. Jobs that failed: look in {base}/logs, then
    python scripts/submit.py --resubmit {run.root}""")


if __name__ == "__main__":
    main()
