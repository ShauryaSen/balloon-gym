"""Print fast-loop 2021 validation hours (validation_twr50 x 48) at 1M, 3M and 6M transitions, per seed.

    python3 scripts/fast_report.py [NAME ...] [--json OUT]     # from the fast1 folder; default: every set

Only finished runs (trained.json present) count; a preempted attempt is ignored. "late" is the mean of the
evaluations from 5M to 6M (five evaluations), which damps evaluation-to-evaluation noise. Reads only curve.jsonl.
"""
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RUNS = Path.home() / "balloongym-transfer" / "runs" / HERE.name
MARKS = {"1M": 1e6, "3M": 3e6, "6M": 6e6}


def curve(run):
    rows = [json.loads(line) for line in (run / "curve.jsonl").open()]
    return [(r["transitions"], 48 * r["validation_twr50"]) for r in rows if "validation_twr50" in r]


def summary(name):
    seeds = {}
    for run in sorted(RUNS.glob(f"{name}-s*")):
        m = re.fullmatch(rf"{re.escape(name)}-s(\d+)-.+", run.name)
        if not m or not (run / "trained.json").exists():
            continue
        c = curve(run)
        row = {k: min(c, key=lambda p: abs(p[0] - x))[1] for k, x in MARKS.items()}
        row["late"] = statistics.mean(h for t, h in c if t >= 5e6)
        seeds[int(m[1])] = row
    return seeds


def main():
    args = sys.argv[1:]
    out = None
    if "--json" in args:
        i = args.index("--json")
        out = Path(args[i + 1])
        del args[i:i + 2]
    names = args or sorted(p.stem for p in (HERE / "sets").glob("*.txt"))
    table = {n: summary(n) for n in names}
    print(f"{'name':<22}{'seed':>5}" + "".join(f"{k:>7}" for k in [*MARKS, "late"]))
    for n, seeds in table.items():
        for s, row in sorted(seeds.items()):
            print(f"{n:<22}{s:>5}" + "".join(f"{row[k]:7.2f}" for k in [*MARKS, "late"]))
        if len(seeds) > 1:
            print(f"{n:<22}{'mean':>5}" + "".join(f"{statistics.mean(r[k] for r in seeds.values()):7.2f}" for k in [*MARKS, "late"]))
    if out:
        out.write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
