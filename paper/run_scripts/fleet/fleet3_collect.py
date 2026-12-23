"""Collect fleet3's 2021 validation and 2022 test scores into one JSON for paper/missions/fleet_baselines.py.

    python scripts/fleet3_collect.py ~/balloongym-transfer > fleet_baselines.json

2021: each archive run's validation.json (scripts/transfer_fleet_valid.py; learned = the best-validation checkpoint,
the checkpoint the test uses; drift and steer are the same 128 launches in every run). 2022: scores/fleet3/fleet-<task>/
{baselines,archive}.jsonl (scripts/transfer_fleet_eval.py, 384 launches)."""
import glob
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
out = {}
for task, head in (("area", "coverage"), ("targets", "visit_fraction")):
    runs = sorted(glob.glob(str(root / f"runs/fleet3/fleet-{task}-full-archive-s*-*/validation.json")))
    vals = {json.load(open(p))["seed"]: json.load(open(p)) for p in runs}
    assert sorted(vals) == [1, 2, 3, 4, 5], (task, sorted(vals))
    v1 = vals[1]
    n21 = v1["launches"]
    for v in vals.values():  # the references are the same launches in every run
        for name in ("drift", "steer"):
            assert abs(v["mean"][name][head] - v1["mean"][name][head]) < 1e-12
    d21 = {name: {"mean": v1["mean"][name][head], "se": v1["sd_over_launches"][name] / np.sqrt(n21)} for name in ("drift", "steer")}
    d21["learned"] = [vals[s]["mean"]["learned_best"][head] for s in range(1, 6)]
    d21["learned_last"] = [vals[s]["mean"]["learned_last"][head] for s in range(1, 6)]
    d21["learned_minus_steer"] = [vals[s]["learned_best_minus_steer_paired"] for s in range(1, 6)]
    d21["best_iteration"] = [json.load(open(Path(p).parent / "trained.json"))["best_iteration"] for p in runs]
    d21["launches"] = n21
    d21["curves"] = []
    for p in runs:
        rows = [json.loads(line) for line in open(Path(p).parent / "curve.jsonl")]
        d21["curves"].append([[r["iteration"], r[f"validation_{head}"]] for r in rows if f"validation_{head}" in r])
    rows = {}
    for f in ("baselines", "archive"):
        for line in open(root / f"scores/fleet3/fleet-{task}/{f}.jsonl"):
            r = json.loads(line)
            rows.setdefault(r["policy"], {})[(r["month"], r["launch"])] = r[head]
    keys = sorted(rows["steer"])
    assert len(keys) == 384 and all(sorted(r) == keys for r in rows.values())
    arr = {k: np.array([v[x] for x in keys]) for k, v in rows.items()}
    d22 = {name: {"mean": float(arr[name].mean()), "se": float(arr[name].std(ddof=1) / np.sqrt(len(keys)))} for name in ("drift", "steer")}
    d22["learned"] = [float(arr[f"archive-s{s}"].mean()) for s in range(1, 6)]
    d22["learned_minus_steer"] = [float((arr[f"archive-s{s}"] - arr["steer"]).mean()) for s in range(1, 6)]
    d22["launches"] = len(keys)
    out[task] = {"headline": head, "2021": d21, "2022": d22}
json.dump(out, sys.stdout, indent=1)
