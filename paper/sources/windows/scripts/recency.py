"""Forgetting test: does a run's 2021 validation score for calendar month m rise when the replay buffer
(last 16 windows flown, 2M transitions) holds more windows from month m? Uses per-launch validation rows.

python3 recency.py RUN_DIR ...   (prints one line per run, then a pooled line per arm)
"""
import json, sys, re
from pathlib import Path
import numpy as np

BUFFER_WINDOWS = 16  # 2,000,000 replay / (960 steps x 128 balloons) = 16.3 episodes, one window each

def month_of(name):
    m = re.search(r"_(\d{4})-(\d{2})", name) or re.search(r"(\d{4})-(\d{2})", name)
    return int(m.group(2)) if m else None

for d in map(Path, sys.argv[1:]):
    man = json.loads((d / "manifest.json").read_text())
    tmonths = [month_of(Path(t["file"]).name) for t in man["train"]]
    vsizes = [len(v["launch_seeds"]) for v in man["valid"]]
    vmonths = np.repeat([month_of(Path(v["file"]).name) for v in man["valid"]], vsizes)
    if None in tmonths:
        print(d.name, "no months (synthetic)"); continue
    seq, xs, ys = [], [], []
    for line in (d / "curve.jsonl").open():
        r = json.loads(line)
        if not seq or seq[-1][0] != r["record_index"] or r["vector_steps"] - seq[-1][1] >= 960:
            seq.append((r["record_index"], r["vector_steps"]))
        if "validation_by_launch" not in r or r["transitions"] < 4e6:
            continue
        v = np.array(r["validation_by_launch"])
        recent = [tmonths[i] for i, _ in seq[-BUFFER_WINDOWS:]]
        per = np.array([v[vmonths == m].mean() for m in range(1, 13)])
        share = np.array([np.mean([abs((rm - m + 6) % 12 - 6) <= 1 for rm in recent]) for m in range(1, 13)])
        xs.append(share - share.mean()); ys.append(per - per.mean())
    if len(xs) < 3:
        continue
    # month means removed across evaluations too, so only co-variation in time is measured
    X = np.array(xs); Y = np.array(ys); Xc = (X - X.mean(0)).ravel(); Yc = (Y - Y.mean(0)).ravel()
    slope = (Xc @ Yc) / (Xc @ Xc)
    print(json.dumps({"run": d.name, "windows": len(tmonths), "evals": len(xs), "corr": float(np.corrcoef(Xc, Yc)[0, 1]),
                      "hours_per_full_share": float(slope * 48)}))
