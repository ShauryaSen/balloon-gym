"""Compact a run folder's curve.jsonl to validation and per-window training rows (no 2022 involved).

python3 extract.py RUN_DIR ... > curves.json
"""
import json, sys
from pathlib import Path

out = {}
for d in map(Path, sys.argv[1:]):
    f = d / "curve.jsonl"
    if not f.exists():
        continue
    rows = []
    for line in f.open():
        r = json.loads(line)
        r.pop("validation_by_launch", None)
        rows.append(r)
    # one training row per window visit (reward, loss averaged over the visit), plus every validation row
    visits, cur = [], None
    for r in rows:
        if cur is None or r["record_index"] != cur["record_index"] or r["vector_steps"] - cur["start"] >= 960:
            if cur: visits.append(cur)
            cur = {"record_index": r["record_index"], "start": r["vector_steps"] - 40, "rewards": [], "losses": []}
        cur["rewards"].append(r["reward"]); cur["losses"].append(r["loss"]); cur["end"] = r["vector_steps"]
    if cur: visits.append(cur)
    for v in visits:
        v["reward"] = sum(v.pop("rewards")) / max(1, v["end"] - v["start"]) * 40
        v["loss"] = sum(v.pop("losses")) / len(v.get("losses", [1])) if False else None
    man = json.loads((d / "manifest.json").read_text())
    out[d.name] = {"finished": (d / "trained.json").exists(),
                   "train": [Path(t["file"]).name for t in man["train"]],
                   "valid": [(r["transitions"], r["validation_twr50"]) for r in rows if "validation_twr50" in r],
                   "steps": [(r["transitions"], r["record_index"], r["reward"], r["loss"]) for r in rows[::24]],
                   "visits": [(v["start"], v["record_index"], v["reward"]) for v in visits]}
json.dump(out, sys.stdout)
