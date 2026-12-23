"""Setup C training wall time from finished runs: the last 'minutes' in curve.jsonl at 40M transitions, plus sacct node."""
import json, glob, os, re, subprocess, sys
rows = []
for snap in ["v2", "matched2"]:
    for d in sorted(glob.glob(f"/share/dean/sps252/balloongym-transfer/{snap}/runs/full-*")):
        if not os.path.exists(f"{d}/trained.json"):
            continue
        t = json.load(open(f"{d}/trained.json"))
        last = None
        for line in open(f"{d}/curve.jsonl"):
            last = line
        last = json.loads(last)
        name = os.path.basename(d)
        m = re.search(r"-(\d+)(?:_(\d+))?(?:-r(\d+))?$", name)
        job = m.group(1) + (f"_{m.group(2)}" if m.group(2) else "") if m else None
        rows.append({"snapshot": snap, "run": name, "job": job, "transitions": last["transitions"], "minutes": last["minutes"],
                     "trained_transitions": t["transitions"]})
jobs = sorted({r["job"] for r in rows})
out = subprocess.run(["sacct", "-n", "-P", "-X", "-j", ",".join(jobs), "--format=JobID,NodeList,Elapsed,State,AllocTRES"], capture_output=True, text=True).stdout
info = {}
for line in out.splitlines():
    f = line.split("|")
    info.setdefault(f[0], []).append(f[1:])
for r in rows:
    r["sacct"] = info.get(r["job"])
json.dump(rows, open(sys.argv[1], "w"), indent=1)
print(len(rows))
