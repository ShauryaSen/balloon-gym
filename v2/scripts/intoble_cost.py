"""intoble1 compute from sacct (-D: every attempt, incl. preempted/failed). GPU-h = elapsed x GPUs; CPU core-h = elapsed x CPUs."""
import json, re, subprocess, sys
out = subprocess.run(["sacct", "-u", "sps252", "-S", "2026-12-16T00:00", "-D", "-X", "-n", "-P",
                      "-o", "JobID,JobName,AllocTRES,ElapsedRaw,State,NodeList"], capture_output=True, text=True).stdout
jobs = []
for line in out.splitlines():
    jid, name, tres, el, state, node = line.split("|")
    if not (name.startswith("ib-") or name == "score_a.sh") or int(jid.split("_")[0]) < 155500:
        continue
    g = re.search(r"gres/gpu=(\d+)", tres); c = re.search(r"cpu=(\d+)", tres)
    jobs.append(dict(job=jid, name=name, state=state, node=node, hours=int(el) / 3600,
                     gpus=int(g.group(1)) if g else 0, cpus=int(c.group(1)) if c else 0))
def tot(pred, key):
    return round(sum(j["hours"] * j[key] for j in jobs if pred(j)), 2)
gpu = lambda j: j["gpus"] > 0
summary = {
  "gpu_hours_total": tot(gpu, "gpus"),
  "gpu_hours_train_A": tot(lambda j: gpu(j) and j["name"] == "ib-era5", "gpus"),
  "gpu_hours_train_B": tot(lambda j: gpu(j) and j["name"] == "ib-ble", "gpus"),
  "gpu_hours_smokes": tot(lambda j: gpu(j) and "smoke" in j["name"], "gpus"),
  "gpu_hours_part_a_scoring": tot(lambda j: gpu(j) and j["name"] == "score_a.sh", "gpus"),
  "gpu_hours_lost_to_preemption_or_failure": tot(lambda j: gpu(j) and j["state"] != "COMPLETED" and not j["state"].startswith("RUNNING"), "gpus"),
  "cpu_core_hours_total_cpu_jobs": tot(lambda j: not gpu(j), "cpus"),
  "cpu_core_hours_scoring_inside_ble": tot(lambda j: not gpu(j) and j["name"].startswith("ib-score"), "cpus"),
  "per_completed_training_run_gpu_hours": {j["job"]: round(j["hours"], 2) for j in jobs if j["name"] in ("ib-era5", "ib-ble") and j["state"] == "COMPLETED"},
  "jobs": jobs}
json.dump(summary, open(sys.argv[1], "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "jobs"}, indent=1))
